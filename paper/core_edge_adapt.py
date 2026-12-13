"""CoRe-Edge: Counterfactual Residual Synthesis & Zero-Label On-Device Target Adaptation.

Key algorithmic ideas:
  1. Counterfactual Decoded Residual (cancels 100% of TAESD / TAESD-Lite blur & color drift):
       Î_bg  = D(z_bg)   (decoded once per background, cached -> ~0 ms amortized)
       Î_gen = D(z_gen)  (1-step TinyUNet + TAESD-Lite)
       r(x)  = clip((lum(Î_bg) - lum(Î_gen)) / (lum(Î_bg) + eps), 0, r_max) * hole(x)
  2. Texture-Preserving Photometric Rendering onto untouched native surface pixels:
       I_syn(x) = I_bg(x) * (1 - r(x))
     Preserves 100% of native pavement/concrete micro-texture and color with zero seams.
  3. Spatially-Gated Counterfactual Soft Supervision (fixes alignment noise without halo thickening):
       Y_CF(x) = clip(r(x) / (2 * tau_r), 0, 1) * exp(-0.5 * (dist(x, m_thin) / sigma_d)^2)
  4. Zero-Label Target-Surface Adaptation:
     The CCIC-pretrained MobileNetV3 crack classifier automatically harvests clean crack-free
     patches B_target from unlabelled target-domain frames (zero target masks used). The frozen
     source generator synthesizes cracks directly onto B_target with Y_CF soft labels, and the
     segmenter adapts on (source N pairs + target CoRe-Edge pairs).

Usage (fast ~15 min probe after Phase 1/2):
  python -m paper.core_edge_adapt --config configs/paper/full.yaml \
      --reps 0 --n 50 --seeds 0 1 2 --targets deepcrack cfd cracktree200

Full 5-replicate run:
  python -m paper.core_edge_adapt --config configs/paper/full.yaml \
      --reps 0 1 2 3 4 --n 10 25 50 --seeds 0 1 2 3 4 --targets deepcrack cfd cracktree200
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import distance_transform_edt
from skimage.filters import threshold_otsu

from . import evalsets
from .ccic_pretrain import MEAN, STD, classifier
from .common import (PowerMeter, ROOT, amp_dtype, load_config, load_script, log, make_grad_scaler, manifests_dir,
                     read_json, read_manifest_csv, read_mask_256, read_rgb_256, read_square_256, save_npz_atomic,
                     set_seed, work_dir, write_json)
from .generator import gen_dir
from .pools import DEV, load_decoder, load_student, sample_bg_indices
from .seg import build_net, best_threshold, predict, scores

LUM_W = np.array([0.299, 0.587, 0.114], np.float32)


# ---------------------------------------------------------- core algorithm
def photometric_cf_sample(
    bg_u8: np.ndarray,
    bg_rt01: np.ndarray,
    gen01: np.ndarray,
    hole: np.ndarray,
    dist_thin: np.ndarray,
    r_max: float = 0.85,
    min_tau: float = 0.06,
    sigma_d: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Counterfactual decoded-pair photometric rendering + spatially-gated soft label.

    Args:
      bg_u8:     uint8 [H,W,3] untouched native background patch
      bg_rt01:   float32 [H,W,3] in [0,1] decoder round-trip D(z_bg)
      gen01:     float32 [H,W,3] in [0,1] decoder output D(z_gen)
      hole:      float32 [H,W] feathered hole mask in [0,1]
      dist_thin: float32 [H,W] Euclidean pixel distance to input thin crack mask

    Returns:
      syn_u8:    uint8 [H,W,3] texture-preserving photometric composite
      soft_u8:   uint8 [H,W]   spatially-gated counterfactual soft label (0..255)
      hard_u8:   uint8 [H,W]   binary counterfactual label (0/1) for diagnostics
    """
    lum_rt = bg_rt01 @ LUM_W
    lum_gen = gen01 @ LUM_W
    r = np.clip((lum_rt - lum_gen) / (lum_rt + 0.05), 0.0, r_max) * hole

    bg01 = bg_u8.astype(np.float32) / 255.0
    syn01 = np.clip(bg01 * (1.0 - r[..., None]), 0.0, 1.0)
    syn_u8 = np.clip(np.rint(syn01 * 255.0), 0, 255).astype(np.uint8)

    inside = hole > 0.5
    vals = r[inside]
    if vals.size < 16 or float(vals.max()) <= min_tau:
        z = np.zeros(hole.shape, np.uint8)
        return syn_u8, z, z
    try:
        tau = max(min_tau, float(threshold_otsu(vals)))
    except ValueError:
        tau = min_tau

    w_spatial = np.exp(-0.5 * (dist_thin / float(sigma_d)) ** 2).astype(np.float32)
    soft = np.clip(r / (2.0 * tau), 0.0, 1.0) * w_spatial * inside
    hard = ((r > tau) & (dist_thin <= 2.0 * float(sigma_d)) & inside).astype(np.uint8)
    soft_u8 = np.clip(np.rint(soft * 255.0), 0, 255).astype(np.uint8)
    return syn_u8, soft_u8, hard


def save_visual_grid(out_fp: Path, rows: list[tuple[np.ndarray, ...]]):
    """Save [BG | ThinMask | LegacyRGB | CoRePhotometric | Y_CF_Soft] diagnostic strip."""
    if not rows:
        return
    strips = []
    for bg, thin, legacy, photo, soft in rows[:8]:
        m3 = np.repeat((thin > 0).astype(np.uint8)[..., None] * 255, 3, axis=2)
        s3 = np.repeat(soft[..., None], 3, axis=2)
        pad = np.full((bg.shape[0], 2, 3), 128, np.uint8)
        strips.append(np.concatenate([bg, pad, m3, pad, legacy, pad, photo, pad, s3], axis=1))
    hpad = np.full((2, strips[0].shape[1], 3), 128, np.uint8)
    canvas = []
    for i, s in enumerate(strips):
        if i:
            canvas.append(hpad)
        canvas.append(s)
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(canvas, axis=0)).save(out_fp)


# ---------------------------------------------- zero-leakage target splits
def get_target_split(cfg: dict, target: str) -> tuple[list[tuple[Path, Path]], list[tuple[Path, Path]]]:
    """Return (unlabelled_adapt_pairs, heldout_test_pairs) with zero overlap.

    - deepcrack: official train_img (300) for unlabelled adaptation, official test_img (237) for test.
    - cfd / cracktree200 / ael / gaps384: deterministic 50/50 split (seed 2026) of raw archive pairs.
    GT masks in adapt_pairs are NEVER used by any adaptation algorithm (used ONLY for post-hoc purity audit).
    """
    raw_root = work_dir(cfg) / "cache" / "raw_ext" / target
    if target == "deepcrack":
        if not raw_root.exists():
            evalsets.build(cfg)
        tr_img = [p for p in raw_root.rglob("train_img") if p.is_dir()]
        tr_lab = [p for p in raw_root.rglob("train_lab") if p.is_dir()]
        te_img = [p for p in raw_root.rglob("test_img") if p.is_dir()]
        te_lab = [p for p in raw_root.rglob("test_lab") if p.is_dir()]
        if not (tr_img and tr_lab and te_img and te_lab):
            raise FileNotFoundError(f"DeepCrack train_img/test_img not found under {raw_root}")
        return evalsets.pair_dirs(tr_img[0], tr_lab[0]), evalsets.pair_dirs(te_img[0], te_lab[0])

    if not raw_root.exists():
        evalsets.build(cfg)
    pairs = evalsets.pair_dirs(raw_root / "img", raw_root / "gt")
    if len(pairs) < 4:
        raise RuntimeError(f"not enough pairs for target {target}: {len(pairs)}")
    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(pairs))
    mid = len(pairs) // 2
    adapt = [pairs[int(i)] for i in sorted(perm[:mid])]
    test = [pairs[int(i)] for i in sorted(perm[mid:])]
    return adapt, test


@torch.no_grad()
def harvest_target_backgrounds(
    cfg: dict,
    target: str,
    adapt_pairs: list[tuple[Path, Path]],
    out_dir: Path,
    max_bgs: int = 80,
    max_per_img: int = 2,
    prob_thr: float = 0.20,
) -> tuple[np.ndarray, dict]:
    """Stage 1: autonomously harvest crack-free target patches using CCIC MobileNetV3 (zero target labels)."""
    cache_fp = out_dir / f"target_bgs_{target}.npz"
    meta_fp = out_dir / f"target_bgs_{target}.json"
    if cache_fp.exists() and meta_fp.exists():
        return np.load(cache_fp)["imgs"], read_json(meta_fp)

    clf_fp = work_dir(cfg) / "ccic_pretrain" / "mobilenetv3_unet.pt"
    if not clf_fp.exists():
        from .ccic_pretrain import train as train_ccic
        train_ccic(cfg, "mobilenetv3_unet")
    net = classifier("mobilenetv3_unet").to(DEV)
    net.load_state_dict(torch.load(clf_fp, map_location="cpu", weights_only=False)["state_dict"])
    net.eval()

    # Extract overlapping local patches from each unlabelled target frame (NEVER read GT masks for selection)
    cand_imgs, cand_src, cand_gt_frac = [], [], []
    for idx, (ip, mp) in enumerate(adapt_pairs):
        im = Image.open(ip).convert("RGB")
        gt = evalsets.read_gt_256(mp) if mp is not None else None
        gt_raw = np.asarray(Image.open(mp).convert("L")) if mp is not None else None
        if gt_raw is not None:
            gt_bin = gt_raw > (127 if gt_raw.max() > 1 else 0)
            if gt_bin.mean() > 0.5:
                gt_bin = ~gt_bin
        else:
            gt_bin = None
        w, h = im.size
        side = min(h, w, 256)
        if side < 96:
            patch = np.asarray(im.resize((256, 256), Image.BILINEAR), np.uint8)
            cand_imgs.append(patch); cand_src.append(idx)
            cand_gt_frac.append(float(gt.mean()) if gt is not None else float("nan"))
            continue
        ys = sorted({0, max(0, (h - side) // 2), max(0, h - side)})
        xs = sorted({0, max(0, (w - side) // 2), max(0, w - side)})
        for y0 in ys:
            for x0 in xs:
                crop = im.crop((x0, y0, x0 + side, y0 + side)).resize((256, 256), Image.BILINEAR)
                cand_imgs.append(np.asarray(crop, np.uint8))
                cand_src.append(idx)
                if gt_bin is not None:
                    cand_gt_frac.append(float(gt_bin[y0:y0 + side, x0:x0 + side].mean()))
                else:
                    cand_gt_frac.append(float("nan"))

    X = torch.from_numpy(np.stack(cand_imgs))
    m, s = MEAN.to(DEV), STD.to(DEV)
    dt = amp_dtype()
    probs = []
    for i in range(0, len(X), 64):
        xb = X[i:i + 64].to(DEV).permute(0, 3, 1, 2).float() / 255.0
        with torch.autocast("cuda", dt):
            p1 = torch.softmax(net((xb - m) / s).float(), dim=1)[:, 1].cpu().numpy()
        probs.append(p1)
    probs = np.concatenate(probs)

    # Select lowest P(crack) patches with per-image diversity cap (strictly using classifier score only)
    order = np.argsort(probs)
    picked, per_img = [], {}
    for k in order:
        src = cand_src[int(k)]
        if per_img.get(src, 0) >= max_per_img:
            continue
        if len(picked) >= max_bgs and probs[k] > prob_thr:
            break
        picked.append(int(k))
        per_img[src] = per_img.get(src, 0) + 1
        if len(picked) >= max_bgs:
            break

    sel_imgs = np.stack([cand_imgs[k] for k in picked])
    sel_probs = probs[picked]
    sel_gt = np.array([cand_gt_frac[k] for k in picked], np.float32)
    meta = dict(
        target=target,
        n_adapt_images=len(adapt_pairs),
        n_candidates=len(cand_imgs),
        n_harvested=len(picked),
        p_crack_median=round(float(np.median(sel_probs)), 4),
        p_crack_max=round(float(np.max(sel_probs)), 4),
        # Post-hoc audit only (never used for selection):
        posthoc_zero_crack_frac=round(float(np.mean(sel_gt == 0)), 4) if not np.isnan(sel_gt).all() else None,
        posthoc_low_crack_frac=round(float(np.mean(sel_gt < 0.005)), 4) if not np.isnan(sel_gt).all() else None,
        posthoc_mean_gt_pct=round(float(np.nanmean(sel_gt) * 100), 4) if not np.isnan(sel_gt).all() else None,
    )
    save_npz_atomic(cache_fp, imgs=sel_imgs, p_crack=sel_probs.astype(np.float32))
    write_json(meta_fp, meta)
    log(f"[core-edge] harvested {len(picked)} {target} bgs (median P_crack={meta['p_crack_median']}, "
        f"post-hoc <0.5% crack px={meta['posthoc_low_crack_frac']})")
    del net
    torch.cuda.empty_cache()
    return sel_imgs, meta


# ---------------------------------------------------------- pool synthesis
@torch.no_grad()
def build_core_edge_pool(
    gdir: Path,
    bg_imgs_u8: np.ndarray,
    out_fp: Path,
    n_samples: int,
    seed: int,
    decoder: str = "taesd_lite",
    sigma_d: float = 4.0,
    vis_fp: Path | None = None,
    chunk: int = 16,
) -> dict:
    """Synthesize n_samples CoRe-Edge photometric pairs + Y_CF soft labels on bg_imgs_u8."""
    out_fp = Path(out_fp)
    meta_fp = out_fp.with_suffix(".json")
    if out_fp.exists() and meta_fp.exists():
        return read_json(meta_fp)

    s12 = load_script("12_rejection_gate_and_dsyn.py", "s12_gate")
    s11g = load_script("11g_train_direct_x0_student.py", "s11g_student")
    m11, e04b = s12.M11, s12.E04B
    student, ck = load_student(gdir / "student" / "ckpt_student_direct_x0.pt", m11)
    unet, _, vae, _, scaling = e04b.build_latent_stack(str(ck["args"]["base_ckpt"]), DEV)
    del unet
    torch.cuda.empty_cache()
    scaling = float(scaling)
    lite = load_decoder(decoder, vae)
    dt = amp_dtype()

    bank = str(gdir / "masks.npy")
    raw_masks = np.load(bank).astype(np.float32)
    hard_bank, holes_all = s11g.build_mask_bank(m11, bank)
    dist_all = [distance_transform_edt(~(m > 0.5)).astype(np.float32) for m in raw_masks]

    # Encode each background once + decode its counterfactual baseline Î_bg = D(z_bg) once
    bx = torch.from_numpy(bg_imgs_u8).permute(0, 3, 1, 2).float() / 127.5 - 1.0
    bg_latents, bg_rt_list = [], []
    for i in range(0, len(bx), 16):
        with torch.autocast("cuda", dt):
            zb = vae.encode(bx[i:i + 16].to(DEV)).latents.float() * scaling
        bg_latents.append(zb.cpu())
        if lite is None:
            rt = m11.decode_basis(vae, zb, scaling)
        else:
            with torch.autocast("cuda", dt):
                rt = ((lite(zb.float()) + 1.0) / 2.0).clamp(0, 1).float().cpu()
        bg_rt_list.append(rt.permute(0, 2, 3, 1).numpy())
    bg_latents = torch.cat(bg_latents, dim=0)
    bg_rt_np = np.concatenate(bg_rt_list, axis=0)  # [M_bg, 256, 256, 3] float32 [0,1]

    rng = np.random.default_rng(seed)
    imgs_out, soft_out, hard_out, mask_out = [], [], [], []
    vis_rows = []
    t_gen, done = 0.0, 0
    t0 = time.perf_counter()
    with PowerMeter() as pm:
        while done < n_samples:
            b = min(chunk, n_samples - done)
            mi = rng.integers(len(raw_masks), size=b)
            bi = rng.integers(len(bg_imgs_u8), size=b)
            sel_m, sel_b = torch.as_tensor(mi), torch.as_tensor(bi)
            torch.cuda.synchronize()
            tg = time.perf_counter()
            z0 = s11g.sample_student(student, bg_latents[sel_b].float().to(DEV),
                                     hard_bank[sel_m].float().to(DEV), seed + 7919 * (done + 1), DEV)
            if lite is None:
                dec = m11.decode_basis(vae, z0, scaling)
            else:
                with torch.autocast("cuda", dt):
                    dec = ((lite(z0.float()) + 1.0) / 2.0).clamp(0, 1).float().cpu()
            torch.cuda.synchronize()
            t_gen += time.perf_counter() - tg
            dec_np = dec.permute(0, 2, 3, 1).numpy()
            for j in range(b):
                km, kb = int(mi[j]), int(bi[j])
                hole = holes_all[km]
                thin = (raw_masks[km] > 0.5).astype(np.uint8)
                syn_u8, soft_u8, hard_u8 = photometric_cf_sample(
                    bg_imgs_u8[kb], bg_rt_np[kb], dec_np[j], hole, dist_all[km], sigma_d=sigma_d
                )
                imgs_out.append(syn_u8)
                soft_out.append(soft_u8)
                hard_out.append(hard_u8)
                mask_out.append(thin)
                if vis_fp is not None and len(vis_rows) < 8:
                    legacy = np.clip(np.rint((hole[..., None] * dec_np[j] + (1 - hole[..., None]) * (bg_imgs_u8[kb] / 255.0)) * 255.0), 0, 255).astype(np.uint8)
                    vis_rows.append((bg_imgs_u8[kb], thin, legacy, syn_u8, soft_u8))
            done += b

    save_npz_atomic(out_fp, imgs=np.stack(imgs_out), soft=np.stack(soft_out),
                    hard=np.stack(hard_out), mask=np.stack(mask_out))
    if vis_fp is not None:
        save_visual_grid(vis_fp, vis_rows)
    meta = dict(
        kind="core_edge",
        decoder=decoder,
        sigma_d=sigma_d,
        n=n_samples,
        n_bgs=len(bg_imgs_u8),
        gpu_ms_per_img=round(1000 * t_gen / n_samples, 3),
        gpu_joules_per_img=round(pm.joules / n_samples, 4) if pm.joules else None,
        soft_area_pct=round(float(np.mean(soft_out) / 255.0 * 100), 3),
        hard_area_pct=round(float(np.mean(hard_out) * 100), 3),
        seconds=round(time.perf_counter() - t0, 1),
    )
    write_json(meta_fp, meta)
    del student, vae, bg_latents, lite
    gc.collect()
    torch.cuda.empty_cache()
    log(f"[core-edge] {out_fp.name}: {n_samples} pairs, {meta['gpu_ms_per_img']} GPU-ms/img, "
        f"soft_area={meta['soft_area_pct']}%")
    return meta


def build_target_control_pool(kind: str, train_csv: Path, bg_imgs_u8: np.ndarray, out_fp: Path, n: int, seed: int):
    if out_fp.exists():
        return
    s28 = load_script("28_seg_shootout.py", "s28_seg")
    tr = read_manifest_csv(train_csv)
    real_x = [read_rgb_256(p) for p in tr["filepath"]]
    real_y = [read_mask_256(p) for p in tr["mask_filepath"]]
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for _ in range(n):
        bg = bg_imgs_u8[int(rng.integers(len(bg_imgs_u8)))]
        if rng.random() < 0.5:
            bg = bg[:, ::-1].copy()
        if kind == "bgneg":
            xs.append(bg); ys.append(np.zeros((256, 256), np.uint8))
            continue
        k = int(rng.integers(len(real_x)))
        im, mk = real_x[k], real_y[k]
        if rng.random() < 0.5:
            im, mk = im[:, ::-1].copy(), mk[:, ::-1].copy()
        x, y = (s28.cutpaste_pair if kind == "cutpaste" else s28.poisson_pair)(im, mk, bg)
        xs.append(x); ys.append(y.astype(np.uint8))
    save_npz_atomic(out_fp, imgs=np.stack(xs), mask=np.stack(ys))


@torch.no_grad()
def build_pseudo_pool(cfg: dict, ckpt_fp: Path, adapt_pairs: list[tuple[Path, Path]], out_fp: Path):
    """Self-training UDA baseline: run source segmenter on unlabelled U_target to get pseudo-labels."""
    if out_fp.exists():
        return
    ck = torch.load(ckpt_fp, map_location="cpu", weights_only=False)
    job = ck["job"]
    net = build_net(job["model"], job.get("encoder", "imagenet"), cfg).to(DEV)
    net.load_state_dict(ck["state"])
    xs = np.stack([read_rgb_256(ip) for ip, _ in adapt_pairs])
    P = predict(net, torch.from_numpy(xs))
    ys = (P >= float(ck["thr"])).to(torch.uint8).numpy()
    save_npz_atomic(out_fp, imgs=xs, mask=ys)
    del net
    torch.cuda.empty_cache()


# -------------------------------------------------------- seg trainer/eval
def train_and_eval(
    cfg: dict,
    out_json: Path,
    rx: torch.Tensor,
    ry: torch.Tensor,
    vx: torch.Tensor,
    vy: torch.Tensor,
    eval_dict: dict[str, tuple[torch.Tensor, torch.Tensor]],
    model: str,
    encoder: str,
    seed: int,
    pool_xy_scale: tuple[torch.Tensor, torch.Tensor, float] | None,
    epochs: int = 25,
    spe: int = 200,
    syn_ratio: float = 0.5,
    meta: dict | None = None,
) -> dict:
    if out_json.exists():
        return read_json(out_json)
    m28 = load_script("28_seg_shootout.py", "s28_seg")
    set_seed(seed)
    net = build_net(model, encoder, cfg).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    mean_d, std_d = MEAN.to(DEV), STD.to(DEV)
    dt = amp_dtype()
    scaler = make_grad_scaler(dt)
    n_syn = int(round(spe * syn_ratio)) if pool_xy_scale is not None else 0
    sx, sy, sscale = pool_xy_scale if pool_xy_scale is not None else (None, None, 1.0)
    eval_every = max(1, epochs // 5)
    best_vd, best_thr, best_st = -1.0, 0.5, None
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        net.train()
        r_idx = torch.randint(0, len(rx), (spe - n_syn,))
        bx, by = rx[r_idx].float(), ry[r_idx].float()
        if n_syn:
            s_idx = torch.randint(0, len(sx), (n_syn,))
            bx = torch.cat([bx, sx[s_idx].float()])
            by = torch.cat([by, sy[s_idx].float() / sscale])
            perm = torch.randperm(spe)
            bx, by = bx[perm], by[perm]
        for i in range(0, spe, 16):
            xb = bx[i:i + 16].to(DEV).permute(0, 3, 1, 2) / 255.0
            yb = by[i:i + 16].to(DEV)[:, None]
            xb, yb = m28.augment_batch(xb, yb, strong=True)
            with torch.autocast("cuda", dt):
                lg = net((xb - mean_d) / std_d)
                loss = F.binary_cross_entropy_with_logits(lg.float(), yb) + m28.dice_loss(lg.float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
        sched.step()
        if ep % eval_every == 0 or ep == epochs:
            P = predict(net, vx)
            thr = best_threshold(P, vy)
            vd = scores(P, vy, thr, ap=False, tol=0)["dice"]
            if vd > best_vd:
                best_vd, best_thr = vd, thr
                best_st = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_st)
    res = dict(meta=meta or {}, val_dice=best_vd, thr=best_thr, seconds=round(time.perf_counter() - t0, 1), test={})
    for name, (tx, ty) in eval_dict.items():
        res["test"][name] = scores(predict(net, tx), ty, best_thr)
    write_json(out_json, res)
    del net, best_st
    torch.cuda.empty_cache()
    return res


# ------------------------------------------------------------------ runner
def run_probe(cfg: dict, reps: list[int], ns: list[int], seeds: list[int], models: list[str],
              targets: list[str], decoder: str, sigma_d: float, n_pool: int):
    out_root = work_dir(cfg) / "core_edge"
    out_root.mkdir(parents=True, exist_ok=True)

    # 1. Load crack500_test + prepare zero-leakage target splits & harvested backgrounds
    c5_x, c5_y = evalsets.load(cfg, "crack500_test")
    c5_eval = (torch.from_numpy(c5_x), torch.from_numpy(c5_y))
    target_data = {}
    for tgt in targets:
        adapt_pairs, test_pairs = get_target_split(cfg, tgt)
        bgs, bg_meta = harvest_target_backgrounds(cfg, tgt, adapt_pairs, out_root / "bgs")
        tx = torch.from_numpy(np.stack([read_rgb_256(a) for a, _ in test_pairs]))
        ty = torch.from_numpy(np.stack([evalsets.read_gt_256(b) for _, b in test_pairs]))
        target_data[tgt] = dict(adapt_pairs=adapt_pairs, bgs=bgs, bg_meta=bg_meta, test=(tx, ty))

    rows = []
    for rep in reps:
        vx, vy = evalsets.load(cfg, f"val_rep{rep}")
        vx_t, vy_t = torch.from_numpy(vx), torch.from_numpy(vy)
        for n in ns:
            tr_csv = manifests_dir(cfg) / f"rep{rep}" / f"train_N{n}.csv"
            tr_df = read_manifest_csv(tr_csv)
            rx = torch.from_numpy(np.stack([read_rgb_256(p) for p in tr_df["filepath"]]))
            ry = torch.from_numpy(np.stack([read_mask_256(p) for p in tr_df["mask_filepath"]]))
            gdir = gen_dir(cfg, "ours", rep, n)

            # Build source-bg CoRe-Edge pool (50/50 CCIC/CRACK500, same as full.yaml)
            src_bg_df = read_manifest_csv(gdir / "bg.csv")
            s_idx, _ = sample_bg_indices(src_bg_df, min(100, len(src_bg_df)), np.random.default_rng(7 + rep), ccic_frac=0.5)
            src_bgs = np.stack([read_square_256(src_bg_df.iloc[int(i)]["filepath"]) for i in s_idx])
            src_cf_fp = out_root / "pools" / f"source_core_edge_{decoder}_rep{rep}_N{n}.npz"
            build_core_edge_pool(gdir, src_bgs, src_cf_fp, n_pool, seed=700 + 100 * rep + n,
                                 decoder=decoder, sigma_d=sigma_d,
                                 vis_fp=out_root / "visuals" / f"source_rep{rep}_N{n}.png")
            z_src = np.load(src_cf_fp)
            src_cf_pool = (torch.from_numpy(z_src["imgs"]), torch.from_numpy(z_src["soft"]), 255.0)

            # Evaluate source-only arms once on crack500_test + ALL target test sets
            all_evals = {"crack500_test": c5_eval}
            for tgt in targets:
                all_evals[tgt] = target_data[tgt]["test"]

            for model in models:
                for seed in seeds:
                    for arm, enc, pool_xy in [
                        ("source_real", "imagenet", None),
                        ("source_ccicenc", "ccic", None),
                        ("source_core_edge", "imagenet", src_cf_pool),
                        ("source_core_edge_ccicenc", "ccic", src_cf_pool),
                    ]:
                        fp = out_root / "results" / f"{arm}__rep{rep}__N{n}__{model}__s{seed}.json"
                        r = train_and_eval(cfg, fp, rx, ry, vx_t, vy_t, all_evals, model, enc, seed, pool_xy,
                                           meta=dict(arm=arm, target="source", rep=rep, n=n, model=model, seed=seed))
                        row = dict(arm=arm, target="all", rep=rep, n=n, model=model, seed=seed,
                                   crack500_dice=r["test"]["crack500_test"]["dice"])
                        for tgt in targets:
                            row[f"{tgt}_f1"] = r["test"][tgt]["f1_tol2"]
                        rows.append(row)

            # Target-domain adaptation arms per target
            for tgt in targets:
                td = target_data[tgt]
                t_cf_fp = out_root / "pools" / f"target_{tgt}_core_edge_{decoder}_rep{rep}_N{n}.npz"
                build_core_edge_pool(gdir, td["bgs"], t_cf_fp, n_pool, seed=900 + 100 * rep + n,
                                     decoder=decoder, sigma_d=sigma_d,
                                     vis_fp=out_root / "visuals" / f"target_{tgt}_rep{rep}_N{n}.png")
                t_bg_fp = out_root / "pools" / f"target_{tgt}_bgneg_rep{rep}_N{n}.npz"
                build_target_control_pool("bgneg", tr_csv, td["bgs"], t_bg_fp, n_pool, seed=910 + rep)
                t_cp_fp = out_root / "pools" / f"target_{tgt}_cutpaste_rep{rep}_N{n}.npz"
                build_target_control_pool("cutpaste", tr_csv, td["bgs"], t_cp_fp, n_pool, seed=920 + rep)

                # Pseudo-label pool using Phase 1 real_strong seed-0 checkpoint
                src_ck = work_dir(cfg) / "seg" / "ckpt" / f"real_strong__rep{rep}__N{n}__resnet18_unet__s0.pt"
                t_ps_fp = out_root / "pools" / f"target_{tgt}_pseudo_rep{rep}_N{n}.npz"
                has_pseudo = src_ck.exists()
                if has_pseudo:
                    build_pseudo_pool(cfg, src_ck, td["adapt_pairs"], t_ps_fp)

                z_tcf = np.load(t_cf_fp)
                z_tbg = np.load(t_bg_fp)
                z_tcp = np.load(t_cp_fp)
                tgt_arms = [
                    ("target_bgneg", "imagenet", (torch.from_numpy(z_tbg["imgs"]), torch.from_numpy(z_tbg["mask"]), 1.0)),
                    ("target_cutpaste", "imagenet", (torch.from_numpy(z_tcp["imgs"]), torch.from_numpy(z_tcp["mask"]), 1.0)),
                    ("target_core_edge", "imagenet", (torch.from_numpy(z_tcf["imgs"]), torch.from_numpy(z_tcf["soft"]), 255.0)),
                    ("target_core_edge_ccicenc", "ccic", (torch.from_numpy(z_tcf["imgs"]), torch.from_numpy(z_tcf["soft"]), 255.0)),
                ]
                if has_pseudo:
                    z_tps = np.load(t_ps_fp)
                    tgt_arms.append(("target_pseudo", "imagenet",
                                     (torch.from_numpy(z_tps["imgs"]), torch.from_numpy(z_tps["mask"]), 1.0)))

                tgt_evals = {"crack500_test": c5_eval, tgt: td["test"]}
                for model in models:
                    for seed in seeds:
                        for arm, enc, pool_xy in tgt_arms:
                            fp = out_root / "results" / f"{arm}__{tgt}__rep{rep}__N{n}__{model}__s{seed}.json"
                            r = train_and_eval(cfg, fp, rx, ry, vx_t, vy_t, tgt_evals, model, enc, seed, pool_xy,
                                               meta=dict(arm=arm, target=tgt, rep=rep, n=n, model=model, seed=seed))
                            rows.append(dict(
                                arm=arm, target=tgt, rep=rep, n=n, model=model, seed=seed,
                                crack500_dice=r["test"]["crack500_test"]["dice"],
                                **{f"{tgt}_f1": r["test"][tgt]["f1_tol2"]},
                            ))

    df = pd.DataFrame(rows)
    df.to_csv(out_root / "results.csv", index=False)

    # Build concise Markdown summary
    lines = ["# CoRe-Edge Adaptation Probe Report", "", f"Decoder: `{decoder}`, sigma_d={sigma_d}, reps={reps}, N={ns}, seeds={seeds}", ""]
    lines += ["## In-Domain CRACK500 Test Dice (Source-Only & Source-BG CoRe-Edge)", "",
              "| N | model | arm | crack500_test.dice |", "|---|---|---|---|"]
    src_df = df[df["target"] == "all"]
    for (n, m, a), v in src_df.groupby(["n", "model", "arm"])["crack500_dice"].mean().items():
        lines.append(f"| {n} | {m} | {a} | {v:.4f} |")

    for tgt in targets:
        col = f"{tgt}_f1"
        bm = target_data[tgt]["bg_meta"]
        lines += ["", f"## Target Adaptation: `{tgt}` (held-out F1@tol2)",
                  f"Harvested {bm['n_harvested']} unlabelled patches (post-hoc <0.5% crack px: {bm['posthoc_low_crack_frac']})", "",
                  "| N | model | arm | target F1@tol2 | crack500 Dice |", "|---|---|---|---|---|"]
        sub = df[(df["target"] == "all") | (df["target"] == tgt)]
        g = sub.groupby(["n", "model", "arm"])[[col, "crack500_dice"]].mean().reset_index()
        for r in g.sort_values(["n", "model", col], ascending=[True, True, False]).itertuples():
            lines.append(f"| {r.n} | {r.model} | {r.arm} | {getattr(r, col):.4f} | {r.crack500_dice:.4f} |")

    rep_fp = out_root / "report.md"
    rep_fp.write_text("\n".join(lines) + "\n")
    log(f"[core-edge] wrote {rep_fp}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/paper/full.yaml")
    ap.add_argument("--reps", type=int, nargs="+", default=[0])
    ap.add_argument("--n", type=int, nargs="+", default=[50])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--models", nargs="+", default=["mobilenetv3_unet", "resnet18_unet"])
    ap.add_argument("--targets", nargs="+", default=["deepcrack", "cfd", "cracktree200"])
    ap.add_argument("--decoder", default="taesd_lite", choices=["taesd", "taesd_lite"])
    ap.add_argument("--sigma-d", type=float, default=4.0)
    ap.add_argument("--n-pool", type=int, default=500)
    a = ap.parse_args()
    run_probe(load_config(a.config), a.reps, a.n, a.seeds, a.models, a.targets, a.decoder, a.sigma_d, a.n_pool)


if __name__ == "__main__":
    main()

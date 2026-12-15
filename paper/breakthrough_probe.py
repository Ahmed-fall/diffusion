"""Unified probe for Path 2 breakthroughs (IAD + Veto-Masked Target Adaptation).

Breakthrough 1 — IAD (VAE-Free Intrinsic Attenuation Distillation):
  Distills the 20-step DDIM teacher's counterfactual reflectance attenuation map r*(x)
  directly into a single ~0.88M-parameter 256x256-guided network G_psi (zero VAE encoder
  and zero VAE decoder at deployment; single TensorRT FP16 engine).

Breakthrough 2 — VM-UDA (Veto-Masked Counterfactual Target Adaptation):
  Eliminates false-negative poisoning on crack-containing unlabelled target road frames
  by running the source segmenter P_src(x) as a conservative pixelwise veto mask:
    - Synthetic crack pixels (Y_CF > 0.02): supervised with exact counterfactual Y_CF (W = 1)
    - Certified clean target pixels (dilate_5(P_src > 0.03) == 0): supervised as Y = 0 (W = 1)
    - Suspected pre-existing target cracks (veto zone): W = 0 (exact zero gradient in BCE & Dice)

Usage (~15 min on workstation, reuses cached experiments/paper/core_edge baselines):
  python -m paper.breakthrough_probe --config configs/paper/full.yaml
"""
from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import binary_dilation, distance_transform_edt

from . import evalsets
from .ccic_pretrain import MEAN, STD
from .common import (amp_dtype, load_config, load_script, log, make_grad_scaler, manifests_dir, read_json,
                     read_manifest_csv, read_mask_256, read_rgb_256, read_square_256, save_npz_atomic, set_seed,
                     work_dir, write_json)
from .core_edge_adapt import build_core_edge_pool, get_target_split, train_and_eval
from .generator import gen_dir
from .iad_student import iad_raw_pool, iad_render_and_label, load_iad_student, train_iad
from .pools import DEV, sample_bg_indices
from .seg import best_threshold, build_net, predict, score_eval, scores


# --------------------------------------------------- veto-masked loss & labels
def masked_bce_dice_loss(logits: torch.Tensor, yb: torch.Tensor, wb: torch.Tensor) -> torch.Tensor:
    """Pixel-veto-masked BCE + per-image Dice loss (exact zero gradient where wb == 0).

    When wb == 1 everywhere, reduces identically to standard BCE + per-image Dice loss.
    """
    bce_raw = F.binary_cross_entropy_with_logits(logits, yb, reduction="none")
    bce = (bce_raw * wb).sum() / wb.sum().clamp_min(1.0)
    p = torch.sigmoid(logits) * wb
    yw = yb * wb
    inter = (p * yw).sum((1, 2, 3))
    dice = 1.0 - ((2.0 * inter + 1.0) / (p.sum((1, 2, 3)) + yw.sum((1, 2, 3)) + 1.0)).mean()
    return bce + dice


def build_veto_supervision(
    soft_u8: np.ndarray,
    hole: np.ndarray,
    p_src: np.ndarray,
    tau_veto: float = 0.20,
    dilate_px: int = 4,
    tau_pos: float | None = None,
    max_veto_quantile: float | None = 0.90,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (y_u8, w_u8) for a synthetic crack injected onto an unlabelled target patch.

    Args:
      soft_u8:           uint8 [H,W] synthetic counterfactual soft label (0..255)
      hole:              float32 [H,W] synthetic inpainting hole mask in [0,1]
      p_src:             float32 [H,W] source segmenter crack probability on raw target patch
      tau_veto:          calibrated low probability threshold to veto suspected target cracks
      dilate_px:         morphological safety buffer (pixels) around suspected target cracks
      tau_pos:           optional high-precision positive anchor threshold outside hole (e.g. 0.80)
      max_veto_quantile: per-patch quantile floor so ambient background bias never vetoes 100% of patch

    Returns:
      y_u8: uint8 [H,W] supervision target (0..255, divide by 255 in loss)
      w_u8: uint8 [H,W] loss mask (255 = active supervision, 0 = vetoed / zero gradient)
    """
    y01 = soft_u8.astype(np.float32) / 255.0
    syn_pos = y01 > 0.02
    eff_tau = float(tau_veto)
    if max_veto_quantile is not None:
        eff_tau = max(eff_tau, float(np.quantile(p_src, float(max_veto_quantile))))
    raw_veto = p_src > eff_tau
    veto = binary_dilation(raw_veto, iterations=int(dilate_px)) if dilate_px > 0 else raw_veto
    active = (~veto) | syn_pos
    if tau_pos is not None:
        hi_pos = (p_src >= float(tau_pos)) & (hole < 0.1)
        y01 = np.maximum(y01, hi_pos.astype(np.float32))
        active = active | hi_pos
    y_u8 = np.clip(np.rint(y01 * 255.0), 0, 255).astype(np.uint8)
    w_u8 = (active.astype(np.uint8) * 255)
    return y_u8, w_u8


# ----------------------------------------- source scorer & veto target harvest
def ensure_source_scorer(
    cfg: dict,
    out_root: Path,
    rep: int,
    n: int,
    rx: torch.Tensor,
    ry: torch.Tensor,
    vx: torch.Tensor,
    vy: torch.Tensor,
    src_cf_pool: tuple[torch.Tensor, torch.Tensor, float],
) -> Path:
    """Train (once, ~12s) a source-only ResNet18+CCIC+CoRe-Edge pixel scorer for veto masking."""
    ck_fp = out_root / "scorers" / f"source_core_edge_ccicenc__rep{rep}__N{n}__resnet18_unet__s0.pt"
    if ck_fp.exists():
        return ck_fp
    m28 = load_script("28_seg_shootout.py", "s28_seg")
    set_seed(0)
    net = build_net("resnet18_unet", "ccic", cfg).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25, eta_min=1e-5)
    mean_d, std_d = MEAN.to(DEV), STD.to(DEV)
    dt = amp_dtype()
    scaler = make_grad_scaler(dt)
    sx, sy, sscale = src_cf_pool
    spe, n_syn = 200, 100
    best_vd, best_thr, best_st = -1.0, 0.5, None
    for ep in range(1, 26):
        net.train()
        r_idx = torch.randint(0, len(rx), (spe - n_syn,))
        s_idx = torch.randint(0, len(sx), (n_syn,))
        bx = torch.cat([rx[r_idx].float(), sx[s_idx].float()])
        by = torch.cat([ry[r_idx].float(), sy[s_idx].float() / sscale])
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
        if ep % 5 == 0 or ep == 25:
            P = predict(net, vx)
            thr = best_threshold(P, vy)
            vd = scores(P, vy, thr, ap=False, tol=0)["dice"]
            if vd > best_vd:
                best_vd, best_thr = vd, thr
                best_st = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    ck_fp.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=best_st, thr=best_thr, val_dice=best_vd, model="resnet18_unet", encoder="ccic"), ck_fp)
    del net, best_st
    torch.cuda.empty_cache()
    log(f"[vm-uda] saved source pixel scorer {ck_fp.name} (val_dice={best_vd:.4f}, thr={best_thr:.2f})")
    return ck_fp


@torch.no_grad()
def harvest_veto_target_patches(
    cfg: dict,
    scorer_ck_fp: Path,
    target: str,
    adapt_pairs: list[tuple[Path, Path]],
    out_dir: Path,
    max_bgs: int = 80,
    max_per_img: int = 2,
    dilate_px: int = 4,
    max_veto_quantile: float = 0.90,
    roi_paths: list | None = None,
    roi_grid: int = 7,
    roi_min_cover: float = 0.98,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Harvest unlabelled target patches + dense P_src maps using calibrated source-only thresholds.

    roi_paths (sealed Stone331 only): per-image input surface masks shipped with the images (no crack
    labels). For such images the 3x3 crop grid becomes roi_grid x roi_grid and only crops with at least
    roi_min_cover of their pixels on the surface are candidates, so off-surface background is never
    harvested. Images without an ROI use the unchanged development rule.
    """
    cache_fp = out_dir / f"veto_v2_bgs_{target}.npz"
    meta_fp = out_dir / f"veto_v2_bgs_{target}.json"
    if cache_fp.exists() and meta_fp.exists():
        z = np.load(cache_fp)
        return z["imgs"], z["p_src"].astype(np.float32), read_json(meta_fp)

    ck = torch.load(scorer_ck_fp, map_location="cpu", weights_only=False)
    thr_src = float(ck["thr"])
    base_tau = max(0.20, 0.40 * thr_src)
    tau_pos = min(0.92, max(0.75, thr_src + 0.15))

    net = build_net(ck["model"], ck["encoder"], cfg).to(DEV)
    net.load_state_dict(ck["state"])
    net.eval()

    cand_imgs, cand_src, cand_gt = [], [], []
    n_roi_skipped = 0
    for idx, (ip, mp) in enumerate(adapt_pairs):
        im = Image.open(ip).convert("RGB")
        gt_raw = np.asarray(Image.open(mp).convert("L")) if mp is not None else None
        if gt_raw is not None:
            gt_bin = gt_raw > (127 if gt_raw.max() > 1 else 0)
            if gt_bin.mean() > 0.5:
                gt_bin = ~gt_bin
        else:
            gt_bin = None
        w, h = im.size
        if gt_bin is not None and gt_bin.shape != (h, w):
            gt_bin = np.asarray(Image.fromarray(gt_bin.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 127
        side = min(h, w, 256)
        roi_bin = None
        if roi_paths is not None and roi_paths[idx] is not None:
            ra = Image.open(roi_paths[idx]).convert("L")
            if ra.size != (w, h):
                ra = ra.resize((w, h), Image.NEAREST)
            roi_bin = np.asarray(ra) > 127
            if roi_bin.mean() >= 0.999:
                roi_bin = None
        if roi_bin is not None:
            n_kept = 0
            for y0 in sorted({int(round(v)) for v in np.linspace(0, max(0, h - side), roi_grid)}):
                for x0 in sorted({int(round(v)) for v in np.linspace(0, max(0, w - side), roi_grid)}):
                    if roi_bin[y0:y0 + side, x0:x0 + side].mean() < roi_min_cover:
                        continue
                    crop = im.crop((x0, y0, x0 + side, y0 + side)).resize((256, 256), Image.BILINEAR)
                    cand_imgs.append(np.asarray(crop, np.uint8))
                    cand_src.append(idx)
                    if gt_bin is not None:
                        gcrop = Image.fromarray(gt_bin[y0:y0 + side, x0:x0 + side].astype(np.uint8) * 255)
                        cand_gt.append((np.asarray(gcrop.resize((256, 256), Image.NEAREST)) > 127).astype(np.uint8))
                    else:
                        cand_gt.append(np.zeros((256, 256), np.uint8))
                    n_kept += 1
            n_roi_skipped += int(n_kept == 0)
            continue
        if side < 96:
            cand_imgs.append(np.asarray(im.resize((256, 256), Image.BILINEAR), np.uint8))
            cand_src.append(idx)
            cand_gt.append(evalsets.read_gt_256(mp) if mp is not None else np.zeros((256, 256), np.uint8))
            continue
        ys = sorted({0, max(0, (h - side) // 2), max(0, h - side)})
        xs = sorted({0, max(0, (w - side) // 2), max(0, w - side)})
        for y0 in ys:
            for x0 in xs:
                crop = im.crop((x0, y0, x0 + side, y0 + side)).resize((256, 256), Image.BILINEAR)
                cand_imgs.append(np.asarray(crop, np.uint8))
                cand_src.append(idx)
                if gt_bin is not None:
                    gcrop = Image.fromarray(gt_bin[y0:y0 + side, x0:x0 + side].astype(np.uint8) * 255)
                    cand_gt.append((np.asarray(gcrop.resize((256, 256), Image.NEAREST)) > 127).astype(np.uint8))
                else:
                    cand_gt.append(np.zeros((256, 256), np.uint8))

    P_all = predict(net, torch.from_numpy(np.stack(cand_imgs))).float().numpy()  # [M_cand, 256, 256]
    # Continuous tie-free ranking: lowest top-2% + mean crack probability (strictly zero target labels)
    q98 = np.quantile(P_all.reshape(len(P_all), -1), 0.98, axis=1)
    rank_score = q98 + P_all.mean(axis=(1, 2))

    eff_per_img = max(max_per_img, int(np.ceil(max_bgs / max(len(adapt_pairs), 1))))
    order = np.argsort(rank_score)
    picked, per_img = [], {}
    for k in order:
        src = cand_src[int(k)]
        if per_img.get(src, 0) >= eff_per_img:
            continue
        picked.append(int(k))
        per_img[src] = per_img.get(src, 0) + 1
        if len(picked) >= max_bgs:
            break

    sel_imgs = np.stack([cand_imgs[k] for k in picked])
    sel_psrc = P_all[picked].astype(np.float16)
    sel_gt = np.stack([cand_gt[k] for k in picked]).astype(bool)

    # Post-hoc audit ONLY (measures how well calibrated veto masking suppresses real target crack poisoning):
    veto_masks = []
    for p in sel_psrc:
        pf = p.astype(np.float32)
        tk = max(base_tau, float(np.quantile(pf, max_veto_quantile)))
        veto_masks.append(binary_dilation(pf > tk, iterations=dilate_px))
    veto_masks = np.stack(veto_masks)
    total_gt_px = int(sel_gt.sum())
    vetoed_gt_px = int((sel_gt & veto_masks).sum())
    clean_px = ~veto_masks
    unvetoed_poison_pct = float((sel_gt & clean_px).sum() / max(clean_px.sum(), 1) * 100.0)
    meta = dict(
        target=target,
        n_candidates=len(cand_imgs),
        n_harvested=len(picked),
        n_images_without_roi_crop=n_roi_skipped,
        scorer_thr=round(thr_src, 3),
        tau_veto=round(base_tau, 4),
        tau_pos=round(tau_pos, 4),
        dilate_px=dilate_px,
        max_veto_quantile=max_veto_quantile,
        p_src_bg_median=round(float(np.median(sel_psrc)), 4),
        certified_clean_area_pct=round(float(clean_px.mean() * 100.0), 2),
        # Post-hoc GT audit only (never read by training):
        posthoc_patches_with_any_crack_frac=round(float(sel_gt.any(axis=(1, 2)).mean()), 4),
        posthoc_veto_recall_on_gt_cracks=round(float(vetoed_gt_px / max(total_gt_px, 1)), 4),
        posthoc_unvetoed_crack_poison_pct=round(unvetoed_poison_pct, 4),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    save_npz_atomic(cache_fp, imgs=sel_imgs, p_src=sel_psrc)
    write_json(meta_fp, meta)
    log(f"[vm-uda] {target}: tau_veto={meta['tau_veto']} (bg_med={meta['p_src_bg_median']}), "
        f"clean_area={meta['certified_clean_area_pct']}%, "
        f"posthoc veto_recall={meta['posthoc_veto_recall_on_gt_cracks']:.3f}, "
        f"residual_poison={meta['posthoc_unvetoed_crack_poison_pct']:.4f}%")
    del net
    torch.cuda.empty_cache()
    return sel_imgs, sel_psrc.astype(np.float32), meta


@torch.no_grad()
def build_vm_target_pool(
    gdir: Path,
    bg_imgs_u8: np.ndarray,
    bg_psrc: np.ndarray,
    out_fp: Path,
    n_samples: int,
    seed: int,
    generator_kind: str = "core_edge",
    sigma_d: float = 4.0,
    tau_veto: float = 0.20,
    dilate_px: int = 4,
    tau_pos: float = 0.80,
    coupled: bool = True,
) -> dict:
    """Synthesize target-surface counterfactual pairs + pixelwise veto masks (pure & hybrid)."""
    out_fp = Path(out_fp)
    meta_fp = out_fp.with_suffix(".json")
    if out_fp.exists() and meta_fp.exists():
        return read_json(meta_fp)

    s12 = load_script("12_rejection_gate_and_dsyn.py", "s12_gate")
    s11g = load_script("11g_train_direct_x0_student.py", "s11g_student")
    m11, e04b = s12.M11, s12.E04B
    raw_masks = np.load(gdir / "masks.npy").astype(np.float32)
    hard_bank, holes_all = s11g.build_mask_bank(m11, str(gdir / "masks.npy"))
    dist_all = [distance_transform_edt(~(m > 0.5)).astype(np.float32) for m in raw_masks]
    dt = amp_dtype()
    rng = np.random.default_rng(seed)
    mi_all = rng.integers(len(raw_masks), size=n_samples)
    bi_all = rng.integers(len(bg_imgs_u8), size=n_samples)

    imgs_out, y_pure, w_pure, y_hyb, w_hyb = [], [], [], [], []
    t0 = time.perf_counter()

    if generator_kind == "core_edge":
        from .pools import load_decoder, load_student, photometric_cf_sample
        student, ck = load_student(gdir / "student" / "ckpt_student_direct_x0.pt", m11)
        unet, _, vae, _, scaling = e04b.build_latent_stack(str(ck["args"]["base_ckpt"]), DEV)
        del unet
        scaling = float(scaling)
        lite = load_decoder("taesd_lite", vae)
        bx = torch.from_numpy(bg_imgs_u8).permute(0, 3, 1, 2).float() / 127.5 - 1.0
        bg_lat, bg_rt = [], []
        for i in range(0, len(bx), 16):
            with torch.autocast("cuda", dt):
                zb = vae.encode(bx[i:i + 16].to(DEV)).latents.float() * scaling
                rt = ((lite(zb.float()) + 1.0) / 2.0).clamp(0, 1).float().cpu()
            bg_lat.append(zb.cpu())
            bg_rt.append(rt.permute(0, 2, 3, 1).numpy())
        bg_lat = torch.cat(bg_lat, dim=0)
        bg_rt_np = np.concatenate(bg_rt, axis=0)
        for s in range(0, n_samples, 16):
            e = min(s + 16, n_samples)
            mi, bi = mi_all[s:e], bi_all[s:e]
            z0 = s11g.sample_student(student, bg_lat[torch.as_tensor(bi)].float().to(DEV),
                                     hard_bank[torch.as_tensor(mi)].float().to(DEV), seed + 7919 * (s + 1), DEV)
            with torch.autocast("cuda", dt):
                dec = ((lite(z0.float()) + 1.0) / 2.0).clamp(0, 1).float().cpu().permute(0, 2, 3, 1).numpy()
            for j in range(e - s):
                km, kb = int(mi[j]), int(bi[j])
                hole = holes_all[km]
                syn_u8, soft_u8, _ = photometric_cf_sample(bg_imgs_u8[kb], bg_rt_np[kb], dec[j], hole, dist_all[km], sigma_d=sigma_d)
                yp, wp = build_veto_supervision(soft_u8, hole, bg_psrc[kb], tau_veto, dilate_px, tau_pos=None)
                yh, wh = build_veto_supervision(soft_u8, hole, bg_psrc[kb], tau_veto, dilate_px, tau_pos=tau_pos)
                imgs_out.append(syn_u8); y_pure.append(yp); w_pure.append(wp); y_hyb.append(yh); w_hyb.append(wh)
        del student, vae, lite
    elif generator_kind == "iad":
        student, ck = load_iad_student(gdir / "iad" / "ckpt_iad_student.pt")
        r_max = float(ck.get("r_max", 0.85))
        thin_all = (raw_masks > 0.5).astype(np.float32)
        holes_np = np.stack(holes_all).astype(np.float32)
        corr_all = np.stack([np.exp(-0.5 * (d / float(sigma_d)) ** 2).astype(np.float32) for d in dist_all])
        geom_t = torch.from_numpy(np.stack([thin_all, corr_all, holes_np], axis=1))
        for s in range(0, n_samples, 32):
            e = min(s + 32, n_samples)
            mi, bi = mi_all[s:e], bi_all[s:e]
            bg01 = torch.from_numpy(bg_imgs_u8[bi]).permute(0, 3, 1, 2).float() / 255.0
            x_in = torch.cat([bg01, geom_t[torch.as_tensor(mi)].float()], dim=1).to(DEV)
            g = torch.Generator(device=DEV).manual_seed(seed + 7919 * (s + 1))
            nz = torch.randn((e - s, 4, 32, 32), generator=g, device=DEV)
            with torch.autocast("cuda", dt):
                r_batch = student(x_in, nz).float().cpu()[:, 0].numpy()
            for j in range(e - s):
                km, kb = int(mi[j]), int(bi[j])
                hole = holes_all[km]
                syn_u8, soft_u8, _ = iad_render_and_label(
                    bg_imgs_u8[kb], r_batch[j], hole, dist_all[km], r_max=r_max, sigma_d=sigma_d, coupled=coupled
                )
                yp, wp = build_veto_supervision(soft_u8, hole, bg_psrc[kb], tau_veto, dilate_px, tau_pos=None)
                yh, wh = build_veto_supervision(soft_u8, hole, bg_psrc[kb], tau_veto, dilate_px, tau_pos=tau_pos)
                imgs_out.append(syn_u8); y_pure.append(yp); w_pure.append(wp); y_hyb.append(yh); w_hyb.append(wh)
        del student
    else:
        raise ValueError(generator_kind)

    gc.collect()
    torch.cuda.empty_cache()
    save_npz_atomic(
        out_fp,
        imgs=np.stack(imgs_out),
        y_pure=np.stack(y_pure),
        w_pure=np.stack(w_pure),
        y_hyb=np.stack(y_hyb),
        w_hyb=np.stack(w_hyb),
    )
    meta = dict(
        generator=generator_kind, n=n_samples, tau_veto=tau_veto, dilate_px=dilate_px, tau_pos=tau_pos,
        active_weight_pct_pure=round(float(np.mean(w_pure) / 255.0 * 100.0), 2),
        active_weight_pct_hyb=round(float(np.mean(w_hyb) / 255.0 * 100.0), 2),
        seconds=round(time.perf_counter() - t0, 1),
    )
    write_json(meta_fp, meta)
    return meta


# ------------------------------------------------ 3-way veto-masked seg trainer
def train_and_eval_vm(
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
    src_pool: tuple[torch.Tensor, torch.Tensor, float],
    tgt_pool_x_y_w: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    epochs: int = 25,
    spe: int = 200,
    src_syn_frac: float = 0.25,
    tgt_syn_frac: float = 0.25,
    meta: dict | None = None,
) -> dict:
    """50% labelled source real + 25% source counterfactual syn + 25% veto-masked target syn."""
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

    sx, sy, sscale = src_pool
    tx, ty, tw = tgt_pool_x_y_w
    n_src_syn = int(round(spe * src_syn_frac))
    n_tgt_syn = int(round(spe * tgt_syn_frac))
    n_real = spe - n_src_syn - n_tgt_syn
    eval_every = max(1, epochs // 5)
    best_vd, best_thr, best_st = -1.0, 0.5, None
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        net.train()
        ri = torch.randint(0, len(rx), (n_real,))
        si = torch.randint(0, len(sx), (n_src_syn,))
        ti = torch.randint(0, len(tx), (n_tgt_syn,))

        bx = torch.cat([rx[ri].float(), sx[si].float(), tx[ti].float()])
        by = torch.cat([ry[ri].float(), sy[si].float() / sscale, ty[ti].float() / 255.0])
        bw = torch.cat([
            torch.ones((n_real + n_src_syn, 256, 256), dtype=torch.float32),
            (tw[ti].float() / 255.0),
        ])
        perm = torch.randperm(spe)
        bx, by, bw = bx[perm], by[perm], bw[perm]

        for i in range(0, spe, 16):
            xb = bx[i:i + 16].to(DEV).permute(0, 3, 1, 2) / 255.0
            yw = torch.stack([by[i:i + 16], bw[i:i + 16]], dim=1).to(DEV)
            xb, yw = m28.augment_batch(xb, yw, strong=True)
            yb = yw[:, 0:1].clamp(0.0, 1.0)
            wb = (yw[:, 1:2] > 0.5).float()
            with torch.autocast("cuda", dt):
                lg = net((xb - mean_d) / std_d)
                loss = masked_bce_dice_loss(lg.float(), yb, wb)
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
    for name, ev in eval_dict.items():  # (x, y) dev sets; (x, y, roi) sealed sets -> scores_sealed
        res["test"][name] = score_eval(predict(net, ev[0]), ev, best_thr)
    write_json(out_json, res)
    del net, best_st
    torch.cuda.empty_cache()
    return res


# ------------------------------------------------------------------ main probe
def run_breakthrough_probe(
    cfg: dict,
    rep: int = 0,
    n: int = 50,
    seeds: list[int] = (0, 1, 2),
    models: list[str] = ("mobilenetv3_unet", "resnet18_unet"),
    targets: list[str] = ("deepcrack", "cfd", "cracktree200"),
    sigma_d: float = 4.0,
    n_pool: int = 500,
):
    wd = work_dir(cfg)
    out_root = wd / "breakthrough"
    prev_root = wd / "core_edge"
    out_root.mkdir(parents=True, exist_ok=True)

    c5_x, c5_y = evalsets.load(cfg, "crack500_test")
    c5_eval = (torch.from_numpy(c5_x), torch.from_numpy(c5_y))
    vx, vy = evalsets.load(cfg, f"val_rep{rep}")
    vx_t, vy_t = torch.from_numpy(vx), torch.from_numpy(vy)

    tr_csv = manifests_dir(cfg) / f"rep{rep}" / f"train_N{n}.csv"
    tr_df = read_manifest_csv(tr_csv)
    rx = torch.from_numpy(np.stack([read_rgb_256(p) for p in tr_df["filepath"]]))
    ry = torch.from_numpy(np.stack([read_mask_256(p) for p in tr_df["mask_filepath"]]))
    gdir = gen_dir(cfg, "ours", rep, n)

    # 1. Breakthrough 1: distill VAE-free IADStudent (~90-120s) + build source pools
    train_iad(cfg, gdir, name="iad", rep=rep, n=n)
    iad_train_meta = read_json(gdir / "iad" / "iad_meta.json")

    src_bg_df = read_manifest_csv(gdir / "bg.csv")
    s_idx, _ = sample_bg_indices(src_bg_df, min(100, len(src_bg_df)), np.random.default_rng(7 + rep), ccic_frac=0.5)
    src_bgs = np.stack([read_square_256(src_bg_df.iloc[int(i)]["filepath"]) for i in s_idx])

    src_cf_fp = prev_root / "pools" / f"source_core_edge_taesd_lite_rep{rep}_N{n}.npz"
    if not src_cf_fp.exists():
        src_cf_fp = out_root / "pools" / f"source_core_edge_taesd_lite_rep{rep}_N{n}.npz"
    cf_pool_meta = build_core_edge_pool(gdir, src_bgs, src_cf_fp, n_pool, seed=700 + 100 * rep + n,
                                        decoder="taesd_lite", sigma_d=sigma_d)
    z_cf = np.load(src_cf_fp)
    src_cf_pool = (torch.from_numpy(z_cf["imgs"]), torch.from_numpy(z_cf["soft"]), 255.0)

    src_iad_fp = out_root / "pools" / f"source_iad_rep{rep}_N{n}.npz"
    iad_pool_meta = iad_raw_pool(gdir, src_iad_fp, n_pool, seed=700 + 100 * rep + n,
                                 student_name="iad", sigma_d=sigma_d, coupled=False, bg_imgs_override=src_bgs)
    z_iad = np.load(src_iad_fp)
    src_iad_pool = (torch.from_numpy(z_iad["imgs"]), torch.from_numpy(z_iad["soft_cf"]), 255.0)

    src_iad_cpl_fp = out_root / "pools" / f"source_iad_coupled_rep{rep}_N{n}.npz"
    iad_raw_pool(gdir, src_iad_cpl_fp, n_pool, seed=700 + 100 * rep + n,
                 student_name="iad", sigma_d=sigma_d, coupled=True, bg_imgs_override=src_bgs)
    z_iad_cpl = np.load(src_iad_cpl_fp)
    src_iad_cpl_pool = (torch.from_numpy(z_iad_cpl["imgs"]), torch.from_numpy(z_iad_cpl["soft_cf"]), 255.0)

    # 2. Prepare zero-leakage target splits & calibrated veto-masked target harvests
    scorer_ck = ensure_source_scorer(cfg, out_root, rep, n, rx, ry, vx_t, vy_t, src_cf_pool)
    target_data = {}
    all_evals = {"crack500_test": c5_eval}
    for tgt in targets:
        adapt_pairs, test_pairs = get_target_split(cfg, tgt)
        bgs, psrc, vmeta = harvest_veto_target_patches(cfg, scorer_ck, tgt, adapt_pairs, out_root / "veto_bgs")
        tx = torch.from_numpy(np.stack([read_rgb_256(a) for a, _ in test_pairs]))
        ty = torch.from_numpy(np.stack([evalsets.read_gt_256(b) for _, b in test_pairs]))
        target_data[tgt] = dict(adapt_pairs=adapt_pairs, bgs=bgs, psrc=psrc, veto_meta=vmeta, test=(tx, ty))
        all_evals[tgt] = (tx, ty)

    rows = []

    # 3. Evaluate (or load cached) source-only baselines + VAE-free IAD & IAD-Coupled arms
    src_arms = [
        ("source_real", "imagenet", None, True),
        ("source_ccicenc", "ccic", None, True),
        ("source_core_edge", "imagenet", src_cf_pool, True),
        ("source_core_edge_ccicenc", "ccic", src_cf_pool, True),
        ("source_iad", "imagenet", src_iad_pool, False),
        ("source_iad_ccicenc", "ccic", src_iad_pool, False),
        ("source_iad_coupled", "imagenet", src_iad_cpl_pool, False),
        ("source_iad_coupled_ccicenc", "ccic", src_iad_cpl_pool, False),
    ]
    for model in models:
        for seed in seeds:
            for arm, enc, pool_xy, can_reuse in src_arms:
                prev_fp = prev_root / "results" / f"{arm}__rep{rep}__N{n}__{model}__s{seed}.json"
                fp = prev_fp if (can_reuse and prev_fp.exists()) else (out_root / "results" / f"{arm}__rep{rep}__N{n}__{model}__s{seed}.json")
                r = train_and_eval(cfg, fp, rx, ry, vx_t, vy_t, all_evals, model, enc, seed, pool_xy,
                                   meta=dict(arm=arm, target="source", rep=rep, n=n, model=model, seed=seed))
                row = dict(arm=arm, target="all", rep=rep, n=n, model=model, seed=seed,
                           crack500_dice=r["test"]["crack500_test"]["dice"])
                for tgt in targets:
                    row[f"{tgt}_f1"] = r["test"][tgt]["f1_tol2"]
                rows.append(row)

    # 4. Breakthrough 2: Calibrated Veto-Masked Target Adaptation per target (v2 bypasses uncalibrated v1 cache)
    for tgt in targets:
        td = target_data[tgt]
        vm = td["veto_meta"]
        vm_cf_fp = out_root / "pools" / f"target_{tgt}_vm2_core_edge_rep{rep}_N{n}.npz"
        build_vm_target_pool(gdir, td["bgs"], td["psrc"], vm_cf_fp, n_pool, seed=900 + 100 * rep + n,
                             generator_kind="core_edge", sigma_d=sigma_d,
                             tau_veto=float(vm["tau_veto"]), dilate_px=int(vm["dilate_px"]),
                             tau_pos=float(vm["tau_pos"]))
        vm_iad_fp = out_root / "pools" / f"target_{tgt}_vm2_iad_cpl_rep{rep}_N{n}.npz"
        build_vm_target_pool(gdir, td["bgs"], td["psrc"], vm_iad_fp, n_pool, seed=950 + 100 * rep + n,
                             generator_kind="iad", sigma_d=sigma_d,
                             tau_veto=float(vm["tau_veto"]), dilate_px=int(vm["dilate_px"]),
                             tau_pos=float(vm["tau_pos"]), coupled=True)

        z_vcf = np.load(vm_cf_fp)
        z_viad = np.load(vm_iad_fp)
        vm_arms = [
            ("target_vm2_core_edge_ccicenc", "ccic", src_cf_pool,
             (torch.from_numpy(z_vcf["imgs"]), torch.from_numpy(z_vcf["y_pure"]), torch.from_numpy(z_vcf["w_pure"]))),
            ("target_vm2_hyb_core_edge_ccicenc", "ccic", src_cf_pool,
             (torch.from_numpy(z_vcf["imgs"]), torch.from_numpy(z_vcf["y_hyb"]), torch.from_numpy(z_vcf["w_hyb"]))),
            ("target_vm2_iad_cpl_ccicenc", "ccic", src_iad_cpl_pool,
             (torch.from_numpy(z_viad["imgs"]), torch.from_numpy(z_viad["y_pure"]), torch.from_numpy(z_viad["w_pure"]))),
        ]
        tgt_evals = {"crack500_test": c5_eval, tgt: td["test"]}

        for model in models:
            for seed in seeds:
                # Reuse cached un-vetoed / pseudo baselines from core_edge probe if present
                for prev_arm in ("target_pseudo", "target_core_edge_ccicenc"):
                    pfp = prev_root / "results" / f"{prev_arm}__{tgt}__rep{rep}__N{n}__{model}__s{seed}.json"
                    if pfp.exists():
                        pr = read_json(pfp)
                        rows.append(dict(
                            arm=prev_arm, target=tgt, rep=rep, n=n, model=model, seed=seed,
                            crack500_dice=pr["test"]["crack500_test"]["dice"],
                            **{f"{tgt}_f1": pr["test"][tgt]["f1_tol2"]},
                        ))
                for arm, enc, s_pool, t_xyw in vm_arms:
                    fp = out_root / "results" / f"{arm}__{tgt}__rep{rep}__N{n}__{model}__s{seed}.json"
                    r = train_and_eval_vm(cfg, fp, rx, ry, vx_t, vy_t, tgt_evals, model, enc, seed, s_pool, t_xyw,
                                          meta=dict(arm=arm, target=tgt, rep=rep, n=n, model=model, seed=seed))
                    rows.append(dict(
                        arm=arm, target=tgt, rep=rep, n=n, model=model, seed=seed,
                        crack500_dice=r["test"]["crack500_test"]["dice"],
                        **{f"{tgt}_f1": r["test"][tgt]["f1_tol2"]},
                    ))

    df = pd.DataFrame(rows)
    df.to_csv(out_root / "results.csv", index=False)

    # 5. Write concise Markdown report
    sd_meta_fp = wd / "sd" / f"rep{rep}_N{n}" / "raw_1500_bgc50.json"
    sd_meta = read_json(sd_meta_fp) if sd_meta_fp.exists() else {}
    lines = [
        "# Path 2 Breakthrough Probe Report (IAD + Veto-Masked UDA)",
        "",
        f"Replicate `rep={rep}`, `N={n}`, `seeds={list(seeds)}`, `sigma_d={sigma_d}`",
        "",
        "## 1. Generator Hardware & Efficiency Comparison",
        "",
        "| Generator | Active Engines | Params | VAE Required | GPU ms/img | GPU J/img | Noise Div (L1) |",
        "|---|---|---|---|---|---|---|",
    ]
    if sd_meta:
        lines.append(f"| SD v1.5 + LoRA (30-step) | 3 (Text+UNet+VAE) | ~1066M | Yes | "
                     f"{sd_meta.get('gpu_ms_per_img')} | {sd_meta.get('gpu_joules_per_img')} | - |")
    lines.append(f"| CoRe-Edge (TinyUNet + TAESD-Lite) | 2-3 (Enc+UNet+Lite) | 1.85M (+1.2M Enc) | Yes | "
                 f"{cf_pool_meta.get('gpu_ms_per_img')} | {cf_pool_meta.get('gpu_joules_per_img')} | - |")
    lines.append(f"| **IAD (VAE-Free Intrinsic Student)** | **1 (Single Engine)** | "
                 f"**{iad_train_meta['n_params'] / 1e6:.3f}M ({iad_train_meta['fp16_mb']} MB fp16)** | **No (0 B)** | "
                 f"**{iad_pool_meta.get('gpu_ms_per_img')}** | **{iad_pool_meta.get('gpu_joules_per_img')}** | "
                 f"**{iad_train_meta['noise_diversity_hole_l1']}** |")

    lines += [
        "",
        "## 2. Breakthrough 1 — In-Domain CRACK500 Test Dice (Source-Only: IAD vs CoRe-Edge)",
        "",
        "| N | model | arm | crack500_test.dice |",
        "|---|---|---|---|",
    ]
    src_df = df[df["target"] == "all"]
    g_src = src_df.groupby(["n", "model", "arm"])["crack500_dice"].mean().reset_index()
    for r in g_src.sort_values(["n", "model", "crack500_dice"], ascending=[True, True, False]).itertuples():
        lines.append(f"| {r.n} | {r.model} | {r.arm} | {r.crack500_dice:.4f} |")

    for tgt in targets:
        col = f"{tgt}_f1"
        vm = target_data[tgt]["veto_meta"]
        lines += [
            "",
            f"## 3. Breakthrough 1 & 2 — `{tgt}` (held-out F1@tol2 & CRACK500 retention)",
            f"Veto audit: tau_veto={vm['tau_veto']} (bg_med={vm.get('p_src_bg_median')}), "
            f"clean_area={vm['certified_clean_area_pct']}%, "
            f"patches_with_gt_crack={vm['posthoc_patches_with_any_crack_frac']}, "
            f"veto_recall_on_gt_cracks={vm['posthoc_veto_recall_on_gt_cracks']}, "
            f"residual_poison={vm['posthoc_unvetoed_crack_poison_pct']}%",
            "",
            "| N | model | arm | target F1@tol2 | crack500 Dice |",
            "|---|---|---|---|---|",
        ]
        sub = df[(df["target"] == "all") | (df["target"] == tgt)]
        g = sub.groupby(["n", "model", "arm"])[[col, "crack500_dice"]].mean().reset_index()
        for r in g.sort_values(["n", "model", col], ascending=[True, True, False]).itertuples():
            lines.append(f"| {r.n} | {r.model} | {r.arm} | {getattr(r, col):.4f} | {r.crack500_dice:.4f} |")

    rep_fp = out_root / "report.md"
    rep_fp.write_text("\n".join(lines) + "\n")
    log(f"[breakthrough] wrote {rep_fp}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/paper/full.yaml")
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--models", nargs="+", default=["mobilenetv3_unet", "resnet18_unet"])
    ap.add_argument("--targets", nargs="+", default=["deepcrack", "cfd", "cracktree200"])
    ap.add_argument("--sigma-d", type=float, default=4.0)
    ap.add_argument("--n-pool", type=int, default=500)
    a = ap.parse_args()
    run_breakthrough_probe(load_config(a.config), a.rep, a.n, a.seeds, a.models, a.targets, a.sigma_d, a.n_pool)


if __name__ == "__main__":
    main()

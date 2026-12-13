"""Synthetic training pools.

A *raw pool* is one ``.npz`` holding images plus every label variant and
per-sample score. A *pool spec* (``.pool.json``) selects samples and a label
variant from a raw pool, so gates and label modes cost no extra disk:

    {"raw": "<path>.npz", "select": "first" | "lapvar_band" | "utility_drop" | "align_drop",
     "label": "mask" | "relabel" | "soft" | "soft_cf" | "soft_untapered" | "hard_cf", "n": 500, ...}

Raw-pool keys:
  imgs           uint8 [M,256,256,3]
  mask           uint8 [M,256,256]  synthetic thin mask (legacy conditioning label)
  relabel        uint8 [M,256,256]  mask re-derived from the generated pixels (Phase 2.1)
  soft           uint8 [M,256,256]  soft label 0..255 from the pixel darkening map
  soft_cf        uint8 [M,256,256]  CoRe-Edge spatially-gated counterfactual soft label (photometric_cf)
  soft_untapered uint8 [M,256,256]  untapered counterfactual soft label (ablation)
  hard_cf        uint8 [M,256,256]  binary counterfactual label (photometric_cf diagnostic)
  lapvar         float [M]          crack-crop Laplacian variance (legacy sharpness gate)
  align_iou      float [M]          IoU(relabel, mask): label/image agreement
"""
from __future__ import annotations

import gc
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .common import (PowerMeter, ROOT, TAESD_LITE_CCIC_CKPT, TAESD_LITE_LEGACY_CKPT, amp_dtype, load_script, log,
                     read_json, read_manifest_csv, read_mask_256, read_rgb_256, read_square_256, save_npz_atomic,
                     write_json)

TAU_BLUR = 2.5468677236519603
TAU_UPPER = 25.491836401845898
TEX_LAM, TEX_ALPHA = 1.0, 0.1
LUM_W = np.array([0.299, 0.587, 0.114], np.float32)
SOFT_LABELS = ("soft", "soft_cf", "soft_untapered")
DEV = os.environ.get("EDGE_DEV", "cuda")


# ------------------------------------------------------------------ labels
def _otsu_1d(vals: np.ndarray, nbins: int = 256) -> float:
    """1D Otsu threshold; uses skimage when present, exact 256-bin NumPy fallback otherwise."""
    try:
        from skimage.filters import threshold_otsu
        return float(threshold_otsu(vals, nbins=nbins))
    except ImportError:
        vmin, vmax = float(vals.min()), float(vals.max())
        if vmax <= vmin:
            return vmin
        counts, edges = np.histogram(vals, bins=nbins, range=(vmin, vmax))
        counts = counts.astype(np.float64)
        centers = 0.5 * (edges[:-1] + edges[1:])
        w1 = np.cumsum(counts)
        w2 = w1[-1] - w1
        valid = (w1[:-1] > 0) & (w2[:-1] > 0)
        if not np.any(valid):
            return vmin
        csum = np.cumsum(counts * centers)
        m1 = csum[:-1][valid] / w1[:-1][valid]
        m2 = (csum[-1] - csum[:-1][valid]) / w2[:-1][valid]
        var12 = w1[:-1][valid] * w2[:-1][valid] * (m1 - m2) ** 2
        return float(centers[:-1][valid][int(np.argmax(var12))])


def relabel_from_pixels(gen_u8: np.ndarray, bg_u8: np.ndarray, hole: np.ndarray, min_tau=0.06):
    """Crack = pixels inside the hole that the generator made darker than the clean background."""
    w = np.array([0.299, 0.587, 0.114], np.float32)
    diff = (bg_u8.astype(np.float32) @ w - gen_u8.astype(np.float32) @ w) / 255.0
    inside = hole > 0.5
    vals = diff[inside]
    if vals.size < 16 or float(vals.max()) <= min_tau:
        return np.zeros(hole.shape, np.uint8), np.zeros(hole.shape, np.uint8)
    try:
        tau = max(min_tau, _otsu_1d(vals))
    except ValueError:
        tau = min_tau
    m = (diff > tau) & inside
    try:
        from skimage.measure import label as sk_label
        from skimage.morphology import disk, opening
        m = opening(m, disk(1)) if m.sum() > 30 else m
        lab = sk_label(m)
    except ImportError:
        from scipy.ndimage import binary_opening, label as sp_label
        disk1 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
        m = binary_opening(m, structure=disk1) if m.sum() > 30 else m
        lab, _ = sp_label(m)
    if lab.max():
        sizes = np.bincount(lab.ravel())
        keep = sizes >= 8
        keep[0] = False
        m = keep[lab]
    soft = np.clip(diff / (2.0 * tau), 0.0, 1.0) * inside
    return m.astype(np.uint8), np.rint(soft * 255).astype(np.uint8)


def photometric_cf_sample(
    bg_u8: np.ndarray,
    bg_rt01: np.ndarray,
    gen01: np.ndarray,
    hole: np.ndarray,
    dist_thin: np.ndarray,
    r_max: float = 0.85,
    min_tau: float = 0.06,
    sigma_d: float = 4.0,
    return_untapered: bool = False,
):
    """Counterfactual decoded-pair photometric rendering + spatially-gated soft label.

    Cancels decoder blur/color shift via D(z_bg) - D(z_gen), renders multiplicatively onto
    untouched native pixels I_bg * (1 - r), and gates soft supervision by Euclidean distance
    to the conditioning thin mask so thin-crack precision is preserved without halo thickening.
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
        return (syn_u8, z, z, z) if return_untapered else (syn_u8, z, z)
    try:
        tau = max(min_tau, _otsu_1d(vals))
    except ValueError:
        tau = min_tau

    soft_un = np.clip(r / (2.0 * tau), 0.0, 1.0) * inside
    w_spatial = np.exp(-0.5 * (dist_thin / float(sigma_d)) ** 2).astype(np.float32)
    soft = soft_un * w_spatial
    hard = ((r > tau) & (dist_thin <= 2.0 * float(sigma_d)) & inside).astype(np.uint8)
    soft_u8 = np.clip(np.rint(soft * 255.0), 0, 255).astype(np.uint8)
    if return_untapered:
        soft_un_u8 = np.clip(np.rint(soft_un * 255.0), 0, 255).astype(np.uint8)
        return syn_u8, soft_u8, hard, soft_un_u8
    return syn_u8, soft_u8, hard


def iou(a, b):
    a, b = a > 0, b > 0
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 1.0


def sample_bg_indices(bg_df: pd.DataFrame, n: int, rng: np.random.Generator,
                      ccic_frac: float | None = None) -> tuple[np.ndarray, float]:
    """Sample n background row indices; optionally stratify to an exact CCIC fraction."""
    if len(bg_df) == 0:
        raise ValueError("background manifest is empty")
    sources = bg_df["source"].to_numpy() if "source" in bg_df.columns else np.full(len(bg_df), "unknown")
    if ccic_frac is None:
        idx = rng.integers(len(bg_df), size=n)
    else:
        f = float(ccic_frac)
        if not (0.0 <= f <= 1.0):
            raise ValueError(f"bg_ccic_frac must be in [0, 1], got {f}")
        ccic_idx = np.flatnonzero(sources == "ccic_negative")
        c5_idx = np.flatnonzero(sources == "crack500_nocrack")
        n_ccic = int(round(n * f))
        n_c5 = n - n_ccic
        if n_ccic > 0 and len(ccic_idx) == 0:
            raise ValueError("bg_ccic_frac requested CCIC backgrounds, but bg.csv has none")
        if n_c5 > 0 and len(c5_idx) == 0:
            raise ValueError("bg_ccic_frac requested CRACK500 backgrounds, but bg.csv has none")
        parts = []
        if n_ccic > 0:
            parts.append(rng.choice(ccic_idx, size=n_ccic, replace=True))
        if n_c5 > 0:
            parts.append(rng.choice(c5_idx, size=n_c5, replace=True))
        idx = rng.permutation(np.concatenate(parts))
    actual = float((sources[idx] == "ccic_negative").mean()) if len(idx) else 0.0
    return idx, actual


# ------------------------------------------------------------ student pools
def load_student(ckpt_fp, m11):
    ck = torch.load(ckpt_fp, map_location="cpu", weights_only=False)
    student = m11.TinyUNet(w=(32, 64, 96), tem=128)
    student.load_state_dict(ck["ema_state"], strict=True)
    return student.to(DEV).eval(), ck


def load_decoder(kind, vae, lite_ckpt: Path | str | None = None):
    if kind == "taesd":
        return None
    if kind == "taesd_lite":
        s31 = load_script("31_optionB_taesd_lite.py", "s31_lite")
        if lite_ckpt is not None:
            ck_fp = Path(lite_ckpt)
        elif TAESD_LITE_CCIC_CKPT.exists():
            ck_fp = TAESD_LITE_CCIC_CKPT
        else:
            log(f"[pool] WARNING {TAESD_LITE_CCIC_CKPT.name} not found; falling back to legacy {TAESD_LITE_LEGACY_CKPT.name}")
            ck_fp = TAESD_LITE_LEGACY_CKPT
        ck = torch.load(ck_fp, map_location="cpu", weights_only=False)
        lite = s31.TAESDLiteDecoder(tuple(ck.get("chs", (64, 48, 32, 16))))
        lite.load_state_dict(ck["state_dict"])
        return lite.to(DEV).eval()
    raise ValueError(kind)


@torch.no_grad()
def student_raw_pool(gen_dir: Path, out_fp: Path, n_raw: int, seed: int, decoder="taesd",
                     texture=True, student_ckpt: Path | None = None, chunk=16,
                     bg_ccic_frac: float | None = None, lite_ckpt: Path | str | None = None,
                     render: str = "rgb", sigma_d: float = 4.0) -> dict:
    """Generate n_raw pairs with the run's student, mask bank and background pool."""
    if render not in ("rgb", "photometric_cf"):
        raise ValueError(f"unknown render mode {render}")
    out_fp = Path(out_fp)
    meta_fp = out_fp.with_suffix(".json")
    if out_fp.exists() and meta_fp.exists():
        return read_json(meta_fp)
    gen_dir = Path(gen_dir)
    os.environ["DIFFRES_BG_MANIFEST"] = str(gen_dir / "bg.csv")
    os.environ["DIFFRES_MASK_BANK"] = str(gen_dir / "masks.npy")
    s12 = load_script("12_rejection_gate_and_dsyn.py", "s12_gate")
    s11g = load_script("11g_train_direct_x0_student.py", "s11g_student")
    m11, e04b = s12.M11, s12.E04B
    student, ck = load_student(student_ckpt or gen_dir / "student" / "ckpt_student_direct_x0.pt", m11)
    unet, _, vae, _, scaling = e04b.build_latent_stack(str(ck["args"]["base_ckpt"]), DEV)
    del unet
    torch.cuda.empty_cache()
    lite = load_decoder(decoder, vae, lite_ckpt=lite_ckpt)
    bank = str(gen_dir / "masks.npy")
    raw_masks = np.load(bank).astype(np.float32)
    hard_bank, holes_all = s11g.build_mask_bank(m11, bank)
    bg_df = read_manifest_csv(gen_dir / "bg.csv")
    n_bg = len(bg_df)
    bg_latents, bg_imgs = m11.build_eval_bg_latents(vae, float(scaling), n_bg, DEV)

    bg_rt_np, dist_all = None, None
    if render == "photometric_cf":
        from scipy.ndimage import distance_transform_edt
        dist_all = [distance_transform_edt(~(m > 0.5)).astype(np.float32) for m in raw_masks]
        bg_rt_parts = []
        for i in range(0, len(bg_latents), 16):
            zb = bg_latents[i:i + 16].float().to(DEV)
            if lite is None:
                rt = m11.decode_basis(vae, zb, float(scaling)).float().cpu()
            else:
                with torch.autocast("cuda", amp_dtype()):
                    rt = ((lite(zb) + 1.0) / 2.0).clamp(0, 1).float().cpu()
            bg_rt_parts.append(rt.permute(0, 2, 3, 1).numpy())
        bg_rt_np = np.concatenate(bg_rt_parts, axis=0)

    rng = np.random.default_rng(seed)
    all_bi, bg_ccic_actual = sample_bg_indices(bg_df, n_raw, rng, ccic_frac=bg_ccic_frac)
    keys = ("imgs", "mask", "relabel", "soft") + (("soft_cf", "hard_cf", "soft_untapered") if render == "photometric_cf" else ())
    out = {k: [] for k in keys}
    lapvar, align, align_cf, mask_idx, bg_idx = [], [], [], [], []
    t_gen, done = 0.0, 0
    t0 = time.perf_counter()
    with PowerMeter() as pm:
        while done < n_raw:
            b = min(chunk, n_raw - done)
            mi = rng.integers(len(raw_masks), size=b)
            bi = all_bi[done:done + b]
            sel_m, sel_b = torch.as_tensor(mi), torch.as_tensor(bi)
            torch.cuda.synchronize()
            tg = time.perf_counter()
            z0 = s11g.sample_student(student, bg_latents[sel_b].float().to(DEV),
                                     hard_bank[sel_m].float().to(DEV), seed + 7919 * (done + 1), DEV)
            if lite is None:
                dec = m11.decode_basis(vae, z0, float(scaling))
            else:
                with torch.autocast("cuda", amp_dtype()):
                    dec = ((lite(z0.float()) + 1.0) / 2.0).clamp(0, 1).float().cpu()
            torch.cuda.synchronize()
            t_gen += time.perf_counter() - tg
            bg_u8 = bg_imgs[sel_b].permute(0, 2, 3, 1).numpy()
            if render == "rgb":
                bg01 = bg_imgs[sel_b].float() / 255.0
                mpx = torch.stack([torch.from_numpy(holes_all[int(k)]) for k in mi])[:, None].float()
                img = (mpx * dec + (1.0 - mpx) * bg01).clamp(0, 1)
                if texture:
                    grain = torch.randn(*img.shape, generator=torch.Generator().manual_seed(seed + 104729 + done))
                    img = s12.texture_pass(img, mpx, TEX_LAM, TEX_ALPHA, grain=grain)
                img_u8 = (img * 255.0).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()
                img_f = img.permute(0, 2, 3, 1).float().numpy()
                for j in range(b):
                    thin = (raw_masks[int(mi[j])] > 0.5).astype(np.uint8)
                    hole = holes_all[int(mi[j])]
                    rl, soft = relabel_from_pixels(img_u8[j], bg_u8[j], hole)
                    out["imgs"].append(img_u8[j]); out["mask"].append(thin)
                    out["relabel"].append(rl); out["soft"].append(soft)
                    lapvar.append(s12.lapvar_128(s12.crop_square(img_f[j], hole)))
                    align.append(iou(rl, thin))
            else:
                dec_np = dec.float().cpu().permute(0, 2, 3, 1).numpy()
                syn_batch, scf_batch, hcf_batch, sun_batch = [], [], [], []
                for j in range(b):
                    km, kb = int(mi[j]), int(bi[j])
                    syn_u8, scf_u8, hcf_u8, sun_u8 = photometric_cf_sample(
                        bg_u8[j], bg_rt_np[kb], dec_np[j], holes_all[km], dist_all[km],
                        sigma_d=sigma_d, return_untapered=True,
                    )
                    syn_batch.append(syn_u8); scf_batch.append(scf_u8)
                    hcf_batch.append(hcf_u8); sun_batch.append(sun_u8)
                if texture:
                    mpx = torch.stack([torch.from_numpy(holes_all[int(k)]) for k in mi])[:, None].float()
                    img_t = torch.from_numpy(np.stack(syn_batch)).permute(0, 3, 1, 2).float() / 255.0
                    grain = torch.randn(*img_t.shape, generator=torch.Generator().manual_seed(seed + 104729 + done))
                    img_t = s12.texture_pass(img_t, mpx, TEX_LAM, TEX_ALPHA, grain=grain)
                    syn_batch = list((img_t * 255.0).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy())
                for j in range(b):
                    km = int(mi[j])
                    thin = (raw_masks[km] > 0.5).astype(np.uint8)
                    hole = holes_all[km]
                    rl, soft = relabel_from_pixels(syn_batch[j], bg_u8[j], hole)
                    syn_f = syn_batch[j].astype(np.float32) / 255.0
                    out["imgs"].append(syn_batch[j]); out["mask"].append(thin)
                    out["relabel"].append(rl); out["soft"].append(soft)
                    out["soft_cf"].append(scf_batch[j]); out["hard_cf"].append(hcf_batch[j])
                    out["soft_untapered"].append(sun_batch[j])
                    lapvar.append(s12.lapvar_128(s12.crop_square(syn_f, hole)))
                    align.append(iou(rl, thin))
                    align_cf.append(iou(hcf_batch[j], thin))
            mask_idx.extend(mi.tolist()); bg_idx.extend(bi.tolist())
            done += b
    arrays = {k: np.stack(v) for k, v in out.items()}
    extra_npz = dict(align_cf_iou=np.array(align_cf, np.float32)) if render == "photometric_cf" else {}
    save_npz_atomic(out_fp, **arrays, lapvar=np.array(lapvar, np.float32), align_iou=np.array(align, np.float32),
                    mask_idx=np.array(mask_idx), bg_idx=np.array(bg_idx), **extra_npz)
    meta = dict(kind="student", gen_dir=str(gen_dir), n=n_raw, seed=seed, decoder=decoder, texture=texture,
                render=render, sigma_d=(float(sigma_d) if render == "photometric_cf" else None),
                student_ckpt=str(student_ckpt or gen_dir / "student" / "ckpt_student_direct_x0.pt"),
                bg_ccic_frac_req=bg_ccic_frac, bg_ccic_frac_actual=round(bg_ccic_actual, 4),
                gpu_ms_per_img=round(1000 * t_gen / n_raw, 3),
                gpu_joules_per_img=round(pm.joules / n_raw, 4) if pm.joules else None,
                seconds=round(time.perf_counter() - t0, 1),
                lapvar_band_pass=float(np.mean((np.array(lapvar) >= TAU_BLUR) & (np.array(lapvar) <= TAU_UPPER))),
                align_iou_median=float(np.median(align)),
                align_cf_iou_median=(float(np.median(align_cf)) if align_cf else None))
    write_json(meta_fp, meta)
    del student, vae, bg_latents, bg_imgs, lite
    gc.collect()
    torch.cuda.empty_cache()
    log(f"[pool] {out_fp.name}: {n_raw} samples ({render}), {meta['gpu_ms_per_img']} GPU-ms/img, "
        f"align IoU median {meta['align_iou_median']:.3f}")
    return meta


# ---------------------------------------------------------------- controls
def control_raw_pool(kind: str, train_csv: Path, bg_csv: Path, out_fp: Path, n: int, seed: int,
                     bg_ccic_frac: float | None = None) -> dict:
    """cutpaste | poisson | bgneg, built from the replicate's N real pairs and its background pool."""
    out_fp = Path(out_fp)
    meta_fp = out_fp.with_suffix(".json")
    if out_fp.exists() and meta_fp.exists():
        return read_json(meta_fp)
    s28 = load_script("28_seg_shootout.py", "s28_seg")
    tr = read_manifest_csv(train_csv)
    real_x = [read_rgb_256(p) for p in tr["filepath"]]
    real_y = [read_mask_256(p) for p in tr["mask_filepath"]]
    bg_df = read_manifest_csv(bg_csv)
    bgs = [read_square_256(p) for p in bg_df["filepath"]]
    rng = np.random.default_rng(seed)
    all_bi, bg_ccic_actual = sample_bg_indices(bg_df, n, rng, ccic_frac=bg_ccic_frac)
    xs, ys = [], []
    t0 = time.perf_counter()
    for i in range(n):
        bg = bgs[int(all_bi[i])]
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
    save_npz_atomic(out_fp, imgs=np.stack(xs), mask=np.stack(ys), bg_idx=all_bi)
    meta = dict(kind=kind, n=n, seed=seed, train_csv=str(train_csv), bg_csv=str(bg_csv),
                bg_ccic_frac_req=bg_ccic_frac, bg_ccic_frac_actual=round(bg_ccic_actual, 4),
                seconds=round(time.perf_counter() - t0, 1))
    write_json(meta_fp, meta)
    log(f"[pool] {out_fp.name}: {n} {kind} samples (ccic_frac {bg_ccic_actual:.2f})")
    return meta


# ------------------------------------------------------------------- specs
def write_spec(spec_fp: Path, raw_fp: Path, select="first", label="mask", n=500, **extra) -> Path:
    spec = dict(raw=str(Path(raw_fp).resolve()), select=select, label=label, n=int(n), **extra)
    write_json(spec_fp, spec)
    return Path(spec_fp)


def resolve_indices(spec: dict, z) -> np.ndarray:
    m = len(z["imgs"])
    sel = spec.get("select", "first")
    if sel == "first":
        idx = np.arange(m)
    elif sel == "lapvar_band":
        lv = z["lapvar"]
        idx = np.nonzero((lv >= TAU_BLUR) & (lv <= TAU_UPPER))[0]
    elif sel == "utility_drop":
        score = np.load(spec["score_file"])
        cut = np.quantile(score, float(spec.get("drop_frac", 0.3)))
        idx = np.nonzero(score > cut)[0]
    elif sel == "align_drop":
        cut = np.quantile(z["align_iou"], float(spec.get("drop_frac", 0.3)))
        idx = np.nonzero(z["align_iou"] > cut)[0]
    else:
        raise ValueError(f"unknown select {sel}")
    n = int(spec.get("n", len(idx)))
    if len(idx) < n:
        log(f"[pool] WARNING {spec.get('raw')}: select={sel} kept {len(idx)} < n={n}")
    return idx[:n]


def load_pool(spec_fp) -> tuple[np.ndarray, np.ndarray, float]:
    """Returns (imgs uint8 [n,256,256,3], labels uint8 [n,256,256], label_scale)."""
    spec = read_json(spec_fp)
    z = np.load(spec["raw"])
    idx = resolve_indices(spec, z)
    label = spec.get("label", "mask")
    if label not in z.files:
        raise KeyError(f"{spec['raw']} has no label '{label}' (keys {z.files})")
    return z["imgs"][idx], z[label][idx], (255.0 if label in SOFT_LABELS else 1.0)

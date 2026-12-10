"""Synthetic training pools.

A *raw pool* is one ``.npz`` holding images plus every label variant and
per-sample score. A *pool spec* (``.pool.json``) selects samples and a label
variant from a raw pool, so gates and label modes cost no extra disk:

    {"raw": "<path>.npz", "select": "first" | "lapvar_band" | "utility_drop",
     "label": "mask" | "relabel" | "soft", "n": 500, ...}

Raw-pool keys:
  imgs      uint8 [M,256,256,3]
  mask      uint8 [M,256,256]  synthetic thin mask (the label used so far)
  relabel   uint8 [M,256,256]  mask re-derived from the generated pixels (Phase 2.1)
  soft      uint8 [M,256,256]  soft label 0..255 from the same darkening map
  lapvar    float [M]          crack-crop Laplacian variance (legacy sharpness gate)
  align_iou float [M]          IoU(relabel, mask): label/image agreement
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
DEV = os.environ.get("EDGE_DEV", "cuda")


# ------------------------------------------------------------------ labels
def relabel_from_pixels(gen_u8: np.ndarray, bg_u8: np.ndarray, hole: np.ndarray, min_tau=0.06):
    """Crack = pixels inside the hole that the generator made darker than the clean background."""
    from skimage.filters import threshold_otsu
    from skimage.measure import label as sk_label
    from skimage.morphology import disk, opening
    w = np.array([0.299, 0.587, 0.114], np.float32)
    diff = (bg_u8.astype(np.float32) @ w - gen_u8.astype(np.float32) @ w) / 255.0
    inside = hole > 0.5
    vals = diff[inside]
    if vals.size < 16 or float(vals.max()) <= min_tau:
        return np.zeros(hole.shape, np.uint8), np.zeros(hole.shape, np.uint8)
    try:
        tau = max(min_tau, float(threshold_otsu(vals)))
    except ValueError:
        tau = min_tau
    m = (diff > tau) & inside
    m = opening(m, disk(1)) if m.sum() > 30 else m
    lab = sk_label(m)
    if lab.max():
        sizes = np.bincount(lab.ravel())
        keep = sizes >= 8
        keep[0] = False
        m = keep[lab]
    soft = np.clip(diff / (2.0 * tau), 0.0, 1.0) * inside
    return m.astype(np.uint8), np.rint(soft * 255).astype(np.uint8)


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
                     bg_ccic_frac: float | None = None, lite_ckpt: Path | str | None = None) -> dict:
    """Generate n_raw pairs with the run's student, mask bank and background pool."""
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

    rng = np.random.default_rng(seed)
    all_bi, bg_ccic_actual = sample_bg_indices(bg_df, n_raw, rng, ccic_frac=bg_ccic_frac)
    keys = ("imgs", "mask", "relabel", "soft")
    out = {k: [] for k in keys}
    lapvar, align, mask_idx, bg_idx = [], [], [], []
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
            bg01 = bg_imgs[sel_b].float() / 255.0
            mpx = torch.stack([torch.from_numpy(holes_all[int(k)]) for k in mi])[:, None].float()
            img = (mpx * dec + (1.0 - mpx) * bg01).clamp(0, 1)
            if texture:
                grain = torch.randn(*img.shape, generator=torch.Generator().manual_seed(seed + 104729 + done))
                img = s12.texture_pass(img, mpx, TEX_LAM, TEX_ALPHA, grain=grain)
            img_u8 = (img * 255.0).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()
            img_f = img.permute(0, 2, 3, 1).float().numpy()
            bg_u8 = bg_imgs[sel_b].permute(0, 2, 3, 1).numpy()
            for j in range(b):
                thin = (raw_masks[int(mi[j])] > 0.5).astype(np.uint8)
                hole = holes_all[int(mi[j])]
                rl, soft = relabel_from_pixels(img_u8[j], bg_u8[j], hole)
                out["imgs"].append(img_u8[j]); out["mask"].append(thin)
                out["relabel"].append(rl); out["soft"].append(soft)
                lapvar.append(s12.lapvar_128(s12.crop_square(img_f[j], hole)))
                align.append(iou(rl, thin))
            mask_idx.extend(mi.tolist()); bg_idx.extend(bi.tolist())
            done += b
    arrays = {k: np.stack(v) for k, v in out.items()}
    save_npz_atomic(out_fp, **arrays, lapvar=np.array(lapvar, np.float32), align_iou=np.array(align, np.float32),
                    mask_idx=np.array(mask_idx), bg_idx=np.array(bg_idx))
    meta = dict(kind="student", gen_dir=str(gen_dir), n=n_raw, seed=seed, decoder=decoder, texture=texture,
                student_ckpt=str(student_ckpt or gen_dir / "student" / "ckpt_student_direct_x0.pt"),
                bg_ccic_frac_req=bg_ccic_frac, bg_ccic_frac_actual=round(bg_ccic_actual, 4),
                gpu_ms_per_img=round(1000 * t_gen / n_raw, 3),
                gpu_joules_per_img=round(pm.joules / n_raw, 4) if pm.joules else None,
                seconds=round(time.perf_counter() - t0, 1),
                lapvar_band_pass=float(np.mean((np.array(lapvar) >= TAU_BLUR) & (np.array(lapvar) <= TAU_UPPER))),
                align_iou_median=float(np.median(align)))
    write_json(meta_fp, meta)
    del student, vae, bg_latents, bg_imgs, lite
    gc.collect()
    torch.cuda.empty_cache()
    log(f"[pool] {out_fp.name}: {n_raw} samples, {meta['gpu_ms_per_img']} GPU-ms/img, "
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
    return z["imgs"][idx], z[label][idx], (255.0 if label == "soft" else 1.0)

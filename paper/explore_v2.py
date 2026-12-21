"""POST-FREEZE EXPLORATORY v2: Reviewer-Proofing Ablations & Native-Scale Tiled Evaluation.

Strictly post-freeze exploratory module (never modifies records/freeze.json or frozen confirmatory
artifacts). Runs on the exact same sealed adapt/test halves, CRACK500 replicates, seeds, backbones,
validation sets, and scorer as `paper.confirm` and `paper.explore`, PLUS evaluates every trained model
at native sensor resolution via sliding-window 256x256 tiled inference (2x2 on 512x512 CRKWH100 and
CrackLS315; 4x4 on 1024x1024 Stone331; native d=2 px tolerance).

Arms implemented (all 100% resumable per-job JSON):
  1. explore_proc_dark        100% zero-parameter procedural reflectance darkening I_syn = I_bg*(1 - r_proc)
                              on BOTH source and target (0 B neural weights anywhere) + identical veto W.
  2. explore_poisson_cutpaste 100% non-generative gradient-domain seamless Poisson blending (Perez 2003)
                              on BOTH source and target + identical veto mask W.
  3. explore_nnpu             Pure pixelwise Non-Negative PU Risk (Kiryo et al., NeurIPS 2017) on the
                              unvetoed CoRe-Edge target counterfactual pool (zero unvetoed Soft-Dice).
  4. explore_dacs_ce          Pure unweighted Cross-Entropy DACS (Tranheden et al., WACV 2021) without
                              Soft-Dice logit compression, testing tau_conf = 0.968 directly.
  5. explore_fmu              Zero-generator Fourier-amplitude spectral blending + EMA uncertainty
                              self-training (inspired by FMU-UDA, Bhattacharya et al., CACAIE 2025).
  6. explore_core_calibrated  CoRe-Edge target pool relabeled with IAD's sharper [tau/4, tau] coupled
                              mapping to isolate threshold calibration vs. architecture.
  7. explore_oracle_conv      Fully converged Target-Supervised Oracle (80 epochs, ~1,000 steps, CCIC
                              warm-start, ROI-masked val selection, evaluated at 256 px and tiled).
  8. tiled_*                  Native-scale tiled re-evaluation of core frozen arms (tiled_source_core,
                              tiled_vm_core, tiled_vm_iad, tiled_vm_cutpaste).

Usage (workstation, after `paper.confirm run` has finished):
    python -m paper.explore_v2 run --config configs/paper/confirm.yaml --preset fast --workers 6
    python -m paper.explore_v2 run --config configs/paper/confirm.yaml --preset full --workers 6
    python -m paper.explore_v2 report --config configs/paper/confirm.yaml
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from . import evalsets, grid, heldout, stats
from .breakthrough_probe import (build_veto_supervision, build_vm_target_pool, ensure_source_scorer,
                                 harvest_veto_target_patches, masked_bce_dice_loss)
from .ccic_pretrain import MEAN, STD
from .common import (ROOT, amp_dtype, load_config, load_script, log, make_grad_scaler, manifests_dir, read_json,
                     read_manifest_csv, read_mask_256, read_rgb_256, read_square_256, save_npz_atomic, set_seed,
                     work_dir, write_json)
from .confirm import load_freeze, load_long, per_run_pooled
from .core_edge_adapt import get_target_split
from .explore import (EMA_ALPHA, METRICS, ORACLE_SPLIT_SEED, check_confirm_finished, classmix_mask, confidence_weight,
                      dacs_mix, ema_update, oracle_split, sealed_halves)
from .generator import gen_dir
from .pools import _otsu_1d, load_pool
from .run import _run_parallel
from .seg import SWEEP_THRESHOLDS, _hist_ge_thresholds, ap_from_sweep, best_threshold, build_net, score_eval, scores
from .vm_uda_eval import SEALED_OFFSETS, vm_root

ALL_ARMS = [
    "explore_oracle_conv",
    "explore_proc_dark",
    "explore_proc_dark_unvetoed",
    "explore_proc_dark_thick",
    "explore_proc_dark_multiscale",
    "explore_poisson_cutpaste",
    "explore_nnpu",
    "explore_nnpu_exact",
    "explore_dacs_ce",
    "explore_dacs_ce_wide",
    "explore_fmu",
    "explore_fmu_srcpool",
    "explore_core_calibrated",
    "tiled_source_core",
    "tiled_vm_core",
    "tiled_vm_iad",
    "tiled_vm_cutpaste",
]

REVIEWER_FIX_ARMS = [
    "explore_proc_dark_thick",
    "explore_nnpu_exact",
    "explore_dacs_ce_wide",
    "explore_fmu_srcpool",
]

PATH2_ARMS = [
    "explore_proc_dark_multiscale",
    "dc_source_core",
    "dc_vm_core",
    "dc_proc_dark",
    "dc_proc_dark_multiscale",
    "bip_source_core",
    "bip_vm_core",
    "bip_poisson_cutpaste",
    "bip_proc_dark",
]

DEEPCRACK_ARMS = {"dc_source_core", "dc_vm_core", "dc_proc_dark", "dc_proc_dark_multiscale"}
BIPARTITE_ARMS = {"bip_source_core", "bip_vm_core", "bip_poisson_cutpaste", "bip_proc_dark"}

WIDE_THR_GRID = np.concatenate([np.linspace(0.01, 0.19, 10), np.linspace(0.20, 0.80, 13)])


def explore2_root(cfg: dict) -> Path:
    p = work_dir(cfg) / "explore_v2"
    p.mkdir(parents=True, exist_ok=True)
    return p


def job_result_fp(root: Path, job: dict) -> Path:
    return root / "results" / job["arm"] / f"{job['name']}.json"


# ===================================================================== 1. Procedural Darkening (0 B Neural)
def procedural_darkening_sample(
    bg_u8: np.ndarray,
    thin_mask: np.ndarray,
    hole: np.ndarray,
    rng: np.random.Generator,
    r_max: float = 0.85,
    sigma_d: float = 4.0,
    width_range: tuple[float, float] = (0.75, 2.20),
    log_uniform_width: bool = False,
    width_override: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-parameter analytical multiplicative reflectance darkening on a thin stochastic walk.

    Synthesizes an inhomogeneous multi-scale Gaussian darkening field r_proc(x) in [0, r_max]
    confined strictly inside `hole`, renders I_syn = I_bg * (1 - r_proc), and produces the exact
    same self-consistent Otsu+distance-tapered soft label Y_CF (Eq. 3) as CoRe-Edge.
    Zero neural parameters, zero decoder bias, <2 ms pure CPU.
    """
    H, W = thin_mask.shape
    m_bin = thin_mask > 0.5
    dist = distance_transform_edt(~m_bin).astype(np.float32)

    w_lo, w_hi = float(width_range[0]), float(width_range[1])
    if width_override is not None:
        width = float(width_override)
    elif log_uniform_width:
        width = float(np.exp(rng.uniform(np.log(w_lo), np.log(w_hi))))
    else:
        width = float(rng.uniform(w_lo, w_hi))
    depth = float(rng.uniform(0.28, 0.72))

    n1 = gaussian_filter(rng.standard_normal((H, W)).astype(np.float32), sigma=float(rng.uniform(2.5, 5.0)))
    n2 = gaussian_filter(rng.standard_normal((H, W)).astype(np.float32), sigma=float(rng.uniform(7.0, 14.0)))
    n1 = n1 / (float(n1.std()) + 1e-6)
    n2 = n2 / (float(n2.std()) + 1e-6)
    mod = np.clip(1.0 + 0.28 * n1 + 0.18 * n2, 0.35, 1.45)

    w_map = np.clip(width * (1.0 + 0.25 * n2), max(0.55, 0.7 * w_lo), max(3.0, 1.35 * w_hi))
    profile = np.exp(-0.5 * (dist / w_map) ** 2).astype(np.float32)
    r_proc = np.clip(depth * profile * mod, 0.0, r_max) * hole.astype(np.float32)

    bg_f = bg_u8.astype(np.float32) / 255.0
    syn_u8 = np.clip(bg_f * (1.0 - r_proc[:, :, None]) * 255.0, 0.0, 255.0).round().astype(np.uint8)

    inside = hole > 0.5
    vals = r_proc[inside]
    tau = max(0.06, _otsu_1d(vals)) if vals.size >= 16 and float(vals.max()) > 0.06 else 0.06
    taper = np.exp(-0.5 * (dist / float(sigma_d)) ** 2).astype(np.float32)
    soft = np.clip(r_proc / (2.0 * tau), 0.0, 1.0) * taper * inside.astype(np.float32)
    return syn_u8, np.clip(soft * 255.0, 0.0, 255.0).round().astype(np.uint8)


def _make_hole(mask01: np.ndarray, dilate_px: int = 6, feather: float = 4.0) -> np.ndarray:
    """Pure-CPU feathered crack corridor hole identical to scripts/11_train_inpaint_and_distill.py:make_hole."""
    from skimage.morphology import dilation, disk
    return gaussian_filter(dilation(mask01 > 0.5, disk(dilate_px)).astype(np.float32), feather)


def _build_proc_dark_pool_worker(args: tuple) -> str:
    log_uniform = False
    if len(args) == 9:
        masks_npy, bgs, psrc, out_fp, n_samples, seed, tau_veto, dilate_px, sigma_d = args
        width_range, bg_groups = (0.75, 2.20), None
    elif len(args) == 11:
        masks_npy, bgs, psrc, out_fp, n_samples, seed, tau_veto, dilate_px, sigma_d, width_range, bg_groups = args
    else:
        (masks_npy, bgs, psrc, out_fp, n_samples, seed, tau_veto, dilate_px,
         sigma_d, width_range, bg_groups, log_uniform) = args
    out_fp = Path(out_fp)
    if out_fp.exists():
        return str(out_fp)
    raw_masks = np.load(masks_npy).astype(np.float32)
    w_lo, w_hi = float(width_range[0]), float(width_range[1])
    if log_uniform:
        # Multi-scale bank of 4 discrete hole corridors (6, 8, 10, 12 px) matched per-draw to sampled w0
        hole_levels = (6, 8, 10, 12)
        hole_bank = {d: [_make_hole(m, dilate_px=d, feather=4.0) for m in raw_masks] for d in hole_levels}
        hole_dil, eff_sigma_d = -1, -1.0
    else:
        hole_dil = max(6, int(round(w_hi * 2.2)))
        eff_sigma_d = max(float(sigma_d), float(w_hi) * 1.4)
        holes = [_make_hole(m, dilate_px=hole_dil, feather=4.0) for m in raw_masks]
    rng = np.random.default_rng(seed)
    imgs, ys, ws = [], [], []
    n_bg, n_m = len(bgs), len(raw_masks)
    g0 = np.nonzero(bg_groups == 0)[0] if bg_groups is not None else None
    g1 = np.nonzero(bg_groups == 1)[0] if bg_groups is not None else None
    strat = (g0 is not None and g1 is not None and len(g0) > 0 and len(g1) > 0)
    for k in range(n_samples):
        if strat:
            pool_idx = g1 if (k % 2 == 0) else g0
            bi = int(pool_idx[int(rng.integers(0, len(pool_idx)))])
        else:
            bi = int(rng.integers(0, n_bg))
        mi = k % n_m
        if log_uniform:
            w0 = float(np.exp(rng.uniform(np.log(w_lo), np.log(w_hi))))
            req_dil = max(6, int(round(w0 * 2.2)))
            d_key = min(hole_levels, key=lambda d: abs(d - req_dil))
            hole_k = hole_bank[d_key][mi]
            sig_k = max(float(sigma_d), w0 * 1.4)
            syn_u8, soft_u8 = procedural_darkening_sample(
                bgs[bi], raw_masks[mi], hole_k, rng, sigma_d=sig_k,
                width_range=width_range, log_uniform_width=True, width_override=w0,
            )
        else:
            hole_k = holes[mi]
            syn_u8, soft_u8 = procedural_darkening_sample(
                bgs[bi], raw_masks[mi], hole_k, rng, sigma_d=eff_sigma_d, width_range=width_range
            )
        if psrc is not None:
            y_p, w_p = build_veto_supervision(
                soft_u8, hole_k, psrc[bi], tau_veto=tau_veto, dilate_px=dilate_px,
                tau_pos=None, max_veto_quantile=0.90,
            )
            ws.append(w_p)
            ys.append(y_p)
        else:
            ys.append(soft_u8)
        imgs.append(syn_u8)
    ys_arr = np.stack(ys)
    if psrc is not None:
        save_npz_atomic(out_fp, imgs=np.stack(imgs), y_pure=ys_arr, w_pure=np.stack(ws))
    else:
        save_npz_atomic(out_fp, imgs=np.stack(imgs), y_soft=ys_arr)
    write_json(out_fp.with_suffix(".json"), dict(
        width_range=list(width_range), log_uniform_width=bool(log_uniform),
        hole_dil=hole_dil, sigma_d=eff_sigma_d,
        stratified_bg=bool(strat), mean_crack_pct_gt03=round(float((ys_arr > 76).mean() * 100.0), 3),
        mean_crack_pct_gt05=round(float((ys_arr > 127).mean() * 100.0), 3),
    ))
    return str(out_fp)


# ===================================================================== 2. Seamless Poisson Cut-Paste
def poisson_blend_crack(
    src_u8: np.ndarray,
    src_mask: np.ndarray,
    bg_u8: np.ndarray,
    dilate_r: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact gradient-domain Poisson editing (Perez et al., SIGGRAPH 2003) of a source crack onto bg_u8.

    Solves the exact discrete Dirichlet Poisson equation div(grad U) = div(grad S) over the dilated
    crack domain Omega with boundary condition U|_dOmega = T|_dOmega using sparse LU (`spsolve`).
    Guarantees zero sub-pixel bbox shift, exact boundary continuity (zero seam), and surface invariance
    outside Omega.
    """
    from scipy.sparse import lil_matrix
    from scipy.sparse.linalg import spsolve

    m = src_mask > 0.5
    if not m.any():
        return bg_u8.copy(), np.zeros(m.shape, np.uint8)
    m_dil = binary_dilation(m, iterations=dilate_r) if dilate_r > 0 else m.copy()
    H, W = m.shape
    m_dil[0, :] = m_dil[-1, :] = m_dil[:, 0] = m_dil[:, -1] = False
    ys, xs = np.nonzero(m_dil)
    n_pix = len(ys)
    if n_pix == 0:
        return bg_u8.copy(), np.zeros(m.shape, np.uint8)

    idx_map = np.full((H, W), -1, dtype=np.int32)
    idx_map[ys, xs] = np.arange(n_pix, dtype=np.int32)

    S = src_u8.astype(np.float64)
    T = bg_u8.astype(np.float64)
    A = lil_matrix((n_pix, n_pix), dtype=np.float64)
    b = np.zeros((n_pix, 3), dtype=np.float64)

    A.setdiag(4.0)
    b += 4.0 * S[ys, xs]
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ny, nx = ys + dy, xs + dx
        b -= S[ny, nx]
        n_idx = idx_map[ny, nx]
        in_omega = n_idx >= 0
        rows_in = np.nonzero(in_omega)[0]
        if rows_in.size:
            A[rows_in, n_idx[rows_in]] = -1.0
        rows_bd = np.nonzero(~in_omega)[0]
        if rows_bd.size:
            b[rows_bd] += T[ny[rows_bd], nx[rows_bd]]

    U = spsolve(A.tocsc(), b)
    if U.ndim == 1:
        U = U[:, None]
    out = bg_u8.copy()
    out[ys, xs] = np.clip(U, 0.0, 255.0).round().astype(np.uint8)
    return out, (m.astype(np.uint8) * 255)


def _build_poisson_pool_worker(args: tuple) -> str:
    rx_u8, ry_u8, bgs, psrc, out_fp, n_samples, seed, tau_veto, dilate_px = args
    out_fp = Path(out_fp)
    if out_fp.exists():
        return str(out_fp)
    rng = np.random.default_rng(seed)
    valid_src = [i for i in range(len(ry_u8)) if (ry_u8[i] > 0.5).sum() >= 30]
    imgs, ys, ws = [], [], []
    for _ in range(n_samples):
        si = int(valid_src[int(rng.integers(0, len(valid_src)))])
        bi = int(rng.integers(0, len(bgs)))
        sx, sy = rx_u8[si], ry_u8[si]
        krot = int(rng.integers(0, 4))
        if krot:
            sx = np.rot90(sx, krot).copy()
            sy = np.rot90(sy, krot).copy()
        if rng.random() < 0.5:
            sx = sx[:, ::-1].copy()
            sy = sy[:, ::-1].copy()
        syn_u8, y_u8 = poisson_blend_crack(sx, sy, bgs[bi], dilate_r=1)
        if psrc is not None:
            hole = binary_dilation(y_u8 > 127, iterations=4).astype(np.float32)
            y_p, w_p = build_veto_supervision(
                y_u8, hole, psrc[bi], tau_veto=tau_veto, dilate_px=dilate_px,
                tau_pos=None, max_veto_quantile=0.90,
            )
            ys.append(y_p)
            ws.append(w_p)
        else:
            ys.append(y_u8)
        imgs.append(syn_u8)
    if psrc is not None:
        save_npz_atomic(out_fp, imgs=np.stack(imgs), y_pure=np.stack(ys), w_pure=np.stack(ws))
    else:
        save_npz_atomic(out_fp, imgs=np.stack(imgs), y_soft=np.stack(ys))
    return str(out_fp)


# ===================================================================== 3. Calibrated CoRe-Edge Pool ([tau/4, tau])
def build_core_calibrated_pool(core_pool_fp: Path, out_fp: Path) -> Path:
    """Remap CoRe-Edge's r/(2*tau) soft labels to IAD's sharper [tau/4, tau] scale on identical images & veto W."""
    if out_fp.exists():
        return out_fp
    z = np.load(core_pool_fp)
    y_old = z["y_pure"].astype(np.float32) / 255.0
    y_new = np.clip((2.0 * y_old - 0.25) / 0.75, 0.0, 1.0)
    y_new_u8 = np.clip(y_new * 255.0, 0.0, 255.0).round().astype(np.uint8)
    save_npz_atomic(out_fp, imgs=z["imgs"], y_pure=y_new_u8, w_pure=z["w_pure"])
    return out_fp


# ===================================================================== 4. Pure Pixelwise nnPU Loss (Kiryo et al., 2017)
def pixelwise_nnpu_loss(
    logits: torch.Tensor,
    y_soft: torch.Tensor,
    roi: torch.Tensor,
    pi_p: float = 0.015,
    beta: float = 0.0,
    exact_prior_weight: bool = False,
) -> torch.Tensor:
    """Pixelwise Non-Negative PU Risk Estimator (Kiryo et al., NeurIPS 2017) with zero unvetoed Dice.

    Pixels with y_soft > 0.25 are known positives (P); pixels with y_soft <= 0.02 inside ROI are
    unlabeled (U) containing unknown real-crack prior pi_p. Using logistic loss l(z,+1)=softplus(-z),
    l(z,-1)=softplus(+z):
        R_hat_neg = R_u^- - pi_p * R_p^-
        If R_hat_neg >= beta:
          exact_prior_weight=True  -> exact Kiryo et al. unbiased risk: pi_p * R_p^+ + R_hat_neg
          exact_prior_weight=False -> class-reweighted variant:          0.5 * R_p^+ + R_hat_neg
        Else: take gradient step minimizing -R_hat_neg (Kiryo et al. Algorithm 1).
    """
    pos_m = (y_soft > 0.25).float() * roi
    unl_m = (y_soft <= 0.02).float() * roi
    n_pos = pos_m.sum().clamp_min(1.0)
    n_unl = unl_m.sum().clamp_min(1.0)

    l_pos = F.softplus(-logits)
    l_neg = F.softplus(logits)

    r_p_pos = (l_pos * pos_m).sum() / n_pos
    r_p_neg = (l_neg * pos_m).sum() / n_pos
    r_u_neg = (l_neg * unl_m).sum() / n_unl

    neg_risk = r_u_neg - pi_p * r_p_neg
    if neg_risk.item() < beta:
        # Kiryo et al. Algorithm 1 gradient-ascent step when empirical negative risk underflows
        return -neg_risk
    pos_w = float(pi_p) if exact_prior_weight else 0.5
    return pos_w * r_p_pos + neg_risk


def best_threshold_grid(P: torch.Tensor, Y: torch.Tensor, grid_vals: np.ndarray) -> float:
    """Validation threshold search over an arbitrary candidate threshold grid."""
    Yf = Y.float()
    best_t, best_d = 0.5, -1.0
    for t in grid_vals:
        pred = (P >= float(t)).float()
        d = 2.0 * (pred * Yf).sum().item() / max((pred.sum() + Yf.sum()).item(), 1.0)
        if d > best_d:
            best_d, best_t = d, float(t)
    return best_t


# ===================================================================== 5. Fourier-Morphology Spectral Blending (FMU)
def fda_amplitude_blend(src_01: torch.Tensor, tgt_01: torch.Tensor, beta: float = 0.05) -> torch.Tensor:
    """Low-frequency FFT amplitude transfer from unlabeled target frames onto labeled source frames (0 B generator)."""
    _, _, H, W = src_01.shape
    f_src = torch.fft.fft2(src_01.float(), dim=(-2, -1))
    f_tgt = torch.fft.fft2(tgt_01.float(), dim=(-2, -1))
    amp_s, pha_s = torch.abs(f_src), torch.angle(f_src)
    amp_t = torch.abs(f_tgt)

    amp_s_s = torch.fft.fftshift(amp_s, dim=(-2, -1))
    amp_t_s = torch.fft.fftshift(amp_t, dim=(-2, -1))
    b = max(1, int(round(min(H, W) * beta)))
    cy, cx = H // 2, W // 2
    amp_s_s[:, :, cy - b:cy + b + 1, cx - b:cx + b + 1] = amp_t_s[:, :, cy - b:cy + b + 1, cx - b:cx + b + 1]
    amp_mix = torch.fft.ifftshift(amp_s_s, dim=(-2, -1))

    f_mix = amp_mix * torch.exp(1j * pha_s)
    out = torch.fft.ifft2(f_mix, dim=(-2, -1)).real
    return out.clamp(0.0, 1.0).to(src_01.dtype)


# ===================================================================== 6. Fast Exact Native-Scale Tiled Evaluation
def exact_fp16_ap(y_bin: np.ndarray, p_fp16: np.ndarray) -> float | None:
    """Exact Average Precision for float16 probabilities in [0, 1] via 65,536-bin bit-pattern histogram.

    Mathematically identical to `sklearn.metrics.average_precision_score(y_bin, p_fp16.astype(float32))`
    because IEEE-754 float16 in [0, 1] has at most 15,361 distinct bit patterns, yet runs in <0.08 s with
    O(1) extra memory even on 174M-pixel 1024x1024 Stone331 arrays (vs ~35 s and 1.5 GB in sklearn sort).
    """
    y = y_bin.astype(np.uint8, copy=False).ravel()
    total_pos = int(y.sum())
    if total_pos == 0:
        return None
    # Unsigned 16-bit bit representation of non-negative float16 is strictly order-preserving!
    # Adding +0.0 canonicalizes -0.0 (0x8000) -> +0.0 (0x0000).
    p_clamped = np.clip(np.asarray(p_fp16, dtype=np.float16), np.float16(0.0), np.float16(1.0)) + np.float16(0.0)
    codes = p_clamped.ravel().view(np.uint16).astype(np.int32)
    max_code = int(np.float16(1.0).view(np.uint16)) + 1  # 15361
    cnt_all = np.bincount(codes, minlength=max_code).astype(np.float64)
    cnt_pos = np.bincount(codes, weights=y, minlength=max_code).astype(np.float64)
    # Traverse descending score order (high -> low)
    nz = cnt_all > 0
    ca = cnt_all[nz][::-1]
    cp = cnt_pos[nz][::-1]
    tp = np.cumsum(cp)
    fp_plus_tp = np.cumsum(ca)
    prec = tp / fp_plus_tp
    rec = tp / float(total_pos)
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


@torch.no_grad()
def predict_tiled_one(net: torch.nn.Module, img_u8: np.ndarray, tile: int = 256, stride: int | None = None,
                      bs: int = 16) -> np.ndarray:
    """Run a 256x256 segmenter over a full native-resolution image (512x512 or 1024x1024) via tiling."""
    H, W, _ = img_u8.shape
    stride = stride or tile
    dev = next(net.parameters()).device
    mean_d, std_d = MEAN.to(dev), STD.to(dev)
    dt = amp_dtype()
    if H <= tile and W <= tile:
        t_in = torch.from_numpy(img_u8[None]).to(dev)
        xb = t_in.permute(0, 3, 1, 2).float() / 255.0
        with torch.autocast(device_type=dev.type, dtype=dt, enabled=(dev.type == "cuda")):
            p = torch.sigmoid(net((xb - mean_d) / std_d).float())[0, 0].half().cpu().numpy()
        return p

    ys = list(range(0, max(1, H - tile + 1), stride))
    xs = list(range(0, max(1, W - tile + 1), stride))
    if ys[-1] + tile < H:
        ys.append(H - tile)
    if xs[-1] + tile < W:
        xs.append(W - tile)

    crops, coords = [], []
    for y in ys:
        for x in xs:
            crops.append(img_u8[y:y + tile, x:x + tile])
            coords.append((y, x))

    crops_t = torch.from_numpy(np.stack(crops))
    preds = []
    for i in range(0, len(crops_t), bs):
        xb = crops_t[i:i + bs].to(dev).permute(0, 3, 1, 2).float() / 255.0
        with torch.autocast(device_type=dev.type, dtype=dt, enabled=(dev.type == "cuda")):
            preds.append(torch.sigmoid(net((xb - mean_d) / std_d).float())[:, 0].cpu().numpy())
    preds = np.concatenate(preds, axis=0)

    acc = np.zeros((H, W), dtype=np.float32)
    cnt = np.zeros((H, W), dtype=np.float32)
    for (y, x), pr in zip(coords, preds):
        acc[y:y + tile, x:x + tile] += pr
        cnt[y:y + tile, x:x + tile] += 1.0
    return (acc / np.maximum(cnt, 1.0)).astype(np.float16)


def load_native_test_set(cfg: dict, target: str) -> tuple[list[np.ndarray], torch.Tensor, torch.Tensor]:
    """Load full-resolution native test images, native binary GT masks, and native ROI masks for `target`."""
    rows, _, test_idx = sealed_halves(cfg, target)
    imgs, masks, rois = [], [], []
    for i in test_idx:
        r = rows[i]
        im_pil = Image.open(r["img"]).convert("RGB")
        im = np.asarray(im_pil, dtype=np.uint8)
        H, W = im.shape[:2]
        gt = heldout._bin(Path(r["gt"])).astype(np.uint8)
        if gt.shape != (H, W):
            gt = (np.asarray(Image.fromarray(gt * 255).resize((W, H), Image.NEAREST)) > 127).astype(np.uint8)
        if r.get("roi"):
            roi_pil = Image.open(r["roi"]).convert("L")
            if roi_pil.size != (W, H):
                roi_pil = roi_pil.resize((W, H), Image.NEAREST)
            roi = (np.asarray(roi_pil) > 127).astype(np.uint8)
        else:
            roi = np.ones((H, W), dtype=np.uint8)
        imgs.append(im)
        masks.append(gt)
        rois.append(roi)
    return imgs, torch.from_numpy(np.stack(masks)), torch.from_numpy(np.stack(rois))


def _thin_cropped(mask_bin: np.ndarray) -> np.ndarray:
    """Bit-for-bit identical skimage.morphology.thin on the active foreground bounding box (5-15x faster on sparse 1024^2)."""
    from skimage.morphology import thin
    ys, xs = np.nonzero(mask_bin)
    if len(ys) == 0:
        return mask_bin
    H, W = mask_bin.shape
    y0, y1 = max(0, int(ys.min()) - 1), min(H, int(ys.max()) + 2)
    x0, x1 = max(0, int(xs.min()) - 1), min(W, int(xs.max()) + 2)
    out = np.zeros_like(mask_bin, dtype=bool)
    out[y0:y1, x0:x1] = thin(mask_bin[y0:y1, x0:x1])
    return out


def bipartite_boundary_counts(pred_bin: np.ndarray, gt_bin: np.ndarray, tol: int = 2,
                              thin_pred: bool = True, thin_gt: bool = True) -> tuple[int, int, int]:
    """Exact 1-to-1 maximum-cardinality bipartite boundary matching (Hopcroft-Karp) within Chebyshev radius `tol`.

    Matches standard BSDS500 / DeepCrack `correspondPixels` 1-to-1 matching after 1-px thinning so wide ribbons
    or sparse dotted lines cannot inflate precision/recall. Returns (tp_matched, n_pred_thin, n_gt_thin).
    """
    p = _thin_cropped(pred_bin) if (thin_pred and pred_bin.any()) else pred_bin
    g = _thin_cropped(gt_bin) if (thin_gt and gt_bin.any()) else gt_bin
    py, px = np.nonzero(p)
    gy, gx = np.nonzero(g)
    np_cnt, ng_cnt = int(len(py)), int(len(gy))
    if np_cnt == 0 or ng_cnt == 0:
        return 0, np_cnt, ng_cnt
    H, W = g.shape
    gt_id = np.full((H, W), -1, dtype=np.int32)
    gt_id[gy, gx] = np.arange(ng_cnt, dtype=np.int32)
    rows_l, cols_l = [], []
    for dy in range(-tol, tol + 1):
        ny = py + dy
        valid_y = (ny >= 0) & (ny < H)
        for dx in range(-tol, tol + 1):
            nx = px + dx
            ok = valid_y & (nx >= 0) & (nx < W)
            if not ok.any():
                continue
            idx_p = np.nonzero(ok)[0]
            gid = gt_id[ny[idx_p], nx[idx_p]]
            hit = gid >= 0
            if hit.any():
                rows_l.append(idx_p[hit])
                cols_l.append(gid[hit])
    if not rows_l:
        return 0, np_cnt, ng_cnt
    rr = np.concatenate(rows_l)
    cc = np.concatenate(cols_l)
    adj = csr_matrix((np.ones(len(rr), dtype=np.int8), (rr, cc)), shape=(np_cnt, ng_cnt))
    match = maximum_bipartite_matching(adj, perm_type="column")
    return int((match >= 0).sum()), np_cnt, ng_cnt


def _find_deepcrack_split(cfg: dict) -> tuple[list[tuple[Path, Path]], list[tuple[Path, Path]]]:
    """Locate official DeepCrack 300-train / 237-test split, checking dev cache before downloading."""
    for base in (work_dir(cfg) / "cache" / "raw_ext" / "deepcrack",
                 ROOT / "experiments" / "paper" / "cache" / "raw_ext" / "deepcrack"):
        if base.exists():
            tr_img = [p for p in base.rglob("train_img") if p.is_dir()]
            tr_lab = [p for p in base.rglob("train_lab") if p.is_dir()]
            te_img = [p for p in base.rglob("test_img") if p.is_dir()]
            te_lab = [p for p in base.rglob("test_lab") if p.is_dir()]
            if tr_img and tr_lab and te_img and te_lab:
                return evalsets.pair_dirs(tr_img[0], tr_lab[0]), evalsets.pair_dirs(te_img[0], te_lab[0])
    return get_target_split(cfg, "deepcrack")


def load_native_deepcrack_test(cfg: dict) -> tuple[list[np.ndarray], torch.Tensor, torch.Tensor]:
    """Load official DeepCrack held-out test images (237 images, native 384x544) for native-scale tiled eval."""
    _, test_pairs = _find_deepcrack_split(cfg)
    imgs, masks, rois = [], [], []
    ref_hw = None
    for ip, mp in test_pairs:
        im = np.asarray(Image.open(ip).convert("RGB"), dtype=np.uint8)
        gt = (np.asarray(Image.open(mp).convert("L")) > 127).astype(np.uint8)
        if ref_hw is None:
            ref_hw = im.shape[:2]
        elif im.shape[:2] != ref_hw:
            im = np.asarray(Image.fromarray(im).resize((ref_hw[1], ref_hw[0]), Image.BILINEAR), dtype=np.uint8)
            gt = (np.asarray(Image.fromarray(gt * 255).resize((ref_hw[1], ref_hw[0]), Image.NEAREST)) > 127).astype(np.uint8)
        if gt.shape != im.shape[:2]:
            gt = (np.asarray(Image.fromarray(gt * 255).resize((im.shape[1], im.shape[0]), Image.NEAREST)) > 127).astype(np.uint8)
        imgs.append(im)
        masks.append(gt)
        rois.append(np.ones(im.shape[:2], dtype=np.uint8))
    return imgs, torch.from_numpy(np.stack(masks)), torch.from_numpy(np.stack(rois))


@torch.no_grad()
def scores_native_tiled(P: torch.Tensor, Y: torch.Tensor, thr: float, roi: torch.Tensor, tol: int = 2,
                        compute_bipartite: bool = True) -> dict:
    """Memory-safe, fast native-resolution scorer (tolerance F1/AP, exact FP16 AP_full, and 1-to-1 bipartite F1).

    Chunks GPU ops at batch=8 (uses <128 MB VRAM even at 1024x1024) and uses 81 logit-spaced thresholds
    on 1024x1024 (241 on <=512x512) plus O(N) exact FP16 histogram AP_full and Hopcroft-Karp 1-to-1 bipartite F1.
    """
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    N, H, W = P.shape
    chunk = 8 if H >= 1024 else 16
    k = 2 * tol + 1
    th = (SWEEP_THRESHOLDS[::3] if H >= 1024 else SWEEP_THRESHOLDS).to(dev)

    inter_s, pred_s, gt_s, union_s, roi_s = 0.0, 0.0, 0.0, 0.0, 0.0
    tp_p_thr, hit_thr = 0.0, 0.0
    bip_tp, bip_p, bip_g = 0, 0, 0
    tp_p = torch.zeros(len(th), dtype=torch.float64, device=dev)
    n_p = torch.zeros_like(tp_p)
    hit = torch.zeros_like(tp_p)

    # Exact FP16 AP accumulators inside ROI
    max_code = int(np.float16(1.0).view(np.uint16)) + 1
    cnt_all = np.zeros(max_code, dtype=np.int64)
    cnt_pos = np.zeros(max_code, dtype=np.int64)

    for s in range(0, N, chunk):
        p_cpu = P[s:s + chunk]
        y_cpu = Y[s:s + chunk]
        r_cpu = roi[s:s + chunk]

        # Exact FP16 histogram accumulation on CPU (zero huge copies!)
        m_np = (r_cpu.numpy() > 0).ravel()
        if m_np.any():
            p_m = np.clip(np.asarray(p_cpu.numpy().ravel()[m_np], dtype=np.float16),
                          np.float16(0.0), np.float16(1.0)) + np.float16(0.0)
            y_m = (y_cpu.numpy().ravel()[m_np] > 0).astype(np.uint8)
            codes = p_m.view(np.uint16).astype(np.int32)
            cnt_all += np.bincount(codes, minlength=max_code)
            cnt_pos += np.bincount(codes, weights=y_m, minlength=max_code).astype(np.int64)

        if compute_bipartite:
            p_arr = p_cpu.numpy()
            y_arr = y_cpu.numpy() > 0
            r_arr = r_cpu.numpy() > 0
            for j in range(len(p_arr)):
                rj = r_arr[j]
                tp_j, np_j, ng_j = bipartite_boundary_counts((p_arr[j] >= thr) & rj, y_arr[j] & rj, tol=tol)
                bip_tp += tp_j
                bip_p += np_j
                bip_g += ng_j

        p = p_cpu.float().to(dev)
        y = (y_cpu > 0).float().to(dev)
        r = (r_cpu > 0).float().to(dev)
        y = y * r
        roi_s += float(r.sum())
        gt_s += float(y.sum())

        near_gt = F.max_pool2d(y[:, None], k, 1, tol)[:, 0]
        pred = (p >= thr).float() * r
        inter_s += float((pred * y).sum())
        pred_s += float(pred.sum())
        union_s += float(((pred + y) > 0).float().sum())
        tp_p_thr += float((pred * near_gt).sum())
        hit_thr += float((y * F.max_pool2d(pred[:, None], k, 1, tol)[:, 0]).sum())

        # Exact O(1) max_pool2d sweep for all thresholds (max_pool2d((p>=t)*r) == (max_pool2d(p*r)>=t) for t>0)
        p_dil = F.max_pool2d((p * r)[:, None], k, 1, tol)[:, 0]
        r_m = r > 0.5
        n_p += _hist_ge_thresholds(p[r_m], th)
        tp_p += _hist_ge_thresholds(p[r_m & (near_gt > 0.5)], th)
        hit += _hist_ge_thresholds(p_dil[y > 0.5], th)

    prec_thr = tp_p_thr / max(pred_s, 1.0)
    rec_thr = hit_thr / max(gt_s, 1.0)
    pr_arr = torch.where(n_p > 0, tp_p / n_p.clamp_min(1.0), torch.ones_like(n_p)).cpu().numpy()
    rc_arr = (hit / max(gt_s, 1.0)).cpu().numpy()

    total_pos = int(cnt_pos.sum())
    ap_full = None
    if total_pos > 0:
        nz = cnt_all > 0
        ca = cnt_all[nz][::-1].astype(np.float64)
        cp = cnt_pos[nz][::-1].astype(np.float64)
        tp_c = np.cumsum(cp)
        ap_full = float(np.sum((tp_c / total_pos - np.r_[0.0, (tp_c / total_pos)[:-1]]) * (tp_c / np.cumsum(ca))))

    bip_out = {}
    if compute_bipartite:
        bp = float(bip_tp) / max(float(bip_p), 1.0)
        br = float(bip_tp) / max(float(bip_g), 1.0)
        bip_out = {
            f"bipartite_p_tol{tol}": bp,
            f"bipartite_r_tol{tol}": br,
            f"bipartite_f1_tol{tol}": float(2.0 * bp * br / max(bp + br, 1e-9)),
            "pred_gt_area_ratio": float(pred_s / max(gt_s, 1.0)),
        }

    return dict(
        dice=float(2.0 * inter_s / max(pred_s + gt_s, 1.0)),
        iou=float(inter_s / max(union_s, 1.0)),
        thr=float(thr),
        roi_frac=float(roi_s / max(N * H * W, 1)),
        **{
            f"f1_tol{tol}": float(2.0 * prec_thr * rec_thr / max(prec_thr + rec_thr, 1e-9)),
            f"ap_tol{tol}": ap_from_sweep(pr_arr, rc_arr),
            f"ods_f1_tol{tol}": float(np.max(2.0 * pr_arr * rc_arr / np.maximum(pr_arr + rc_arr, 1e-9))),
        },
        **bip_out,
        ap_full=ap_full,
        native_res=f"{H}x{W}",
    )


@torch.no_grad()
def _predict_256(net: torch.nn.Module, X_u8: torch.Tensor, bs: int = 64) -> torch.Tensor:
    """Device-aware batched 256x256 inference (matches seg.predict on CUDA and works on CPU for tests)."""
    net.eval()
    dev = next(net.parameters()).device
    mean_d, std_d = MEAN.to(dev), STD.to(dev)
    dt = amp_dtype()
    probs = []
    for i in range(0, len(X_u8), bs):
        xb = X_u8[i:i + bs].to(dev).permute(0, 3, 1, 2).float() / 255.0
        with torch.autocast(device_type=dev.type, dtype=dt, enabled=(dev.type == "cuda")):
            probs.append(torch.sigmoid(net((xb - mean_d) / std_d).float()).half().cpu())
    return torch.cat(probs)[:, 0]


@torch.no_grad()
def eval_native_tiled(net: torch.nn.Module, native_imgs: list[np.ndarray], native_y: torch.Tensor,
                      native_roi: torch.Tensor, thr: float, tol: int = 2,
                      bs: int = 64, compute_bipartite: bool = True) -> dict:
    """Evaluate `net` via batched native-scale 256x256 tiling (64 tiles/forward) at full native resolution."""
    net.eval()
    dev = next(net.parameters()).device
    mean_d, std_d = MEAN.to(dev), STD.to(dev)
    dt = amp_dtype()
    tile = 256
    N = len(native_imgs)
    H, W = native_imgs[0].shape[:2]
    if H <= tile and W <= tile:
        probs = np.stack([predict_tiled_one(net, im, tile=tile, stride=tile) for im in native_imgs])
        return scores_native_tiled(torch.from_numpy(probs), native_y, thr, native_roi, tol=tol,
                                   compute_bipartite=compute_bipartite)

    ys = list(range(0, max(1, H - tile + 1), tile))
    xs = list(range(0, max(1, W - tile + 1), tile))
    if ys[-1] + tile < H:
        ys.append(H - tile)
    if xs[-1] + tile < W:
        xs.append(W - tile)
    coords = [(y, x) for y in ys for x in xs]
    n_tiles = len(coords)

    # Batch tiles across images to saturate GPU without excessive RAM
    probs_out = np.empty((N, H, W), dtype=np.float16)
    img_chunk = max(1, bs // max(n_tiles, 1))
    if img_chunk * n_tiles < bs:
        img_chunk = max(1, (bs + n_tiles - 1) // n_tiles)
    for s in range(0, N, img_chunk):
        sub_imgs = native_imgs[s:s + img_chunk]
        crops = [im[y:y + tile, x:x + tile] for im in sub_imgs for (y, x) in coords]
        crops_t = torch.from_numpy(np.stack(crops))
        preds_l = []
        for i in range(0, len(crops_t), bs):
            xb = crops_t[i:i + bs].to(dev).permute(0, 3, 1, 2).float() / 255.0
            with torch.autocast(device_type=dev.type, dtype=dt, enabled=(dev.type == "cuda")):
                preds_l.append(torch.sigmoid(net((xb - mean_d) / std_d).float())[:, 0].cpu().numpy())
        preds = np.concatenate(preds_l, axis=0)
        for k_im in range(len(sub_imgs)):
            acc = np.zeros((H, W), dtype=np.float32)
            cnt = np.zeros((H, W), dtype=np.float32)
            base = k_im * n_tiles
            for j_t, (y, x) in enumerate(coords):
                acc[y:y + tile, x:x + tile] += preds[base + j_t]
                cnt[y:y + tile, x:x + tile] += 1.0
            probs_out[s + k_im] = (acc / np.maximum(cnt, 1.0)).astype(np.float16)
    return scores_native_tiled(torch.from_numpy(probs_out), native_y, thr, native_roi, tol=tol,
                               compute_bipartite=compute_bipartite)


# ===================================================================== 7. Unified Trainer
def train_and_eval_v2(
    cfg: dict,
    out_json: Path,
    rx: torch.Tensor,
    ry: torch.Tensor,
    vx: torch.Tensor,
    vy: torch.Tensor,
    eval_256: dict,
    native_evals: dict,
    model: str,
    encoder: str,
    seed: int,
    kind: str,
    src_pool=None,
    tgt_pool=None,
    tgt_raw=None,
    rx_roi: torch.Tensor | None = None,
    val_roi: torch.Tensor | None = None,
    epochs: int = 25,
    spe: int = 200,
    pi_p: float = 0.015,
    meta: dict | None = None,
) -> dict:
    """Unified trainer for all explore_v2 arms; evaluates BOTH 256px AND native-scale tiled test sets."""
    if out_json.exists():
        return read_json(out_json)
    m28 = load_script("28_seg_shootout.py", "s28_seg_v2")
    set_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = build_net(model, encoder, cfg).to(dev)
    teacher = copy.deepcopy(net).eval() if kind in ("dacs_ce", "dacs_ce_wide", "fmu", "fmu_srcpool") else None
    if teacher is not None:
        for p in teacher.parameters():
            p.requires_grad_(False)

    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    mean_d, std_d = MEAN.to(dev), STD.to(dev)
    dt = amp_dtype()
    scaler = make_grad_scaler(dt)
    eval_every = 5 if epochs >= 40 else max(1, epochs // 5)
    best_vd, best_thr, best_st, it = -1.0, 0.5, None, 0
    extra_log: dict = {}
    q_log = []
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        net.train()
        for _ in range(0, spe, 16):
            b = 16
            if kind == "oracle_conv":
                ri = torch.randint(0, len(rx), (b,))
                xb = rx[ri].float().to(dev).permute(0, 3, 1, 2) / 255.0
                yb = ry[ri].float().to(dev)[:, None].clamp(0, 1)
                wb = rx_roi[ri].float().to(dev)[:, None].clamp(0, 1) if rx_roi is not None else torch.ones_like(yb)
                xb, yw = m28.augment_batch(xb, torch.cat([yb, wb], 1), strong=True)
                with torch.autocast(device_type=dev, dtype=dt, enabled=(dev == "cuda")):
                    lg = net((xb - mean_d) / std_d).float()
                loss = masked_bce_dice_loss(lg, yw[:, 0:1].clamp(0, 1), yw[:, 1:2].clamp(0, 1))

            elif kind == "source_only":
                sx, sy, sscale = src_pool
                n_s = b // 2
                ri = torch.randint(0, len(rx), (b - n_s,))
                si = torch.randint(0, len(sx), (n_s,))
                xb = torch.cat([rx[ri].float(), sx[si].float()]).to(dev).permute(0, 3, 1, 2) / 255.0
                yb = torch.cat([ry[ri].float(), sy[si].float() / sscale]).to(dev)[:, None].clamp(0, 1)
                xb, yb = m28.augment_batch(xb, yb, strong=True)
                with torch.autocast(device_type=dev, dtype=dt, enabled=(dev == "cuda")):
                    lg = net((xb - mean_d) / std_d).float()
                loss = masked_bce_dice_loss(lg, yb.clamp(0, 1), torch.ones_like(yb))

            elif kind == "vm_pool":
                sx, sy, sscale = src_pool
                tx, ty, tw = tgt_pool
                nr, ns, nt = 8, 4, 4
                ri = torch.randint(0, len(rx), (nr,))
                si = torch.randint(0, len(sx), (ns,))
                ti = torch.randint(0, len(tx), (nt,))
                xb = torch.cat([rx[ri].float(), sx[si].float(), tx[ti].float()]).to(dev).permute(0, 3, 1, 2) / 255.0
                yb = torch.cat([ry[ri].float(), sy[si].float() / sscale, ty[ti].float() / 255.0]).to(dev)[:, None].clamp(0, 1)
                wb = torch.cat([torch.ones(nr + ns, tw.shape[1], tw.shape[2]), tw[ti].float() / 255.0]).to(dev)[:, None].clamp(0, 1)
                xb, yw = m28.augment_batch(xb, torch.cat([yb, wb], 1), strong=True)
                with torch.autocast(device_type=dev, dtype=dt, enabled=(dev == "cuda")):
                    lg = net((xb - mean_d) / std_d).float()
                loss = masked_bce_dice_loss(lg, yw[:, 0:1].clamp(0, 1), yw[:, 1:2].clamp(0, 1))

            elif kind in ("nnpu", "nnpu_exact"):
                sx, sy, sscale = src_pool
                tx, ty, troi = tgt_pool
                nr, ns, nt = 8, 4, 4
                ri = torch.randint(0, len(rx), (nr,))
                si = torch.randint(0, len(sx), (ns,))
                ti = torch.randint(0, len(tx), (nt,))
                xs = torch.cat([rx[ri].float(), sx[si].float()]).to(dev).permute(0, 3, 1, 2) / 255.0
                ys = torch.cat([ry[ri].float(), sy[si].float() / sscale]).to(dev)[:, None].clamp(0, 1)
                xt = tx[ti].float().to(dev).permute(0, 3, 1, 2) / 255.0
                yt = (ty[ti].float() / 255.0).to(dev)[:, None].clamp(0, 1)
                rt = (troi[ti].float() / 255.0).to(dev)[:, None].clamp(0, 1)
                xs, ys = m28.augment_batch(xs, ys, strong=True)
                xt, yr = m28.augment_batch(xt, torch.cat([yt, rt], 1), strong=True)
                with torch.autocast(device_type=dev, dtype=dt, enabled=(dev == "cuda")):
                    lg_s = net((xs - mean_d) / std_d).float()
                    lg_t = net((xt - mean_d) / std_d).float()
                loss_s = masked_bce_dice_loss(lg_s, ys.clamp(0, 1), torch.ones_like(ys))
                loss_t = pixelwise_nnpu_loss(
                    lg_t, yr[:, 0:1].clamp(0, 1), yr[:, 1:2].clamp(0, 1),
                    pi_p=pi_p, exact_prior_weight=(kind == "nnpu_exact"),
                )
                loss = loss_s + 0.5 * loss_t

            elif kind in ("dacs_ce", "dacs_ce_wide"):
                sx, sy, sscale = src_pool
                tgt_x, tgt_roi = tgt_raw
                n_syn = int(round(b / 3.0))
                ri = torch.randint(0, len(rx), (b - n_syn,))
                si = torch.randint(0, len(sx), (n_syn,))
                xs = torch.cat([rx[ri].float(), sx[si].float()]).to(dev).permute(0, 3, 1, 2) / 255.0
                ys = torch.cat([ry[ri].float(), sy[si].float() / sscale]).to(dev)[:, None].clamp(0, 1)
                ti = torch.randint(0, len(tgt_x), (b,))
                xt = tgt_x[ti].float().to(dev).permute(0, 3, 1, 2) / 255.0
                rt = tgt_roi[ti].float().to(dev)[:, None]
                with torch.no_grad(), torch.autocast(device_type=dev, dtype=dt, enabled=(dev == "cuda")):
                    pt = torch.sigmoid(teacher((xt - mean_d) / std_d).float())
                yt_hat = (pt >= 0.5).float() * rt
                q = confidence_weight(pt, rt, tau=0.968)
                q_log.append(float(q.mean()))
                xm, ym, wm = dacs_mix(xs, ys, xt, yt_hat, rt, q, classmix_mask(ys, "fg"))
                xs_a, ys_a = m28.augment_batch(xs, ys, strong=True)
                xm_a, yw = m28.augment_batch(xm, torch.cat([ym, wm], 1), strong=True)
                with torch.autocast(device_type=dev, dtype=dt, enabled=(dev == "cuda")):
                    lg = net((torch.cat([xs_a, xm_a]) - mean_d) / std_d).float()
                loss_s = F.binary_cross_entropy_with_logits(lg[:b], ys_a.clamp(0, 1))
                loss_m = (F.binary_cross_entropy_with_logits(
                    lg[b:], yw[:, 0:1].clamp(0, 1), reduction="none"
                ) * yw[:, 1:2].clamp(0, 1)).mean()
                loss = loss_s + loss_m

            elif kind in ("fmu", "fmu_srcpool"):
                tgt_x, tgt_roi = tgt_raw
                if kind == "fmu_srcpool":
                    sx, sy, sscale = src_pool
                    n_syn = int(round(b / 3.0))
                    ri = torch.randint(0, len(rx), (b - n_syn,))
                    si = torch.randint(0, len(sx), (n_syn,))
                    xs = torch.cat([rx[ri].float(), sx[si].float()]).to(dev).permute(0, 3, 1, 2) / 255.0
                    ys = torch.cat([ry[ri].float(), sy[si].float() / sscale]).to(dev)[:, None].clamp(0, 1)
                else:
                    ri = torch.randint(0, len(rx), (b,))
                    xs = rx[ri].float().to(dev).permute(0, 3, 1, 2) / 255.0
                    ys = ry[ri].float().to(dev)[:, None].clamp(0, 1)
                ti = torch.randint(0, len(tgt_x), (b,))
                xt = tgt_x[ti].float().to(dev).permute(0, 3, 1, 2) / 255.0
                rt = tgt_roi[ti].float().to(dev)[:, None]
                xs_fda = fda_amplitude_blend(xs[:b // 2], xt[:b // 2], beta=0.05)
                xs_mix = torch.cat([xs_fda, xs[b // 2:]], dim=0)
                with torch.no_grad(), torch.autocast(device_type=dev, dtype=dt, enabled=(dev == "cuda")):
                    pt = torch.sigmoid(teacher((xt - mean_d) / std_d).float())
                ent = -(pt.clamp(1e-5, 1 - 1e-5) * torch.log(pt.clamp(1e-5, 1 - 1e-5))
                        + (1 - pt).clamp(1e-5, 1 - 1e-5) * torch.log((1 - pt).clamp(1e-5, 1 - 1e-5))) / np.log(2.0)
                w_unc = (ent < 0.45).float() * rt
                yt_hat = (pt >= 0.5).float() * rt
                xs_a, ys_a = m28.augment_batch(xs_mix, ys, strong=True)
                xt_a, yw = m28.augment_batch(xt, torch.cat([yt_hat, w_unc], 1), strong=True)
                with torch.autocast(device_type=dev, dtype=dt, enabled=(dev == "cuda")):
                    lg = net((torch.cat([xs_a, xt_a]) - mean_d) / std_d).float()
                loss_s = masked_bce_dice_loss(lg[:b], ys_a.clamp(0, 1), torch.ones_like(ys_a))
                loss_t = masked_bce_dice_loss(lg[b:], yw[:, 0:1].clamp(0, 1), yw[:, 1:2].clamp(0, 1))
                loss = loss_s + 0.5 * loss_t
            else:
                raise ValueError(f"Unknown kind: {kind}")

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            if teacher is not None:
                ema_update(teacher, net, it, alpha=EMA_ALPHA)
            it += 1
        sched.step()
        if ep % eval_every == 0 or ep == epochs:
            P = _predict_256(net, vx)
            if val_roi is not None:
                Pm = P * (val_roi > 0).half()
                Ym = vy * (val_roi > 0).to(vy.dtype)
            else:
                Pm, Ym = P, vy
            thr = best_threshold_grid(Pm, Ym, WIDE_THR_GRID) if kind == "dacs_ce_wide" else best_threshold(Pm, Ym)
            vd = scores(Pm, Ym, thr, ap=False, tol=0)["dice"]
            if vd > best_vd:
                best_vd, best_thr = vd, thr
                best_st = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_st)
    if q_log:
        k5 = max(1, len(q_log) // 5)
        extra_log["dacs_ce_q"] = dict(
            tau=0.968, mean_q=float(np.mean(q_log)),
            q_early=float(np.mean(q_log[:k5])), q_late=float(np.mean(q_log[-k5:])),
        )
    res = dict(
        meta=meta or {}, val_dice=best_vd, thr=best_thr, seconds=round(time.perf_counter() - t0, 1),
        extra=extra_log, test={}, test_tiled={},
    )
    for name, ev in eval_256.items():
        res["test"][name] = score_eval(_predict_256(net, ev[0]), ev, best_thr)
    for tname, (n_imgs, n_y, n_roi) in native_evals.items():
        res["test_tiled"][tname] = eval_native_tiled(net, n_imgs, n_y, n_roi, best_thr, tol=2)
    write_json(out_json, res)
    del net, teacher, best_st
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


# ===================================================================== 8. Prepare, Run, Report
def stage_prepare(cfg: dict, reps: list[int], n: int, targets: list[str], arms: list[str], workers: int = 6):
    """Build deterministic post-freeze source & target pools in parallel across CPU cores."""
    root, vroot = explore2_root(cfg), vm_root(cfg)
    pdir = root / "pools"
    pdir.mkdir(parents=True, exist_ok=True)
    need_proc = any(a in arms for a in ("explore_proc_dark", "explore_proc_dark_unvetoed", "dc_proc_dark", "bip_proc_dark"))
    need_proc_thick = "explore_proc_dark_thick" in arms
    need_proc_ms = any(a in arms for a in ("explore_proc_dark_multiscale", "dc_proc_dark_multiscale"))
    need_pois = any(a in arms for a in ("explore_poisson_cutpaste", "bip_poisson_cutpaste"))
    need_cal = "explore_core_calibrated" in arms
    need_dc = any(a in DEEPCRACK_ARMS for a in arms)
    if not (need_proc or need_proc_thick or need_proc_ms or need_pois or need_cal or need_dc):
        return

    dc_adapt_pairs = None
    if need_dc:
        dc_adapt_pairs, dc_test_pairs = _find_deepcrack_split(cfg)
        dc_ev_fp = root / "deepcrack" / "deepcrack_test_256.npz"
        if not dc_ev_fp.exists():
            dc_ev_fp.parent.mkdir(parents=True, exist_ok=True)
            tx = np.stack([read_rgb_256(a) for a, _ in dc_test_pairs])
            ty = np.stack([evalsets.read_gt_256(b) for _, b in dc_test_pairs])
            save_npz_atomic(dc_ev_fp, imgs=tx, masks=ty, roi=np.ones_like(ty, dtype=np.uint8))

    proc_tasks, pois_tasks = [], []
    for rep in reps:
        gdir = gen_dir(cfg, "ours", rep, n)
        rdir = pdir / f"rep{rep}_N{n}"
        rdir.mkdir(parents=True, exist_ok=True)

        # Pure non-neural source pools (0 B neural synthesis anywhere for proc_dark & poisson_cutpaste!)
        bg_groups = None
        if need_proc or need_proc_thick or need_proc_ms or need_pois:
            bg_df = read_manifest_csv(gdir / "bg.csv")
            src_bgs = np.stack([read_square_256(p) for p in bg_df["filepath"]])
            if "domain" in bg_df.columns:
                bg_groups = (bg_df["domain"].astype(str).str.lower() == "ccic").to_numpy().astype(np.int32)
            else:
                bg_groups = bg_df["filepath"].astype(str).str.lower().str.contains("ccic").to_numpy().astype(np.int32)
        if need_proc and not (rdir / "source_proc_dark.npz").exists():
            proc_tasks.append((
                str(gdir / "masks.npy"), src_bgs, None, str(rdir / "source_proc_dark.npz"),
                500, 7050 + 100 * rep + n, 0.24, 4, 4.0,
            ))
        if need_proc_thick and not (rdir / "source_proc_dark_thick.npz").exists():
            proc_tasks.append((
                str(gdir / "masks.npy"), src_bgs, None, str(rdir / "source_proc_dark_thick.npz"),
                500, 7350 + 100 * rep + n, 0.24, 4, 4.0, (2.0, 5.5), bg_groups,
            ))
        if need_proc_ms and not (rdir / "source_proc_dark_multiscale.npz").exists():
            proc_tasks.append((
                str(gdir / "masks.npy"), src_bgs, None, str(rdir / "source_proc_dark_multiscale.npz"),
                500, 7550 + 100 * rep + n, 0.24, 4, 4.0, (0.75, 5.5), bg_groups, True,
            ))
        rx_np = ry_np = None
        if need_pois:
            tr_df = read_manifest_csv(manifests_dir(cfg) / f"rep{rep}" / f"train_N{n}.csv")
            rx_np = np.stack([read_rgb_256(p) for p in tr_df["filepath"]])
            ry_np = np.stack([read_mask_256(p) for p in tr_df["mask_filepath"]])
            if not (rdir / "source_poisson.npz").exists():
                pois_tasks.append((
                    rx_np, ry_np, src_bgs, None, str(rdir / "source_poisson.npz"),
                    500, 7150 + 100 * rep + n, 0.24, 4,
                ))

        for tgt in targets:
            zb = np.load(vroot / "veto_bgs" / f"rep{rep}" / f"veto_v2_bgs_{tgt}.npz")
            vmeta = read_json(vroot / "veto_bgs" / f"rep{rep}" / f"veto_v2_bgs_{tgt}.json")
            bgs, psrc = zb["imgs"], zb["p_src"].astype(np.float32)
            tv, dp = float(vmeta["tau_veto"]), int(vmeta["dilate_px"])
            if need_proc and not (rdir / f"{tgt}_proc_dark.npz").exists():
                proc_tasks.append((
                    str(gdir / "masks.npy"), bgs, psrc, str(rdir / f"{tgt}_proc_dark.npz"),
                    500, 7100 + 100 * rep + n, tv, dp, 4.0,
                ))
            if need_proc_thick and not (rdir / f"{tgt}_proc_dark_thick.npz").exists():
                proc_tasks.append((
                    str(gdir / "masks.npy"), bgs, psrc, str(rdir / f"{tgt}_proc_dark_thick.npz"),
                    500, 7400 + 100 * rep + n, tv, dp, 4.0, (2.0, 5.5), None,
                ))
            if need_proc_ms and not (rdir / f"{tgt}_proc_dark_multiscale.npz").exists():
                proc_tasks.append((
                    str(gdir / "masks.npy"), bgs, psrc, str(rdir / f"{tgt}_proc_dark_multiscale.npz"),
                    500, 7600 + 100 * rep + n, tv, dp, 4.0, (0.75, 5.5), None, True,
                ))
            if need_pois and not (rdir / f"{tgt}_poisson_cutpaste.npz").exists():
                pois_tasks.append((
                    rx_np, ry_np, bgs, psrc, str(rdir / f"{tgt}_poisson_cutpaste.npz"),
                    500, 7200 + 100 * rep + n, tv, dp,
                ))
            if need_cal:
                src_fp = vroot / "pools" / f"rep{rep}_N{n}" / f"{tgt}_vm_core_edge.npz"
                build_core_calibrated_pool(src_fp, rdir / f"{tgt}_core_calibrated.npz")

        if need_dc and dc_adapt_pairs is not None:
            scorer_ck = vroot / "scorers" / f"source_core_edge_ccicenc__rep{rep}__N{n}__resnet18_unet__s0.pt"
            if not scorer_ck.exists():
                tr_df = read_manifest_csv(manifests_dir(cfg) / f"rep{rep}" / f"train_N{n}.csv")
                rx_dc = torch.from_numpy(np.stack([read_rgb_256(p) for p in tr_df["filepath"]]))
                ry_dc = torch.from_numpy(np.stack([read_mask_256(p) for p in tr_df["mask_filepath"]]))
                vx_dc, vy_dc = evalsets.load(cfg, f"val_rep{rep}")
                sx_dc, sy_dc, sc_dc = load_pool(grid.pool_spec_path(cfg, "core_edge", rep, n))
                scorer_ck = ensure_source_scorer(
                    cfg, vroot, rep, n, rx_dc, ry_dc, torch.from_numpy(vx_dc), torch.from_numpy(vy_dc),
                    (torch.from_numpy(sx_dc), torch.from_numpy(sy_dc), sc_dc),
                )
            dc_bgs, dc_psrc, dc_vmeta = harvest_veto_target_patches(
                cfg, scorer_ck, "deepcrack", dc_adapt_pairs, root / "deepcrack" / "veto_bgs" / f"rep{rep}"
            )
            tv_dc, dp_dc, tp_dc = float(dc_vmeta["tau_veto"]), int(dc_vmeta["dilate_px"]), float(dc_vmeta["tau_pos"])
            if "dc_vm_core" in arms and not (rdir / "deepcrack_vm_core_edge.npz").exists():
                build_vm_target_pool(
                    gdir, dc_bgs, dc_psrc, rdir / "deepcrack_vm_core_edge.npz", 500,
                    seed=7700 + 100 * rep + n, generator_kind="core_edge", sigma_d=4.0,
                    tau_veto=tv_dc, dilate_px=dp_dc, tau_pos=tp_dc,
                )
            if "dc_proc_dark" in arms and not (rdir / "deepcrack_proc_dark.npz").exists():
                proc_tasks.append((
                    str(gdir / "masks.npy"), dc_bgs, dc_psrc, str(rdir / "deepcrack_proc_dark.npz"),
                    500, 7750 + 100 * rep + n, tv_dc, dp_dc, 4.0,
                ))
            if "dc_proc_dark_multiscale" in arms and not (rdir / "deepcrack_proc_dark_multiscale.npz").exists():
                proc_tasks.append((
                    str(gdir / "masks.npy"), dc_bgs, dc_psrc, str(rdir / "deepcrack_proc_dark_multiscale.npz"),
                    500, 7800 + 100 * rep + n, tv_dc, dp_dc, 4.0, (0.75, 5.5), None, True,
                ))

    if proc_tasks or pois_tasks:
        log(f"[explore_v2] preparing {len(proc_tasks)} procedural + {len(pois_tasks)} Poisson pools on {workers} CPUs...")
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=max(1, int(workers))) as ex:
            futs = [ex.submit(_build_proc_dark_pool_worker, a) for a in proc_tasks]
            futs += [ex.submit(_build_poisson_pool_worker, a) for a in pois_tasks]
            for fu in futs:
                fu.result()
        log(f"[explore_v2] prepared pools in {time.time() - t0:.1f}s")


def build_jobs(fz: dict, reps: list[int], seeds: list[int], oracle_seeds: list[int], arms: list[str], n: int) -> list[dict]:
    models = fz["grid"]["models"]
    targets = fz["targets"]
    jobs = []
    for arm in arms:
        if arm == "explore_oracle_conv":
            for tgt in targets:
                for model in models:
                    for seed in oracle_seeds:
                        jobs.append(dict(
                            arm=arm, kind="oracle_conv", rep=-1, n=0, model=model, seed=int(seed),
                            encoder="ccic", target=tgt, epochs=80,
                            name=f"oracle_conv_{model}_s{seed}_{tgt}",
                        ))
            continue
        if arm in ("tiled_source_core", "bip_source_core"):
            # Source-only is target-independent: train ONCE per (rep, model, seed) and evaluate all 3 targets!
            arm_seeds = seeds[:1] if arm in BIPARTITE_ARMS else seeds
            for rep in reps:
                for model in models:
                    for seed in arm_seeds:
                        jobs.append(dict(
                            arm=arm, kind="source_only", rep=int(rep), n=int(n), model=model, seed=int(seed),
                            encoder="ccic", target="all", targets=list(targets), src_pool="core_edge", epochs=25,
                            name=f"rep{rep}_N{n}_{model}_s{seed}",
                        ))
            continue
        if arm in DEEPCRACK_ARMS:
            for rep in reps:
                for model in models:
                    for seed in seeds:
                        if arm == "dc_source_core":
                            jobs.append(dict(
                                arm=arm, kind="source_only", rep=int(rep), n=int(n), model=model, seed=int(seed),
                                encoder="ccic", target="deepcrack", targets=["deepcrack"], src_pool="core_edge",
                                epochs=25, name=f"rep{rep}_N{n}_{model}_s{seed}_deepcrack",
                            ))
                        else:
                            sp_map = {
                                "dc_vm_core": "core_edge",
                                "dc_proc_dark": "proc_dark_src",
                                "dc_proc_dark_multiscale": "proc_dark_multiscale_src",
                            }
                            jobs.append(dict(
                                arm=arm, kind="vm_pool", rep=int(rep), n=int(n), model=model, seed=int(seed),
                                encoder="ccic", target="deepcrack", src_pool=sp_map[arm], epochs=25,
                                name=f"rep{rep}_N{n}_{model}_s{seed}_deepcrack",
                            ))
            continue
        arm_seeds = seeds[:1] if arm in BIPARTITE_ARMS else seeds
        for rep in reps:
            for model in models:
                for seed in arm_seeds:
                    for tgt in targets:
                        if arm in ("explore_proc_dark", "explore_proc_dark_unvetoed", "bip_proc_dark"):
                            k, sp = "vm_pool", "proc_dark_src"
                        elif arm == "explore_proc_dark_thick":
                            k, sp = "vm_pool", "proc_dark_thick_src"
                        elif arm == "explore_proc_dark_multiscale":
                            k, sp = "vm_pool", "proc_dark_multiscale_src"
                        elif arm in ("explore_poisson_cutpaste", "bip_poisson_cutpaste"):
                            k, sp = "vm_pool", "poisson_src"
                        elif arm == "explore_core_calibrated":
                            k, sp = "vm_pool", "core_edge"
                        elif arm == "explore_nnpu":
                            k, sp = "nnpu", "core_edge"
                        elif arm == "explore_nnpu_exact":
                            k, sp = "nnpu_exact", "core_edge"
                        elif arm == "explore_dacs_ce":
                            k, sp = "dacs_ce", "core_edge"
                        elif arm == "explore_dacs_ce_wide":
                            k, sp = "dacs_ce_wide", "core_edge"
                        elif arm == "explore_fmu":
                            k, sp = "fmu", None
                        elif arm == "explore_fmu_srcpool":
                            k, sp = "fmu_srcpool", "core_edge"
                        elif arm in ("tiled_vm_core", "bip_vm_core"):
                            k, sp = "vm_pool", "core_edge"
                        elif arm == "tiled_vm_iad":
                            k, sp = "vm_pool", "iad_cpl"
                        elif arm == "tiled_vm_cutpaste":
                            k, sp = "vm_pool", "core_edge"
                        else:
                            raise ValueError(f"Unknown arm: {arm}")
                        jobs.append(dict(
                            arm=arm, kind=k, rep=int(rep), n=int(n), model=model, seed=int(seed),
                            encoder="ccic", target=tgt, src_pool=sp, epochs=25,
                            name=f"rep{rep}_N{n}_{model}_s{seed}_{tgt}",
                        ))
    return jobs


def run_worker(cfg: dict, jobs_fp: Path, worker: int, n_workers: int):
    torch.set_num_threads(2)
    root, vroot = explore2_root(cfg), vm_root(cfg)
    jobs = [json.loads(l) for l in open(jobs_fp) if l.strip()]
    mine = [j for i, j in enumerate(jobs) if i % n_workers == worker]
    todo = [j for j in mine if not job_result_fp(root, j).exists()]
    log(f"[explore_v2-w{worker}/{n_workers}] {len(todo)} to run ({len(mine) - len(todo)} cached)")
    if not todo:
        return
    c5_x, c5_y = evalsets.load(cfg, "crack500_test")
    c5_eval = (torch.from_numpy(c5_x), torch.from_numpy(c5_y))
    cache: dict = {}

    def tgt_eval_256(t):
        if ("ev256", t) not in cache:
            if t == "deepcrack":
                z = np.load(root / "deepcrack" / "deepcrack_test_256.npz")
            else:
                z = np.load(vroot / "evalsets" / f"{t}_test.npz")
            cache[("ev256", t)] = (torch.from_numpy(z["imgs"]), torch.from_numpy(z["masks"]), torch.from_numpy(z["roi"]))
        return cache[("ev256", t)]

    def tgt_eval_native(t):
        if ("evnat", t) not in cache:
            if t == "deepcrack":
                cache[("evnat", t)] = load_native_deepcrack_test(cfg)
            else:
                cache[("evnat", t)] = load_native_test_set(cfg, t)
        return cache[("evnat", t)]

    def src_rep(rep, n, pool_name):
        key = ("src", rep, n, pool_name)
        if key not in cache:
            df = read_manifest_csv(manifests_dir(cfg) / f"rep{rep}" / f"train_N{n}.csv")
            vx, vy = evalsets.load(cfg, f"val_rep{rep}")
            rx = torch.from_numpy(np.stack([read_rgb_256(p) for p in df["filepath"]]))
            ry = torch.from_numpy(np.stack([read_mask_256(p) for p in df["mask_filepath"]]))
            sp = None
            if pool_name == "proc_dark_src":
                z = np.load(root / "pools" / f"rep{rep}_N{n}" / "source_proc_dark.npz")
                sp = (torch.from_numpy(z["imgs"]), torch.from_numpy(z["y_soft"]), 255.0)
            elif pool_name == "proc_dark_thick_src":
                z = np.load(root / "pools" / f"rep{rep}_N{n}" / "source_proc_dark_thick.npz")
                sp = (torch.from_numpy(z["imgs"]), torch.from_numpy(z["y_soft"]), 255.0)
            elif pool_name == "proc_dark_multiscale_src":
                z = np.load(root / "pools" / f"rep{rep}_N{n}" / "source_proc_dark_multiscale.npz")
                sp = (torch.from_numpy(z["imgs"]), torch.from_numpy(z["y_soft"]), 255.0)
            elif pool_name == "poisson_src":
                z = np.load(root / "pools" / f"rep{rep}_N{n}" / "source_poisson.npz")
                sp = (torch.from_numpy(z["imgs"]), torch.from_numpy(z["y_soft"]), 255.0)
            elif pool_name is not None:
                sx, sy, sc = load_pool(grid.pool_spec_path(cfg, pool_name, rep, n))
                sp = (torch.from_numpy(sx), torch.from_numpy(sy), sc)
            cache[key] = (rx, ry, torch.from_numpy(vx), torch.from_numpy(vy), sp)
        return cache[key]

    for j in sorted(todo, key=lambda x: (x["arm"], x["rep"], x["target"])):
        out_fp, t, arm = job_result_fp(root, j), j["target"], j["arm"]
        if j["kind"] == "oracle_conv":
            evals = {"crack500_test": c5_eval, t: tgt_eval_256(t)}
            nat_ev = {t: tgt_eval_native(t)}
            if ("or", t) not in cache:
                rows, adapt_idx, _ = sealed_halves(cfg, t)
                imgs, masks, rois = heldout.load_sealed(cfg, t)
                tr, va = oracle_split(rows, adapt_idx, ORACLE_SPLIT_SEED + SEALED_OFFSETS[t])
                cache[("or", t)] = tuple(torch.from_numpy(np.ascontiguousarray(a)) for a in
                                         (imgs[tr], masks[tr], rois[tr], imgs[va], masks[va], rois[va]))
            ox, oy, oroi, ovx, ovy, oroi_v = cache[("or", t)]
            train_and_eval_v2(cfg, out_fp, ox, oy, ovx, ovy, evals, nat_ev, j["model"], j["encoder"],
                              j["seed"], "oracle_conv", rx_roi=oroi, val_roi=oroi_v, epochs=int(j["epochs"]), meta=j)
            continue

        rep, n = j["rep"], j["n"]
        rx, ry, vx, vy, sp = src_rep(rep, n, j.get("src_pool"))

        if j["kind"] == "source_only":
            tgts = j["targets"]
            evals = {} if arm in BIPARTITE_ARMS else {"crack500_test": c5_eval, **{tk: tgt_eval_256(tk) for tk in tgts}}
            nat_ev = {tk: tgt_eval_native(tk) for tk in tgts}
            train_and_eval_v2(cfg, out_fp, rx, ry, vx, vy, evals, nat_ev, j["model"], j["encoder"],
                              j["seed"], "source_only", src_pool=sp, epochs=int(j["epochs"]), meta=j)
            continue

        evals = {} if arm in BIPARTITE_ARMS else {"crack500_test": c5_eval, t: tgt_eval_256(t)}
        nat_ev = {t: tgt_eval_native(t)}
        tp, traw, pi_p = None, None, 0.015

        if arm in ("explore_proc_dark", "dc_proc_dark", "bip_proc_dark"):
            z = np.load(root / "pools" / f"rep{rep}_N{n}" / f"{t}_proc_dark.npz")
            tp = (torch.from_numpy(z["imgs"]), torch.from_numpy(z["y_pure"]), torch.from_numpy(z["w_pure"]))
        elif arm == "explore_proc_dark_unvetoed":
            # Exact causal ablation of Veto Masking on 0-byte analytical synthesis: identical pools, W=255 everywhere
            z = np.load(root / "pools" / f"rep{rep}_N{n}" / f"{t}_proc_dark.npz")
            tp = (torch.from_numpy(z["imgs"]), torch.from_numpy(z["y_pure"]),
                  torch.from_numpy(np.full_like(z["w_pure"], 255)))
        elif arm == "explore_proc_dark_thick":
            z = np.load(root / "pools" / f"rep{rep}_N{n}" / f"{t}_proc_dark_thick.npz")
            tp = (torch.from_numpy(z["imgs"]), torch.from_numpy(z["y_pure"]), torch.from_numpy(z["w_pure"]))
        elif arm in ("explore_proc_dark_multiscale", "dc_proc_dark_multiscale"):
            z = np.load(root / "pools" / f"rep{rep}_N{n}" / f"{t}_proc_dark_multiscale.npz")
            tp = (torch.from_numpy(z["imgs"]), torch.from_numpy(z["y_pure"]), torch.from_numpy(z["w_pure"]))
        elif arm in ("explore_poisson_cutpaste", "bip_poisson_cutpaste"):
            z = np.load(root / "pools" / f"rep{rep}_N{n}" / f"{t}_poisson_cutpaste.npz")
            tp = (torch.from_numpy(z["imgs"]), torch.from_numpy(z["y_pure"]), torch.from_numpy(z["w_pure"]))
        elif arm == "explore_core_calibrated":
            z = np.load(root / "pools" / f"rep{rep}_N{n}" / f"{t}_core_calibrated.npz")
            tp = (torch.from_numpy(z["imgs"]), torch.from_numpy(z["y_pure"]), torch.from_numpy(z["w_pure"]))
        elif arm in ("tiled_vm_core", "bip_vm_core"):
            z = np.load(vroot / "pools" / f"rep{rep}_N{n}" / f"{t}_vm_core_edge.npz")
            tp = (torch.from_numpy(z["imgs"]), torch.from_numpy(z["y_pure"]), torch.from_numpy(z["w_pure"]))
        elif arm == "dc_vm_core":
            z = np.load(root / "pools" / f"rep{rep}_N{n}" / "deepcrack_vm_core_edge.npz")
            tp = (torch.from_numpy(z["imgs"]), torch.from_numpy(z["y_pure"]), torch.from_numpy(z["w_pure"]))
        elif arm == "tiled_vm_iad":
            z = np.load(vroot / "pools" / f"rep{rep}_N{n}" / f"{t}_vm_iad.npz")
            tp = (torch.from_numpy(z["imgs"]), torch.from_numpy(z["y_pure"]), torch.from_numpy(z["w_pure"]))
        elif arm == "tiled_vm_cutpaste":
            z = np.load(vroot / "pools" / f"rep{rep}_N{n}" / f"{t}_vm_cutpaste.npz")
            tp = (torch.from_numpy(z["imgs"]), torch.from_numpy(z["y_pure"]), torch.from_numpy(z["w_pure"]))
        elif arm in ("explore_nnpu", "explore_nnpu_exact"):
            # Unvetoed CoRe-Edge target pool is stored in {t}_vm_core_edge.npz with all-active weights (255),
            # matching paper/vm_uda_eval.py:438-441; nnPU replaces the veto mask with PU risk estimation.
            z = np.load(vroot / "pools" / f"rep{rep}_N{n}" / f"{t}_vm_core_edge.npz")
            tp = (torch.from_numpy(z["imgs"]), torch.from_numpy(z["y_pure"]),
                  torch.from_numpy(np.full_like(z["w_pure"], 255)))
            zb = np.load(vroot / "veto_bgs" / f"rep{rep}" / f"veto_v2_bgs_{t}.npz")
            pi_p = float(np.clip(zb["p_src"].astype(np.float32).mean() * 0.15, 0.005, 0.05))
        elif arm in ("explore_dacs_ce", "explore_dacs_ce_wide", "explore_fmu", "explore_fmu_srcpool"):
            z = np.load(vroot / "pools" / f"rep{rep}_N{n}" / f"{t}_pseudo.npz")
            traw = (torch.from_numpy(z["imgs"]), torch.from_numpy((z["w_pure"] > 127).astype(np.uint8)))

        train_and_eval_v2(cfg, out_fp, rx, ry, vx, vy, evals, nat_ev, j["model"], j["encoder"],
                          j["seed"], j["kind"], src_pool=sp, tgt_pool=tp, tgt_raw=traw,
                          epochs=int(j["epochs"]), pi_p=pi_p, meta=j)


def stage_run(cfg: dict, preset: str, workers: int, reps_arg: str | None = None,
              seeds_arg: str | None = None, arms_arg: str | None = None):
    fz = check_confirm_finished(cfg)
    root = explore2_root(cfg)
    n = int(fz["grid"]["n"])
    n_reps_all = int(fz["grid"]["replicates"])
    all_seeds = [int(s) for s in fz["grid"]["seeds"]]

    reps = [int(x) for x in reps_arg.split(",")] if reps_arg else list(range(5 if preset in ("fast", "fixes", "path2") else n_reps_all))
    seeds = [int(x) for x in seeds_arg.split(",")] if seeds_arg else (all_seeds[:3] if preset in ("fast", "fixes", "path2") else all_seeds)
    if arms_arg:
        arms = [x.strip() for x in arms_arg.split(",")]
    elif preset == "fixes":
        arms = list(REVIEWER_FIX_ARMS)
    elif preset == "path2":
        arms = list(PATH2_ARMS)
    else:
        arms = list(ALL_ARMS)

    stage_prepare(cfg, reps, n, fz["targets"], arms, workers=workers)
    jobs = build_jobs(fz, reps, seeds, all_seeds, arms, n)
    jobs_fp = root / "jobs.jsonl"
    with open(jobs_fp, "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    todo = [j for j in jobs if not job_result_fp(root, j).exists()]
    k = max(1, min(int(workers), len(todo) or 1))
    log(f"[explore_v2] preset={preset} reps={reps} seeds={seeds} arms={len(arms)} | "
        f"{len(jobs)} total jobs, {len(todo)} to run on {k} workers")
    t0 = time.time()
    if todo:
        cmds = [[sys.executable, "-m", "paper.explore_v2", "worker", "--config", cfg["_path"], "--jobs", str(jobs_fp),
                 "--worker", str(i), "--n_workers", str(k)] for i in range(k)]
        _run_parallel(cmds, k, root / "logs", progress=lambda: sum(job_result_fp(root, j).exists() for j in jobs),
                      total=len(jobs), cfg_env={
                          "PAPER_EVAL_BATCH": cfg["seg"].get("eval_batch", 64),
                          "OMP_NUM_THREADS": "2",
                          "MKL_NUM_THREADS": "2",
                          "OPENBLAS_NUM_THREADS": "2",
                      })
    write_json(root / "run_finished.json", dict(finished=time.ctime(), preset=preset, reps=reps, seeds=seeds,
                                                minutes=round((time.time() - t0) / 60, 1)))
    stage_report(cfg)


def _load_explore2_long(root: Path, targets: list[str], tiled: bool = False) -> pd.DataFrame:
    rows = []
    key = "test_tiled" if tiled else "test"
    rdir = root / "results"
    if not rdir.exists():
        return pd.DataFrame()
    tset = set(targets)
    for fp in sorted(rdir.rglob("*.json")):
        d = read_json(fp)
        m = d.get("meta", {})
        if m.get("arm") in BIPARTITE_ARMS:
            continue
        block = d.get(key, {})
        for t, sc in block.items():
            if t not in tset or not isinstance(sc, dict):
                continue
            row = dict(arm=m["arm"], rep=int(m.get("rep", -1)), model=m["model"], seed=int(m["seed"]), target=t)
            for mk in METRICS:
                if mk in sc and sc[mk] is not None:
                    row[mk] = float(sc[mk])
            if not tiled and "crack500_test" in d.get("test", {}):
                row["crack500_dice"] = float(d["test"]["crack500_test"]["dice"])
            rows.append(row)
    return pd.DataFrame(rows)


def _paired_summary(df: pd.DataFrame, a: str, b: str, target: str, model: str, metric: str,
                    targets: list[str] | None = None) -> dict | None:
    if target == "pooled":
        sub = per_run_pooled(df, targets or sorted(df["target"].unique()), metric).dropna(subset=[metric])
    else:
        sub = df[df["target"] == target]
    if model != "both":
        sub = sub[sub["model"] == model]
    da = sub[sub["arm"] == a][["rep", "model", "seed", metric]]
    db = sub[sub["arm"] == b][["rep", "model", "seed", metric]]
    m = da.merge(db, on=["rep", "model", "seed"], suffixes=("_a", "_b"))
    if m.empty:
        return None
    m["delta"] = m[f"{metric}_a"] - m[f"{metric}_b"]
    by_rep = {r: g["delta"].to_numpy() for r, g in m.groupby("rep")}
    rep_means = np.array([v.mean() for v in by_rep.values()])
    if len(rep_means) < 2:
        return None
    boot = stats.hier_bootstrap(by_rep, B=5000, seed=0)
    return dict(
        A=a, B=b, target=target, model=model, metric=metric, n_reps=len(rep_means),
        delta=float(rep_means.mean()), lo=float(np.percentile(boot, 2.5)), hi=float(np.percentile(boot, 97.5)),
        p=stats.ttest_1samp(rep_means), wins=f"{int((rep_means > 0).sum())}/{len(rep_means)}",
    )


def _audit_native_gt(cfg: dict, targets: list[str], out_fp: Path) -> dict:
    """Audit exact native-resolution ground-truth crack pixel percentage on sealed benchmarks."""
    audit = {}
    for t in targets:
        try:
            _, y_t, roi_t = load_native_test_set(cfg, t)
            y_np = (y_t.numpy() > 0)
            r_np = (roi_t.numpy() > 0)
            full_pct = float(y_np.mean() * 100.0)
            roi_pct = float((y_np & r_np).sum() / max(int(r_np.sum()), 1) * 100.0)
            audit[t] = dict(
                n_test=int(len(y_np)), native_res=f"{y_np.shape[1]}x{y_np.shape[2]}",
                crack_pct_full=round(full_pct, 4), crack_pct_in_roi=round(roi_pct, 4),
                roi_frac=round(float(r_np.mean()), 4),
            )
        except Exception as exc:
            audit[t] = dict(error=str(exc))
    write_json(out_fp, audit)
    return audit


def stage_report(cfg: dict):
    fz = load_freeze()
    targets = fz["targets"]
    root = explore2_root(cfg)

    df_conf = load_long(vm_root(cfg) / "results", targets, METRICS)
    df_256 = _load_explore2_long(root, targets, tiled=False)
    df_til = _load_explore2_long(root, targets, tiled=True)
    df_all256 = pd.concat([df_conf, df_256], ignore_index=True)
    native_audit = _audit_native_gt(cfg, targets, root / "native_gt_audit.json")

    lines = [
        "# POST-FREEZE EXPLORATORY v2: Reviewer-Proofing Ablations & Native-Scale Tiled Evaluation",
        "",
        "Strictly post-freeze; same sealed adapt/test halves, replicates, seeds, backbones, and scorer.",
        "",
        "## 0. Native-Resolution Sealed Test Ground-Truth Audit",
        "",
        "| target | n_test | native_res | crack_pct_full | crack_pct_in_roi | roi_frac |",
        "|---|---|---|---|---|---|",
    ]
    for t, info in native_audit.items():
        if "error" not in info:
            lines.append(
                f"| {t} | {info['n_test']} | {info['native_res']} | "
                f"{info['crack_pct_full']:.3f}% | {info['crack_pct_in_roi']:.3f}% | {info['roi_frac']:.4f} |"
            )

    lines += [
        "",
        "## 1. Standard 256 px Summary Means (Per-Target)",
        "",
        "| arm | model | target | F1@tol2 | AP@tol2 | AP_full | ODS-F1 | n_runs |",
        "|---|---|---|---|---|---|---|---|",
    ]
    if not df_256.empty:
        for (arm, mod, tgt), g in df_256.groupby(["arm", "model", "target"]):
            apf = g["ap_full"].mean() if "ap_full" in g else float("nan")
            lines.append(
                f"| {arm} | {mod} | {tgt} | {g['f1_tol2'].mean():.4f} | {g['ap_tol2'].mean():.4f} | "
                f"{apf:.4f} | {g['ods_f1_tol2'].mean():.4f} | {len(g)} |"
            )

    cmp_rows, cmp_til_rows = [], []
    b_arms_all = [
        "tiled_source_core", "tiled_vm_cutpaste", "tiled_vm_iad",
        "explore_proc_dark", "explore_proc_dark_unvetoed", "explore_proc_dark_thick",
        "explore_proc_dark_multiscale",
        "explore_poisson_cutpaste", "explore_nnpu", "explore_nnpu_exact",
        "explore_dacs_ce", "explore_dacs_ce_wide", "explore_fmu", "explore_fmu_srcpool",
        "explore_core_calibrated",
    ]

    lines += [
        "",
        "## 2a. Standard 256 px Paired Comparisons vs. Retrained `tiled_vm_core` (Exact Table VII Match, Pooled)",
        "",
        "| A | B | model | metric | R | delta | 95% CI | p | wins (reps) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    if not df_256.empty and "tiled_vm_core" in set(df_256["arm"]):
        for b_arm in b_arms_all:
            if b_arm not in set(df_256["arm"]):
                continue
            for mod in ["both", "mobilenetv3_unet", "resnet18_unet"]:
                for met in ["f1_tol2", "ap_tol2", "ods_f1_tol2"]:
                    r = _paired_summary(df_256, "tiled_vm_core", b_arm, "pooled", mod, met, targets=targets)
                    if r:
                        cmp_rows.append(r)
                        lines.append(
                            f"| {r['A']} | {r['B']} | {r['model']} | {r['metric']} | {r['n_reps']} | "
                            f"{r['delta']:+.4f} | [{r['lo']:+.4f}, {r['hi']:+.4f}] | {r['p']:.4f} | {r['wins']} |"
                        )

    lines += [
        "",
        "## 2b. Standard 256 px Paired Comparisons vs. Frozen `target_vm_core_edge` (Pooled)",
        "",
        "| A | B | model | metric | R | delta | 95% CI | p | wins (reps) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for b_arm in b_arms_all:
        if df_all256.empty or b_arm not in set(df_all256["arm"]) or "target_vm_core_edge" not in set(df_all256["arm"]):
            continue
        for mod in ["both", "mobilenetv3_unet", "resnet18_unet"]:
            for met in ["f1_tol2", "ap_tol2", "ods_f1_tol2"]:
                r = _paired_summary(df_all256, "target_vm_core_edge", b_arm, "pooled", mod, met, targets=targets)
                if r:
                    cmp_rows.append(r)
                    lines.append(
                        f"| {r['A']} | {r['B']} | {r['model']} | {r['metric']} | {r['n_reps']} | "
                        f"{r['delta']:+.4f} | [{r['lo']:+.4f}, {r['hi']:+.4f}] | {r['p']:.4f} | {r['wins']} |"
                    )

    lines += [
        "",
        "## 3. Native-Scale Non-Overlapping Grid Tiled Evaluation (512x512 CRKWH100/CrackLS315; 1024x1024 Stone331; native d=2 px)",
        "",
        "| arm | model | target | Tiled F1@tol2 | Tiled AP@tol2 | Tiled AP_full | Tiled ODS-F1 | n_runs |",
        "|---|---|---|---|---|---|---|---|",
    ]
    if not df_til.empty:
        for (arm, mod, tgt), g in df_til.groupby(["arm", "model", "target"]):
            apf = g["ap_full"].mean() if "ap_full" in g else float("nan")
            lines.append(
                f"| {arm} | {mod} | {tgt} | {g['f1_tol2'].mean():.4f} | {g['ap_tol2'].mean():.4f} | "
                f"{apf:.4f} | {g['ods_f1_tol2'].mean():.4f} | {len(g)} |"
            )

    lines += [
        "",
        "## 4. Native-Scale Tiled Paired Comparisons (`tiled_vm_core` vs. Controls, Pooled)",
        "",
        "| A | B | model | metric | R | delta | 95% CI | p | wins (reps) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    if not df_til.empty and "tiled_vm_core" in set(df_til["arm"]):
        for b_arm in b_arms_all:
            if b_arm not in set(df_til["arm"]):
                continue
            for mod in ["both", "mobilenetv3_unet", "resnet18_unet"]:
                for met in ["f1_tol2", "ap_tol2", "ods_f1_tol2"]:
                    r = _paired_summary(df_til, "tiled_vm_core", b_arm, "pooled", mod, met, targets=targets)
                    if r:
                        cmp_til_rows.append(r)
                        lines.append(
                            f"| {r['A']} | {r['B']} | {r['model']} | {r['metric']} | {r['n_reps']} | "
                            f"{r['delta']:+.4f} | [{r['lo']:+.4f}, {r['hi']:+.4f}] | {r['p']:.4f} | {r['wins']} |"
                        )

    lines += [
        "",
        "## 5. Causal Veto & Width-Prior Ablations for 0-Byte `Proc-Dark` (Pooled)",
        "",
        "| scale | A | B | model | metric | R | delta | 95% CI | p | wins (reps) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    proc_pairs = [
        ("explore_proc_dark", ["explore_proc_dark_unvetoed", "explore_proc_dark_thick",
                               "explore_proc_dark_multiscale",
                               "tiled_source_core", "tiled_vm_core", "tiled_vm_iad"]),
        ("explore_proc_dark_multiscale", ["tiled_source_core", "tiled_vm_core", "tiled_vm_iad",
                                          "tiled_vm_cutpaste", "explore_poisson_cutpaste",
                                          "explore_proc_dark_thick"]),
        ("explore_proc_dark_thick", ["tiled_source_core", "tiled_vm_core", "tiled_vm_iad",
                                     "tiled_vm_cutpaste", "explore_poisson_cutpaste"]),
    ]
    for sc_name, df_sc in [("256px", df_256), ("tiled", df_til)]:
        if df_sc.empty:
            continue
        arms_sc = set(df_sc["arm"])
        for a_arm, b_list in proc_pairs:
            if a_arm not in arms_sc:
                continue
            for b_arm in b_list:
                if b_arm not in arms_sc:
                    continue
                for mod in ["both", "mobilenetv3_unet", "resnet18_unet"]:
                    for met in ["f1_tol2", "ap_tol2", "ods_f1_tol2"]:
                        r = _paired_summary(df_sc, a_arm, b_arm, "pooled", mod, met, targets=targets)
                        if r:
                            if sc_name == "tiled":
                                cmp_til_rows.append(r)
                            else:
                                cmp_rows.append(r)
                            lines.append(
                                f"| {sc_name} | {r['A']} | {r['B']} | {r['model']} | {r['metric']} | {r['n_reps']} | "
                                f"{r['delta']:+.4f} | [{r['lo']:+.4f}, {r['hi']:+.4f}] | {r['p']:.4f} | {r['wins']} |"
                            )

    # Section 6: In-domain CRACK500 retention, pure-CE DACS confidence audit & unified Table VII export (with rep SDs)
    aux_rows = []
    for fp in sorted((root / "results").rglob("*.json")):
        d = read_json(fp)
        m = d.get("meta", {})
        c5 = d.get("test", {}).get("crack500_test", {}).get("dice")
        dq = d.get("extra", {}).get("dacs_ce_q", {})
        aux_rows.append(dict(
            arm=m.get("arm"), model=m.get("model"), rep=int(m.get("rep", -1)), seed=int(m.get("seed", 0)),
            c5_dice=c5, thr=d.get("thr"),
            dacs_q=dq.get("mean_q"), dacs_q_early=dq.get("q_early"), dacs_q_late=dq.get("q_late"),
        ))
    df_aux = pd.DataFrame(aux_rows) if aux_rows else pd.DataFrame()
    if not df_aux.empty:
        lines += [
            "",
            "## 6. In-Domain Retention (`crack500_test.dice`), Threshold & `dacs_ce` Confidence Audit",
            "",
            "| arm | model | crack500_test.dice | mean_thr | dacs_ce mean_q | q_early | q_late | n_files |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for (arm, mod), g in df_aux.groupby(["arm", "model"]):
            c5m = f"{g['c5_dice'].mean():.4f}" if g["c5_dice"].notna().any() else "-"
            thm = f"{g['thr'].mean():.3f}" if g["thr"].notna().any() else "-"
            qm = f"{g['dacs_q'].mean():.4f}" if g["dacs_q"].notna().any() else "-"
            qe = f"{g['dacs_q_early'].mean():.4f}" if g["dacs_q_early"].notna().any() else "-"
            ql = f"{g['dacs_q_late'].mean():.4f}" if g["dacs_q_late"].notna().any() else "-"
            lines.append(f"| {arm} | {mod} | {c5m} | {thm} | {qm} | {qe} | {ql} | {len(g)} |")

    # Section 7: Unified Table VII summary CSV + Markdown (pooled means + replicate-level SDs)
    tab7_rows = []
    if not df_256.empty and not df_til.empty:
        def _pooled_rep_stats(df_in: pd.DataFrame, arm: str, met: str, mod: str = "both") -> tuple[float, float]:
            sub = per_run_pooled(df_in[df_in["arm"] == arm], targets, met).dropna(subset=[met])
            if mod != "both":
                sub = sub[sub["model"] == mod]
            if sub.empty:
                return float("nan"), float("nan")
            rm = sub.groupby("rep")[met].mean()
            return float(rm.mean()), (float(rm.std(ddof=1)) if len(rm) > 1 else 0.0)

        lines += [
            "",
            "## 7. Unified Table VII Summary (Pooled Means ± Rep SD Across All explore_v2 Arms)",
            "",
            "| arm | 256 F1 | 256 AP | 256 ODS | Tiled F1 (±SD) | Tiled AP (±SD) | Tiled ODS | Tiled MobV3 F1 | Tiled Res18 F1 | C5 MobV3 | C5 Res18 |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for arm in sorted(set(df_til["arm"])):
            f256, f256_sd = _pooled_rep_stats(df_256, arm, "f1_tol2")
            a256, a256_sd = _pooled_rep_stats(df_256, arm, "ap_tol2")
            o256, _ = _pooled_rep_stats(df_256, arm, "ods_f1_tol2")
            ft, ft_sd = _pooled_rep_stats(df_til, arm, "f1_tol2")
            at, at_sd = _pooled_rep_stats(df_til, arm, "ap_tol2")
            ot, ot_sd = _pooled_rep_stats(df_til, arm, "ods_f1_tol2")
            ft_m, ft_m_sd = _pooled_rep_stats(df_til, arm, "f1_tol2", "mobilenetv3_unet")
            ft_r, ft_r_sd = _pooled_rep_stats(df_til, arm, "f1_tol2", "resnet18_unet")
            c5_m = float(df_aux[(df_aux.arm == arm) & (df_aux.model == "mobilenetv3_unet")]["c5_dice"].mean()) if not df_aux.empty else float("nan")
            c5_r = float(df_aux[(df_aux.arm == arm) & (df_aux.model == "resnet18_unet")]["c5_dice"].mean()) if not df_aux.empty else float("nan")
            tab7_rows.append(dict(
                arm=arm, f1_256=f256, f1_256_sd=f256_sd, ap_256=a256, ap_256_sd=a256_sd, ods_256=o256,
                f1_tiled=ft, f1_tiled_sd=ft_sd, ap_tiled=at, ap_tiled_sd=at_sd, ods_tiled=ot, ods_tiled_sd=ot_sd,
                f1_tiled_mobv3=ft_m, f1_tiled_mobv3_sd=ft_m_sd, f1_tiled_res18=ft_r, f1_tiled_res18_sd=ft_r_sd,
                c5_mobv3=c5_m, c5_res18=c5_r,
            ))
            lines.append(
                f"| {arm} | {f256:.4f} | {a256:.4f} | {o256:.4f} | {ft:.4f} ± {ft_sd:.4f} | "
                f"{at:.4f} ± {at_sd:.4f} | {ot:.4f} | {ft_m:.4f} | {ft_r:.4f} | {c5_m:.4f} | {c5_r:.4f} |"
            )

    # Section 8: Thick-Crack DeepCrack Stress Test (4.33% crack px, official 300/237 split)
    dc_rows = []
    for fp in sorted((root / "results").rglob("*.json")):
        d = read_json(fp)
        m = d.get("meta", {})
        if m.get("arm") not in DEEPCRACK_ARMS:
            continue
        sc256 = d.get("test", {}).get("deepcrack", {})
        sctil = d.get("test_tiled", {}).get("deepcrack", {})
        if not sctil:
            continue
        dc_rows.append(dict(
            arm=m["arm"], rep=int(m.get("rep", -1)), model=m["model"], seed=int(m.get("seed", 0)),
            target="deepcrack",
            f1_256=float(sc256.get("f1_tol2", float("nan"))),
            dice_256=float(sc256.get("dice", float("nan"))),
            f1_tol2=float(sctil.get("f1_tol2", float("nan"))),
            ap_tol2=float(sctil.get("ap_tol2", float("nan"))),
            ap_full=float(sctil["ap_full"]) if sctil.get("ap_full") is not None else float("nan"),
            ods_f1_tol2=float(sctil.get("ods_f1_tol2", float("nan"))),
            dice=float(sctil.get("dice", float("nan"))),
            iou=float(sctil.get("iou", float("nan"))),
            bipartite_f1_tol2=float(sctil.get("bipartite_f1_tol2", float("nan"))),
            pred_gt_area_ratio=float(sctil.get("pred_gt_area_ratio", float("nan"))),
        ))
    if dc_rows:
        df_dc = pd.DataFrame(dc_rows)
        df_dc.to_csv(root / "path2_deepcrack.csv", index=False)
        lines += [
            "",
            "## 8. Thick-Crack Cross-Sensor Stress Test: DeepCrack (4.33% Crack Px, Native 384x544 Tiled)",
            "",
            "| arm | 256 F1 | Tiled F1@tol2 | Tiled AP@tol2 | Tiled AP_full | Pixel Dice | Pixel IoU | Bipartite F1@tol2 | Area Ratio | MobV3 F1 | Res18 F1 |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for arm in sorted(df_dc["arm"].unique()):
            g = df_dc[df_dc["arm"] == arm]
            m3 = g[g["model"] == "mobilenetv3_unet"]["f1_tol2"].mean()
            r18 = g[g["model"] == "resnet18_unet"]["f1_tol2"].mean()
            lines.append(
                f"| {arm} | {g['f1_256'].mean():.4f} | {g['f1_tol2'].mean():.4f} | {g['ap_tol2'].mean():.4f} | "
                f"{g['ap_full'].mean():.4f} | {g['dice'].mean():.4f} | {g['iou'].mean():.4f} | "
                f"{g['bipartite_f1_tol2'].mean():.4f} | {g['pred_gt_area_ratio'].mean():.2f} | {m3:.4f} | {r18:.4f} |"
            )
        lines += [
            "",
            "| A | B | metric | R | delta | 95% CI | p | wins (reps) |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for a_dc in ("dc_proc_dark_multiscale", "dc_proc_dark", "dc_vm_core"):
            for b_dc in ("dc_source_core", "dc_vm_core", "dc_proc_dark"):
                if a_dc == b_dc or a_dc not in set(df_dc["arm"]) or b_dc not in set(df_dc["arm"]):
                    continue
                for met in ("f1_tol2", "ap_tol2", "dice", "bipartite_f1_tol2"):
                    r = _paired_summary(df_dc, a_dc, b_dc, "deepcrack", "both", met, targets=["deepcrack"])
                    if r:
                        lines.append(
                            f"| {r['A']} | {r['B']} | {r['metric']} | {r['n_reps']} | "
                            f"{r['delta']:+.4f} | [{r['lo']:+.4f}, {r['hi']:+.4f}] | {r['p']:.4f} | {r['wins']} |"
                        )

    # Section 9: 1-to-1 Bipartite Boundary Matching Verification on Sealed Native Tiled Targets
    bip_rows = []
    for fp in sorted((root / "results").rglob("*.json")):
        d = read_json(fp)
        m = d.get("meta", {})
        arm = m.get("arm")
        if arm not in (BIPARTITE_ARMS | {"explore_proc_dark_multiscale"}):
            continue
        if arm == "explore_proc_dark_multiscale" and int(m.get("seed", 0)) != 0:
            continue
        for t, sctil in d.get("test_tiled", {}).items():
            if t not in set(targets) or "bipartite_f1_tol2" not in sctil:
                continue
            bip_rows.append(dict(
                arm=arm, rep=int(m.get("rep", -1)), model=m["model"], seed=int(m.get("seed", 0)), target=t,
                f1_tol2=float(sctil["f1_tol2"]),
                bipartite_f1_tol2=float(sctil["bipartite_f1_tol2"]),
                bipartite_p_tol2=float(sctil["bipartite_p_tol2"]),
                bipartite_r_tol2=float(sctil["bipartite_r_tol2"]),
                dice=float(sctil["dice"]),
                iou=float(sctil["iou"]),
                ap_full=float(sctil["ap_full"]) if sctil.get("ap_full") is not None else float("nan"),
                pred_gt_area_ratio=float(sctil["pred_gt_area_ratio"]),
            ))
    if bip_rows:
        df_bip = pd.DataFrame(bip_rows)
        df_bip.to_csv(root / "path2_bipartite.csv", index=False)
        lines += [
            "",
            "## 9. Exact 1-to-1 Bipartite Boundary Matching (Hopcroft-Karp After Thinning, Sealed Native Tiled, R=5 s0)",
            "",
            "| arm | Dilated F1@tol2 | 1-to-1 Bipartite F1@tol2 | Bip. Prec | Bip. Rec | Pixel Dice | Pixel IoU | AP_full | Pred/GT Area |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for arm in sorted(df_bip["arm"].unique()):
            g = df_bip[df_bip["arm"] == arm]
            lines.append(
                f"| {arm} | {g['f1_tol2'].mean():.4f} | {g['bipartite_f1_tol2'].mean():.4f} | "
                f"{g['bipartite_p_tol2'].mean():.4f} | {g['bipartite_r_tol2'].mean():.4f} | "
                f"{g['dice'].mean():.4f} | {g['iou'].mean():.4f} | {g['ap_full'].mean():.4f} | "
                f"{g['pred_gt_area_ratio'].mean():.2f} |"
            )

    rep_fp = root / "report_explore_v2.md"
    rep_fp.write_text("\n".join(lines) + "\n")
    if cmp_rows:
        pd.DataFrame(cmp_rows).to_csv(root / "comparisons_256.csv", index=False)
    if cmp_til_rows:
        pd.DataFrame(cmp_til_rows).to_csv(root / "comparisons_tiled.csv", index=False)
    if not df_256.empty:
        df_256.to_csv(root / "results_256.csv", index=False)
    if not df_til.empty:
        df_til.to_csv(root / "results_tiled.csv", index=False)
    if tab7_rows:
        pd.DataFrame(tab7_rows).to_csv(root / "tab_explore_v2.csv", index=False)
    log(f"[explore_v2] wrote {rep_fp}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("run")
    pr.add_argument("--config", required=True)
    pr.add_argument("--preset", choices=["fast", "full", "fixes", "path2"], default="fast")
    pr.add_argument("--workers", type=int, default=6)
    pr.add_argument("--reps", default=None, help="Comma-separated rep indices (default: 0..4 fast/fixes, 0..11 full)")
    pr.add_argument("--seeds", default=None, help="Comma-separated seeds (default: 0,1,2 fast/fixes, all 5 full)")
    pr.add_argument("--arms", default=None, help="Comma-separated arm names")

    pw = sub.add_parser("worker")
    pw.add_argument("--config", required=True)
    pw.add_argument("--jobs", required=True)
    pw.add_argument("--worker", type=int, required=True)
    pw.add_argument("--n_workers", type=int, required=True)

    pp = sub.add_parser("report")
    pp.add_argument("--config", required=True)

    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.cmd == "run":
        stage_run(cfg, args.preset, args.workers, args.reps, args.seeds, args.arms)
    elif args.cmd == "worker":
        run_worker(cfg, Path(args.jobs), args.worker, args.n_workers)
    elif args.cmd == "report":
        stage_report(cfg)


if __name__ == "__main__":
    main()

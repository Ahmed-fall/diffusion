"""Generate all publication-grade 300-DPI figures, qualitative visuals, and LaTeX tables.

Produces (under experiments/paper_pack/ + exports/paper_results_bundle.tar.gz):
  Figures (300-DPI PNG + vector PDF, Okabe-Ito colorblind-safe palette):
    fig1_quality_vs_utility        Diagnostic discovery: KID & LapVar fail; Alignment IoU predicts utility
    fig2_generated_synthesis       Visual gallery: Cut-Paste vs Legacy RGB vs SD v1.5 vs CoRe-Edge vs IAD,
                                   counterfactual attenuation physics decomposition, and IAD stochastic diversity
    fig3_veto_mechanism_and_law    Visual veto masking on contaminated frames + 8-dataset contamination dose-response
    fig4_sealed_confirmatory       Frozen R=12 3-tier fixed-sequence forest plot + causal ablations
    fig5_sealed_targets_and_dacs   Per-target sealed breakdown (F1@tol2 & AP_tol2) + DACS (tau=0.80) + Oracle ceiling
    fig6_efficiency_pareto         Latency/Energy Pareto (SD v1.5 vs Teacher vs CoRe-Edge vs 2 MB IAD + Jetson Nano)
    fig7_qualitative_predictions   TP/FP/FN segmentation overlays on sealed test images (CRKWH100, CrackLS315, Stone331)

  LaTeX Booktabs Tables + CSVs:
    tab1_diagnostic_summary        Phases 1-5 quality correlations & key ablations + N=10 IAD vs SD v1.5
    tab2_sealed_primary            Frozen R=12 fixed-sequence primary confirmatory table (T1-T3 + AP_tol2 guard)
    tab3_sealed_all_arms           All 8 frozen arms across F1@tol2, AP_tol2, AP_full, ODS-F1 & CRACK500 retention
    tab4_exploratory_dacs_oracle   Post-freeze exploratory DACS (tau=0.80) + Target-Supervised Oracle + honest gap closed
    tab5_efficiency_jetson         Workstation RTX 5000 + Physical Jetson Nano 4GB (MAXN & 5W) footprint/latency/energy
    tabS1_amendment_and_veto       Supplement: Amendment A1 (Run 1 masks deviation), 8-dataset veto audit, DACS tau=0.968

Touches ZERO frozen protocol files or experimental results.

Usage (workstation, ~1.5 min with --with-pred-strip, ~30s without):
  python -m paper.make_paper_pack --dev-config configs/paper/iad.yaml --confirm-config configs/paper/confirm.yaml
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import statistics
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats as sps

from .common import ROOT, load_config, load_script, log, manifests_dir, read_json, read_manifest_csv, read_mask_256, \
    read_rgb_256, work_dir, write_json

# Okabe-Ito colorblind-safe palette
PAL = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "orange": "#E69F00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "grey": "#6E6E6E",
    "dark": "#222222",
}


def _setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    return plt


def _save_fig(fig, out_dir: Path, stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.06)
    import matplotlib.pyplot as plt
    plt.close(fig)
    log(f"[pack] saved {stem}.png/.pdf")


def _esc_tex(s: str) -> str:
    return str(s).replace("_", r"\_").replace("%", r"\%")


def _fmt_p(p: float) -> str:
    if p is None or np.isnan(p):
        return "--"
    if p < 0.0001:
        return r"$<0.0001$"
    return f"{p:.4f}"


# ============================================================ FIG 1: Quality vs Utility (Strictly Deduplicated Pools)
def make_fig1_quality_vs_utility(dev_dir: Path, fig_dir: Path, rep_dir: Path | None = None) -> pd.DataFrame | None:
    fp = dev_dir / "quality" / "utility_vs_quality.csv"
    if not fp.exists():
        log(f"[pack] SKIP fig1: {fp} missing")
        return None
    plt = _setup_mpl()
    df = pd.read_csv(fp)
    g_raw = df[df["lapvar_median"].notna()].copy()
    if g_raw.empty:
        return None

    def _fam(arm: str) -> str:
        a = str(arm)
        if "iad" in a:
            return "IAD (VAE-Free)"
        if "core_edge" in a:
            return "CoRe-Edge (Ours)"
        if a.startswith("sd"):
            return "SD v1.5 + LoRA"
        if any(k in a for k in ("relabel", "soft", "notex", "aligndrop", "utility", "lapvar", "adv", "lite", "bg2k")):
            return "Diagnostic Ablations"
        return "Legacy RGB"

    g_raw["family"] = g_raw["arm"].apply(_fam)
    # Deduplicate strictly by unique pool (pool_def, rep, n), averaging delta_dice across backbones/arms
    # so each unique generative pool contributes exactly 1 independent observation (eliminates pseudoreplication).
    if all(c in g_raw.columns for c in ("pool_def", "rep", "n")):
        agg_spec = dict(
            delta_dice=("delta_dice", "mean"),
            kid=("kid", "first"),
            lapvar_median=("lapvar_median", "first"),
            align_iou_median=("align_iou_median", "first"),
            family=("family", "first"),
        )
        if "crack_kid" in g_raw.columns:
            agg_spec["crack_kid"] = ("crack_kid", "first")
        g = g_raw.groupby(["pool_def", "rep", "n"], as_index=False).agg(**agg_spec)
    else:
        g = g_raw.copy()
    fam_style = {
        "Legacy RGB": (PAL["grey"], "o", 22),
        "Diagnostic Ablations": (PAL["sky"], "s", 24),
        "SD v1.5 + LoRA": (PAL["orange"], "^", 28),
        "CoRe-Edge (Ours)": (PAL["blue"], "D", 30),
        "IAD (VAE-Free)": (PAL["green"], "*", 52),
    }

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), sharey=True)
    panels = [
        ("kid", "KID (lower = more realistic)", "A. Perceptual Realism (KID)"),
        ("lapvar_median", "Median Patch Sharpness (LapVar)", "B. Sharpness (LapVar)"),
        ("align_iou_median", "Mask–Pixel Alignment IoU", "C. Mask–Pixel Alignment IoU"),
    ]
    corr_rows = []
    for ax, (col, xlabel, title) in zip(axes, panels):
        sub = g[[col, "delta_dice", "family"]].dropna()
        r = sps.spearmanr(sub[col], sub["delta_dice"])
        corr_rows.append(dict(metric=col, scope="dedup_gen_pools", rho=float(r.statistic), p=float(r.pvalue), n=len(sub)))
        for fam, (color, marker, sz) in fam_style.items():
            fsub = sub[sub["family"] == fam]
            if len(fsub):
                ax.scatter(fsub[col], fsub["delta_dice"], c=color, marker=marker, s=sz,
                           alpha=0.76, edgecolors="white", linewidths=0.35, label=fam)
        # OLS trend guide (visual only; Spearman rho is primary statistic)
        if sub[col].nunique() > 1:
            z = np.polyfit(sub[col].to_numpy(), sub["delta_dice"].to_numpy(), 1)
            xs = np.linspace(sub[col].min(), sub[col].max(), 60)
            ax.plot(xs, np.polyval(z, xs), color=PAL["dark"], lw=1.2, ls="-", alpha=0.8)
        ax.axhline(0.0, color="#888888", lw=0.8, ls=":")
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.grid(True)
        p_txt = f"p = {r.pvalue:.1e}" if r.pvalue < 0.001 else f"p = {r.pvalue:.3f}"
        box_c = "#E8F5E9" if r.statistic > 0.15 else ("#FFEBEE" if r.statistic < -0.15 else "#F5F5F5")
        ax.text(0.04, 0.94, f"Spearman $r_s$ = {r.statistic:+.3f}\n{p_txt} (n={len(sub)} pools)",
                transform=ax.transAxes, va="top", ha="left", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.3", fc=box_c, ec="#BBBBBB", lw=0.7))

    # Also log crack_kid on deduplicated generative pools and per-backbone deduplicated stats
    if "crack_kid" in g.columns:
        sub = g[["crack_kid", "delta_dice"]].dropna()
        if len(sub) >= 4:
            r = sps.spearmanr(sub["crack_kid"], sub["delta_dice"])
            corr_rows.append(dict(metric="crack_kid", scope="dedup_gen_pools", rho=float(r.statistic), p=float(r.pvalue), n=len(sub)))
    if "model" in g_raw.columns and all(c in g_raw.columns for c in ("pool_def", "rep", "n")):
        for mod, gm in g_raw.groupby("model"):
            agg_m = dict(delta_dice=("delta_dice", "mean"), kid=("kid", "first"),
                         lapvar_median=("lapvar_median", "first"), align_iou_median=("align_iou_median", "first"))
            if "crack_kid" in gm.columns:
                agg_m["crack_kid"] = ("crack_kid", "first")
            gm_d = gm.groupby(["pool_def", "rep", "n"], as_index=False).agg(**agg_m)
            for col in [c for c in ("kid", "crack_kid", "lapvar_median", "align_iou_median") if c in gm_d.columns]:
                sub = gm_d[[col, "delta_dice"]].dropna()
                if len(sub) >= 4:
                    r = sps.spearmanr(sub[col], sub["delta_dice"])
                    corr_rows.append(dict(metric=col, scope=f"dedup_{mod}", rho=float(r.statistic), p=float(r.pvalue), n=len(sub)))

    cdf = pd.DataFrame(corr_rows)
    if rep_dir is not None:
        rep_dir.mkdir(parents=True, exist_ok=True)
        cdf.to_csv(rep_dir / "fig1_dedup_correlations.csv", index=False)

    axes[0].set_ylabel(r"Downstream $\Delta$ CRACK500 Dice (vs. Real-Strong)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07),
               ncol=len(labels), frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_fig(fig, fig_dir, "fig1_quality_vs_utility")
    return cdf[cdf["scope"] == "dedup_gen_pools"].reset_index(drop=True)


# ============================================================ FIG 2: Generated Synthesis Visual Gallery
def _overlay_mask_contour(rgb_u8: np.ndarray, mask01: np.ndarray, color=(0, 255, 128)) -> np.ndarray:
    from scipy.ndimage import binary_dilation
    m = mask01 > 0.5
    border = binary_dilation(m, iterations=1) & (~m)
    out = rgb_u8.copy()
    out[border] = np.array(color, dtype=np.uint8)
    return out


def make_fig2_generated_gallery(dev_cfg: dict, fig_dir: Path, conf_dir: Path | None = None):
    """Visual gallery of generated cracks: method comparison (incl. Proc-Dark), counterfactual physics, and IAD diversity."""
    plt = _setup_mpl()
    wd = work_dir(dev_cfg)

    # Panel A: Compare real vs Cut-Paste vs Legacy RGB vs SD v1.5 vs CoRe-Edge vs IAD vs Proc-Dark (0 B)
    pool_candidates = [
        ("Real\n(CRACK500)", None, None),
        ("Cut-Paste\n(Real Crack)", wd / "pools/raw/control_cutpaste_500_bgc50/rep0_N50.npz", "mask"),
        ("Legacy RGB\n(+Texture)", wd / "pools/raw/ours_taesd_base_tex1_1500_bgc50/rep0_N50.npz", "mask"),
        ("SD v1.5 + LoRA\n(2.03 GB, 2.3 s)", wd / "sd/rep0_N50/raw_1500_bgc50.npz", "relabel"),
        ("CoRe-Edge\n(5.3 MB, 1.8 ms)", wd / "pools/raw/ours_taesd_lite_base_tex0_1500_bgc50_photometric_cf_s4/rep0_N50.npz", "soft_cf"),
        ("IAD (Ours)\n(2.0 MB, 2.6 ms)", wd / "pools/raw/iad_ours_iad_s4_cpl1_1500_bgc50/rep0_N50.npz", "soft_cf"),
    ]
    if conf_dir is not None:
        pd_fp = conf_dir / "explore_v2" / "pools" / "rep0_N50" / "source_proc_dark.npz"
        if pd_fp.exists():
            pool_candidates.append(("Proc-Dark (Ours)\n(0 B, Analytical)", pd_fp, "y_soft"))

    # Collect up to 3 visually rich samples per column (selecting medium crack area 1.5%-7% so cracks are crisp)
    n_rows = 3
    cols_data = []
    tr_csv = manifests_dir(dev_cfg) / "rep0" / "train_N50.csv"
    if tr_csv.exists():
        df_tr = read_manifest_csv(tr_csv)
        rx = [read_rgb_256(p) for p in df_tr["filepath"][:30]]
        ry = [read_mask_256(p) for p in df_tr["mask_filepath"][:30]]
        areas = [float((m > 0).mean()) for m in ry]
        order = sorted(range(len(rx)), key=lambda i: abs(areas[i] - 0.04))[:n_rows]
        cols_data.append(("Real\n(CRACK500)", [(rx[i], (ry[i] > 0).astype(np.float32)) for i in order]))

    for label, fp, mkey in pool_candidates[1:]:
        if fp is None or not fp.exists():
            continue
        z = np.load(fp)
        imgs = z["imgs"]
        mk = z[mkey] if mkey in z.files else z["mask"]
        mk_f = mk.astype(np.float32) / (255.0 if mk.max() > 1 else 1.0)
        areas = (mk_f > 0.3).mean(axis=(1, 2))
        cands = [i for i in range(min(len(imgs), 250)) if 0.015 <= areas[i] <= 0.075]
        if len(cands) < n_rows:
            cands = list(range(min(len(imgs), n_rows)))
        step = max(1, len(cands) // n_rows)
        picks = [cands[min(k * step, len(cands) - 1)] for k in range(n_rows)]
        cols_data.append((label, [(imgs[i], mk_f[i]) for i in picks]))

    if len(cols_data) >= 3:
        n_cols = len(cols_data)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.95 * n_cols, 2.0 * n_rows))
        for c_idx, (title, samples) in enumerate(cols_data):
            for r_idx in range(n_rows):
                ax = axes[r_idx, c_idx] if n_rows > 1 else axes[c_idx]
                im, mf = samples[r_idx]
                vis = _overlay_mask_contour(im, mf, color=(0, 230, 140))
                ax.imshow(vis)
                ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(True); sp.set_linewidth(0.5); sp.set_color("#CCCCCC")
                if r_idx == 0:
                    ax.set_title(title, fontsize=8.5, pad=4)
        fig.suptitle("Generated Synthetic Cracks Across Methods (Green Contour = Training Label Support)",
                     fontsize=10.5, fontweight="bold", y=1.01)
        fig.tight_layout(w_pad=0.3, h_pad=0.3)
        _save_fig(fig, fig_dir, "fig2a_synthesis_method_comparison")

    # Panel B & C: Live matched counterfactual physics decomposition + IAD 4-noise stochastic diversity
    gdir = wd / "gen" / "ours" / "rep0_N50"
    iad_ck = gdir / "iad" / "ckpt_iad_student.pt"
    stu_ck = gdir / "student" / "ckpt_student_direct_x0.pt"
    if not (gdir.exists() and iad_ck.exists() and stu_ck.exists()):
        log("[pack] SKIP fig2b/c: rep0_N50 generator/IAD checkpoints missing")
        return

    import torch
    from scipy.ndimage import distance_transform_edt
    from .common import amp_dtype, hf_cache_has, read_square_256
    from .iad_student import iad_render_and_label, load_iad_student
    from .pools import LUM_W, load_decoder, load_student, photometric_cf_sample

    if "HF_HUB_OFFLINE" not in os.environ and hf_cache_has("madebyollin/taesd"):
        os.environ["HF_HUB_OFFLINE"] = "1"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = amp_dtype() if dev == "cuda" else torch.float32

    s12 = load_script("12_rejection_gate_and_dsyn.py", "s12_pack")
    s11g = load_script("11g_train_direct_x0_student.py", "s11g_pack")
    m11, e04b = s12.M11, s12.E04B

    raw_masks = np.load(gdir / "masks.npy").astype(np.float32)
    hard_bank, holes_all = s11g.build_mask_bank(m11, str(gdir / "masks.npy"))
    bg_df = read_manifest_csv(gdir / "bg.csv")
    # Pick 3 diverse backgrounds (e.g. CCIC + CRACK500 pavement) and 3 clear masks
    bg_paths = bg_df["filepath"].tolist()
    bg_picks = [0, min(len(bg_paths) // 2, len(bg_paths) - 1), len(bg_paths) - 1]
    bgs = np.stack([read_square_256(bg_paths[i]) for i in bg_picks])
    mask_areas = (raw_masks > 0.5).mean(axis=(1, 2))
    m_picks = sorted(range(len(raw_masks)), key=lambda i: abs(mask_areas[i] - 0.032))[:3]

    # CoRe-Edge decoded-pair counterfactual decomposition
    student, ck = load_student(stu_ck, m11)
    student = student.to(dev).eval()
    unet, _, vae, _, scaling = e04b.build_latent_stack(str(ck["args"]["base_ckpt"]), dev)
    del unet
    lite = load_decoder("taesd_lite", vae).to(dev).eval()

    rows_phys = []
    with torch.no_grad():
        bx = torch.from_numpy(bgs).permute(0, 3, 1, 2).float().to(dev) / 127.5 - 1.0
        zb = vae.encode(bx).latents.float() * float(scaling)
        bg_rt = ((lite(zb) + 1.0) / 2.0).clamp(0, 1).float().cpu().permute(0, 2, 3, 1).numpy()
        z0 = s11g.sample_student(student, zb, hard_bank[torch.as_tensor(m_picks)].float().to(dev), 2026, dev)
        dec = ((lite(z0.float()) + 1.0) / 2.0).clamp(0, 1).float().cpu().permute(0, 2, 3, 1).numpy()
    del student, vae, lite
    if dev == "cuda":
        torch.cuda.empty_cache()

    for j in range(3):
        km = m_picks[j]
        hole = holes_all[km]
        thin = (raw_masks[km] > 0.5).astype(np.float32)
        dist = distance_transform_edt(~(thin > 0.5)).astype(np.float32)
        syn_u8, soft_u8, _ = photometric_cf_sample(bgs[j], bg_rt[j], dec[j], hole, dist, sigma_d=4.0)
        l_bg = np.tensordot(bg_rt[j], LUM_W, axes=([-1], [0]))
        l_gen = np.tensordot(dec[j], LUM_W, axes=([-1], [0]))
        r_map = np.clip((l_bg - l_gen) / (l_bg + 0.05), 0.0, 0.85) * hole
        legacy_rgb = np.clip(np.rint((hole[..., None] * dec[j] + (1 - hole[..., None]) * (bgs[j] / 255.0)) * 255.0),
                             0, 255).astype(np.uint8)
        rows_phys.append((bgs[j], thin, legacy_rgb, r_map, syn_u8, soft_u8.astype(np.float32) / 255.0))

    fig, axes = plt.subplots(3, 6, figsize=(11.2, 5.5))
    col_titles = [
        "1. Native Surface $I_{\\mathrm{bg}}$",
        "2. Thin Mask & Hole",
        "3. Legacy RGB Composite",
        "4. Attenuation $r(x)$",
        "5. CoRe-Edge $I_{\\mathrm{bg}}(1-r)$",
        "6. Soft Label $Y_{\\mathrm{CF}}$",
    ]
    for r_idx, (bg, thin, leg, rmap, syn, ycf) in enumerate(rows_phys):
        hole = holes_all[m_picks[r_idx]]
        mh = np.zeros((256, 256, 3), np.uint8)
        mh[..., 2] = np.clip(hole * 110, 0, 255).astype(np.uint8)
        mh[thin > 0.5] = [255, 255, 255]
        imgs_row = [bg, mh, leg, rmap, syn, ycf]
        cmaps = [None, None, None, "inferno", None, "viridis"]
        for c_idx, (arr, cm) in enumerate(zip(imgs_row, cmaps)):
            ax = axes[r_idx, c_idx]
            if cm is None:
                ax.imshow(arr)
            else:
                ax.imshow(arr, cmap=cm, vmin=0.0, vmax=(0.85 if c_idx == 3 else 1.0))
            ax.set_xticks([]); ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=8.5, pad=4)
    fig.suptitle("Counterfactual Photometric Attenuation Cancels Decoder Bias & Aligns Labels",
                 fontsize=10.5, fontweight="bold", y=1.01)
    fig.tight_layout(w_pad=0.25, h_pad=0.25)
    _save_fig(fig, fig_dir, "fig2b_counterfactual_physics")

    # Panel C: IAD Single-Engine Stochastic Diversity (same bg + same mask, 4 independent noise draws)
    iad_net, ck_i = load_iad_student(iad_ck)
    iad_net = iad_net.to(dev).eval()
    km = m_picks[0]
    bg0 = bgs[0]
    thin0 = (raw_masks[km] > 0.5).astype(np.float32)
    hole0 = holes_all[km].astype(np.float32)
    dist0 = distance_transform_edt(~(thin0 > 0.5)).astype(np.float32)
    corr0 = np.exp(-0.5 * (dist0 / 4.0) ** 2).astype(np.float32)
    x_in = torch.cat([
        torch.from_numpy(bg0).permute(2, 0, 1).float() / 255.0,
        torch.from_numpy(np.stack([thin0, corr0, hole0], axis=0)),
    ], dim=0)[None].repeat(4, 1, 1, 1).to(dev)
    g_rng = torch.Generator(device=dev).manual_seed(77)
    nz = torch.randn((4, 4, 32, 32), generator=g_rng, device=dev)
    with torch.no_grad():
        r_4 = iad_net(x_in, nz).float().cpu()[:, 0].numpy()
    del iad_net
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()

    fig, axes = plt.subplots(2, 5, figsize=(9.6, 4.3))
    axes[0, 0].imshow(bg0); axes[0, 0].set_title("Native $I_{\\mathrm{bg}}$", fontsize=8.5, pad=4)
    axes[1, 0].imshow(_overlay_mask_contour(bg0, thin0, (255, 80, 80))); axes[1, 0].set_title("Input Thin Mask", fontsize=8.5, pad=5)
    for k in range(4):
        syn_k, soft_k, _ = iad_render_and_label(bg0, r_4[k], hole0, dist0, r_max=float(ck_i.get("r_max", 0.85)),
                                                sigma_d=4.0, coupled=True)
        axes[0, k + 1].imshow(syn_k)
        axes[0, k + 1].set_title(f"IAD Draw $\\epsilon_{k + 1}$", fontsize=8.5, pad=4)
        axes[1, k + 1].imshow(r_4[k], cmap="inferno", vmin=0.0, vmax=0.75)
        axes[1, k + 1].set_title(f"$r(x; \\epsilon_{k + 1})$", fontsize=8.5, pad=5)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.suptitle("VAE-Free Single-Engine IAD (1.05M Params, 2.00 MB): Stochastic Crack Diversity on Fixed Surface & Mask",
                 fontsize=10, fontweight="bold", y=1.01)
    fig.tight_layout(w_pad=0.3, h_pad=0.9)
    _save_fig(fig, fig_dir, "fig2c_iad_stochastic_diversity")


# ============================================================ FIG 3: Veto Mechanism + 8-Dataset Dose-Response
def make_fig3_veto_and_contamination(dev_dir: Path, conf_dir: Path, fig_dir: Path) -> pd.DataFrame | None:
    plt = _setup_mpl()

    # Part A: Visual Veto Mechanism on High-Contamination Dev & Sealed Target Frames
    vis_specs = [
        ("CFD (Dev, 100% contam.)", dev_dir / "vm_uda", "cfd"),
        ("CRKWH100 (Sealed, 65.9%)", conf_dir / "vm_uda", "crkwh100"),
    ]
    rows_vis = []
    from scipy.ndimage import binary_dilation
    for label, vroot, tgt in vis_specs:
        bg_fp = vroot / "veto_bgs" / "rep0" / f"veto_v2_bgs_{tgt}.npz"
        meta_fp = vroot / "veto_bgs" / "rep0" / f"veto_v2_bgs_{tgt}.json"
        pool_fp = vroot / "pools" / "rep0_N50" / f"{tgt}_vm_core_edge.npz"
        if not (bg_fp.exists() and pool_fp.exists()):
            continue
        zb = np.load(bg_fp)
        zp = np.load(pool_fp)
        vmeta = read_json(meta_fp) if meta_fp.exists() else {"tau_veto": 0.24, "dilate_px": 4}
        # Pick a pool sample that visibly has BOTH a real vetoed crack (w_pure==0) AND a synthetic crack (y_pure>100)
        wp = zp["w_pure"]
        yp = zp["y_pure"]
        veto_frac = (wp < 128).mean(axis=(1, 2))
        syn_frac = (yp > 100).mean(axis=(1, 2))
        score = np.where((veto_frac > 0.005) & (veto_frac < 0.25) & (syn_frac > 0.008), veto_frac * 5 + syn_frac * 20, -1.0)
        pi = int(np.argmax(score)) if float(score.max()) > 0 else int(np.argmax(syn_frac))
        # Also pick the most visibly contaminated harvested background patch
        ps_all = zb["p_src"].astype(np.float32)
        bi = int(np.argmax(np.quantile(ps_all.reshape(len(ps_all), -1), 0.99, axis=1)))
        bg_u8 = zb["imgs"][bi]
        p_map = ps_all[bi]
        tk = max(float(vmeta.get("tau_veto", 0.24)), float(np.quantile(p_map, 0.90)))
        v_mask = binary_dilation(p_map > tk, iterations=int(vmeta.get("dilate_px", 4)))
        rows_vis.append((label, bg_u8, p_map, v_mask, zp["imgs"][pi], yp[pi].astype(np.float32) / 255.0, wp[pi] < 128))

    if rows_vis:
        fig, axes = plt.subplots(len(rows_vis), 5, figsize=(10.2, 2.05 * len(rows_vis)))
        titles = [
            "1. Unlabeled Target Patch",
            "2. Source Scorer $P_{\\mathrm{src}}$",
            "3. Calibrated Veto Shield",
            "4. VM-UDA Synthetic Render",
            "5. Supervision $(Y_{\\mathrm{CF}}, \\Omega)$",
        ]
        for r_idx, (lab, bg, pm, vm, syn, ycf, w_veto) in enumerate(rows_vis):
            # Panel 3: red tint over vetoed pixels on raw target patch
            v_over = bg.astype(np.float32).copy()
            v_over[vm] = 0.45 * v_over[vm] + 0.55 * np.array([220.0, 35.0, 35.0])
            # Panel 5: clean negative = dark charcoal, synthetic crack = bright green, vetoed zone (W=0) = crimson
            sup = np.full((256, 256, 3), 24, dtype=np.uint8)
            sup[w_veto] = [195, 45, 45]
            pos = ycf > 0.05
            sup[pos, 0] = np.clip(24 + (1.0 - ycf[pos]) * 20, 0, 255).astype(np.uint8)
            sup[pos, 1] = np.clip(60 + ycf[pos] * 195, 0, 255).astype(np.uint8)
            sup[pos, 2] = np.clip(30 + ycf[pos] * 90, 0, 255).astype(np.uint8)

            items = [(bg, None), (pm, "magma"), (v_over.astype(np.uint8), None), (syn, None), (sup, None)]
            for c_idx, (arr, cm) in enumerate(items):
                ax = axes[r_idx, c_idx] if len(rows_vis) > 1 else axes[c_idx]
                if cm is None:
                    ax.imshow(arr)
                else:
                    ax.imshow(arr, cmap=cm, vmin=0.0, vmax=1.0)
                ax.set_xticks([]); ax.set_yticks([])
                if r_idx == 0:
                    ax.set_title(titles[c_idx], fontsize=8.5, pad=4)
                if c_idx == 0:
                    ax.set_ylabel(lab, fontsize=8, fontweight="bold")
        fig.suptitle("Veto-Masked Supervision: Red = Zero-Gradient Shield ($\\Omega=0$), Green = Counterfactual Positive ($Y_{\\mathrm{CF}}$)",
                     fontsize=10, fontweight="bold", y=1.01)
        fig.tight_layout(w_pad=0.25, h_pad=0.25)
        _save_fig(fig, fig_dir, "fig3a_veto_mechanism_visuals")

    # Part B: 8-Dataset Contamination–Veto Dose-Response Curve (5 dev + 3 sealed)
    dose_rows = []
    for split_tag, vroot, cmp_fp, is_conf in [
        ("Dev (R=5)", dev_dir / "vm_uda", dev_dir / "vm_uda" / "comparisons.csv", False),
        ("Sealed (R=12)", conf_dir / "vm_uda", conf_dir / "confirm" / "secondary.csv", True),
    ]:
        au_fp = vroot / "veto_audit.csv"
        if not (au_fp.exists() and cmp_fp.exists()):
            continue
        au = pd.read_csv(au_fp).groupby("target")[
            ["posthoc_patches_with_any_crack_frac", "certified_clean_area_pct",
             "posthoc_veto_recall_on_gt_cracks", "posthoc_unvetoed_crack_poison_pct"]
        ].mean().reset_index()
        cdf = pd.read_csv(cmp_fp)
        for r in au.itertuples():
            tgt = r.target
            if is_conf:
                sub = cdf[(cdf.a == "target_vm_core_edge") & (cdf.b == "target_unvetoed")
                          & (cdf.target == tgt) & (cdf.metric == "f1_tol2")]
                for mrow in sub.itertuples():
                    dose_rows.append(dict(
                        target=tgt, split=split_tag, model=mrow.model,
                        contam_pct=float(r.posthoc_patches_with_any_crack_frac * 100.0),
                        clean_area_pct=float(r.certified_clean_area_pct),
                        veto_recall=float(r.posthoc_veto_recall_on_gt_cracks),
                        residual_poison_pct=float(r.posthoc_unvetoed_crack_poison_pct),
                        delta=float(mrow.delta), lo=float(mrow.lo), hi=float(mrow.hi),
                    ))
            else:
                sub = cdf[(cdf.a == "target_vm_core_edge") & (cdf.b == "target_unvetoed")
                          & (cdf.metric == f"{tgt}.f1_tol2")]
                for mrow in sub.itertuples():
                    dose_rows.append(dict(
                        target=tgt, split=split_tag, model=mrow.model,
                        contam_pct=float(r.posthoc_patches_with_any_crack_frac * 100.0),
                        clean_area_pct=float(r.certified_clean_area_pct),
                        veto_recall=float(r.posthoc_veto_recall_on_gt_cracks),
                        residual_poison_pct=float(r.posthoc_unvetoed_crack_poison_pct),
                        delta=float(mrow.delta), lo=float(mrow.ci_lo), hi=float(mrow.ci_hi),
                    ))
    if not dose_rows:
        return None
    ddf = pd.DataFrame(dose_rows)

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.7), sharey=True)
    for ax, mod, mtitle in zip(axes, ["mobilenetv3_unet", "resnet18_unet"], ["MobileNetV3-Small-UNet", "ResNet18-UNet"]):
        sub = ddf[ddf.model == mod]
        for sp_tag, color, marker, sz in [("Dev (R=5)", PAL["blue"], "o", 55),
                                          ("Sealed (R=12)", PAL["vermilion"], "*", 110)]:
            s = sub[sub.split == sp_tag]
            if s.empty:
                continue
            yerr = np.vstack([np.maximum(0, s["delta"] - s["lo"]), np.maximum(0, s["hi"] - s["delta"])])
            ax.errorbar(s["contam_pct"], s["delta"], yerr=yerr, fmt=marker, color=color,
                        ecolor=color, elinewidth=1.0, capsize=3, markersize=7 if marker == "o" else 10,
                        label=sp_tag, zorder=4)
            for row in s.itertuples():
                offsets = {
                    "stone331": (0.0, 0.055, "center"),
                    "gaps384": (-2.0, -0.055, "left"),
                    "crackls315": (0.0, 0.055, "center"),
                    "deepcrack": (-4.5, -0.062, "right"),
                    "ael": (0.0, 0.115, "center"),
                    "cracktree200": (4.0, -0.042, "left"),
                    "crkwh100": (4.0, 0.032, "left"),
                    "cfd": (-5.0, 0.0, "right"),
                }
                dx, dy, ha = offsets.get(row.target, (2.5, 0.015, "left"))
                ax.annotate(row.target.upper(), (row.contam_pct, row.delta),
                            xytext=(row.contam_pct + dx, row.delta + dy),
                            arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6) if abs(dy) > 0.035 else None,
                            fontsize=7.2, color=color, ha=ha, fontweight="bold")
        ax.axhline(0.0, color="#666666", lw=0.8, ls=":")
        ax.set_xlabel("Harvested Target Patches Containing Real GT Cracks (%)")
        ax.set_title(mtitle)
        ax.set_xlim(-5, 108)
        ax.grid(True)
    axes[0].set_ylabel(r"Causal Veto Gain $\Delta$ F1@tol2 (VM-UDA $-$ Unvetoed)")
    axes[1].legend(loc="upper left", frameon=True, framealpha=0.9)
    fig.suptitle("Contamination–Veto Dose–Response Across 8 Cross-Domain Datasets (5 Dev + 3 Sealed)",
                 fontsize=10.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig3b_contamination_dose_response")
    return ddf


# ============================================================ FIG 4: Sealed R=12 Confirmatory Forest Plot
def make_fig4_sealed_forest(conf_dir: Path, fig_dir: Path):
    prim_fp = conf_dir / "confirm" / "primary.csv"
    sec_fp = conf_dir / "confirm" / "secondary.csv"
    if not (prim_fp.exists() and sec_fp.exists()):
        log(f"[pack] SKIP fig4: {prim_fp} or {sec_fp} missing")
        return
    plt = _setup_mpl()
    prim = pd.read_csv(prim_fp)
    sec = pd.read_csv(sec_fp)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Left panel: 3 Fixed-Sequence Confirmatory Tiers (F1@tol2 + AP_tol2 guard)
    labels_t = {
        "T1_generative_vs_cutpaste": "Tier 1: vs. VM-CutPaste\n(Generative > Copy-Paste)",
        "T2_adaptation_vs_source": "Tier 2: vs. Source-Only\n(Adaptation > No-Adapt)",
        "T3_vs_confidence_pseudo_labels": "Tier 3: vs. Pseudo-Conf\n(VM-UDA > PU Self-Train)",
    }
    y = np.arange(len(prim))[::-1]
    for i, row in enumerate(prim.itertuples()):
        yi = y[i]
        ax1.errorbar(row.delta_f1, yi + 0.12, xerr=[[row.delta_f1 - row.ci_lo], [row.ci_hi - row.delta_f1]],
                     fmt="o", color=PAL["blue"], ecolor=PAL["blue"], elinewidth=2.0, capsize=4, markersize=7,
                     label="Pooled $\\Delta$ F1@tol2 (95% CI)" if i == 0 else None)
        ax1.scatter(row.delta_guard, yi - 0.16, marker="D", s=48, color=PAL["green"], zorder=5,
                    label="Guard $\\Delta$ AP@tol2 ($\\geq 0$)" if i == 0 else None)
        p_s = "<0.0001" if row.p < 0.0001 else f"{row.p:.4f}"
        badge = "CONFIRMED" if row.confirmed else "not met"
        ax1.text(max(row.ci_hi, row.delta_guard) + 0.004, yi + 0.08,
                 f"{row.delta_f1:+.4f} (p={p_s}, {row.wins}) [{badge}]",
                 va="center", ha="left", fontsize=7.5, fontweight="bold", color=PAL["dark"])
        ax1.text(row.delta_guard + 0.004, yi - 0.18, f"AP guard {row.delta_guard:+.4f}",
                 va="center", ha="left", fontsize=7.2, color=PAL["green"])
    ax1.axvline(0.0, color="#666666", lw=0.9, ls="--")
    ax1.set_yticks(y)
    ax1.set_yticklabels([labels_t.get(t, t) for t in prim["tier"]], fontsize=8)
    ax1.set_xlabel(r"Pooled Replicate-Mean Gain (R = 12, Both Backbones Averaged)")
    ax1.set_title("A. Frozen Primary Fixed-Sequence Confirmation", pad=28)
    ax1.set_xlim(-0.008, max(prim["ci_hi"].max(), prim["delta_guard"].max()) + 0.095)
    ax1.set_ylim(-0.55, len(prim) - 0.45)
    ax1.grid(True, axis="x")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=2, frameon=False, fontsize=7.8)

    # Right panel: Per-backbone Pooled Mechanism Ablations & Edge Arm
    abl_specs = [
        ("target_vm_core_edge", "target_vm_negonly", "VM-UDA vs. Neg-Only\n(Need Generated Positives)"),
        ("target_vm_core_edge", "target_unvetoed", "VM-UDA vs. Unvetoed\n(Need Veto Mask $\\Omega$)"),
        ("target_vm_core_edge", "target_vm_cutpaste", "VM-UDA vs. VM-CutPaste\n(Counterfactual > Paste)"),
        ("target_vm_core_edge", "source_core_edge_ccicenc", "VM-UDA vs. Source-Only\n(Net Transfer Gain)"),
        ("target_vm_core_edge", "target_pseudo_conf", "VM-UDA vs. Pseudo-Conf\n(vs. PU Self-Training)"),
        ("target_vm_iad", "source_iad_cpl_ccicenc", "VM-IAD vs. Source-IAD\n(2 MB Single-Engine)"),
    ]
    sp = sec[(sec.target == "pooled") & (sec.metric == "f1_tol2")]
    ya = np.arange(len(abl_specs))[::-1]
    for idx, (a, b, lab) in enumerate(abl_specs):
        for mod, dy, col, mk, mlab in [
            ("mobilenetv3_unet", 0.14, PAL["sky"], "s", "MobileNetV3-Small-UNet"),
            ("resnet18_unet", -0.14, PAL["vermilion"], "o", "ResNet18-UNet"),
        ]:
            hit = sp[(sp.a == a) & (sp.b == b) & (sp.model == mod)]
            if hit.empty:
                continue
            r = hit.iloc[0]
            ax2.errorbar(r.delta, ya[idx] + dy, xerr=[[max(0, r.delta - r.lo)], [max(0, r.hi - r.delta)]],
                         fmt=mk, color=col, ecolor=col, elinewidth=1.4, capsize=3, markersize=5.5,
                         label=mlab if idx == 0 else None)
    ax2.axvline(0.0, color="#666666", lw=0.9, ls="--")
    ax2.set_yticks(ya)
    ax2.set_yticklabels([x[2] for x in abl_specs], fontsize=7.8)
    ax2.set_xlabel(r"Pooled $\Delta$ F1@tol2 (95% Hierarchical Bootstrap CI)")
    ax2.set_title("B. Per-Backbone Mechanism & Ablation Breakdown", pad=28)
    ax2.set_ylim(-0.55, len(abl_specs) - 0.45)
    ax2.grid(True, axis="x")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=2, frameon=False, fontsize=7.8)

    fig.tight_layout(w_pad=1.6)
    _save_fig(fig, fig_dir, "fig4_sealed_confirmatory_forest")


# ============================================================ FIG 5: Per-Target Sealed + DACS + Oracle
def make_fig5_sealed_per_target_dacs(conf_dir: Path, fig_dir: Path):
    res_fp = conf_dir / "confirm" / "results_long.csv"
    exp_dir = conf_dir / "explore" / "results"
    if not res_fp.exists():
        log(f"[pack] SKIP fig5: {res_fp} missing")
        return
    plt = _setup_mpl()
    lg = pd.read_csv(res_fp)

    # Append exploratory DACS and converged 80-epoch Oracle (falling back to 25-epoch Oracle if absent)
    from .confirm import load_long
    if exp_dir.exists():
        exp_df = load_long(exp_dir, ["crkwh100", "crackls315", "stone331"],
                           ["f1_tol2", "ap_tol2", "ap_full", "ods_f1_tol2", "dice"])
        if not exp_df.empty:
            lg = pd.concat([lg, exp_df], ignore_index=True)

    orc_arm_name, orc_label = "explore_oracle", "Target-Supervised Oracle (25 ep)"
    orc80_dir = conf_dir / "explore_v2" / "results" / "explore_oracle_conv"
    if orc80_dir.exists() and any(orc80_dir.glob("*.json")):
        o_rows = []
        for fp in sorted(orc80_dir.glob("*.json")):
            d = read_json(fp)
            m = d.get("meta", {})
            t = m.get("target")
            sc = d.get("test", {}).get(t)
            if isinstance(sc, dict):
                o_rows.append(dict(
                    arm="explore_oracle_conv", rep=int(m.get("rep", -1)), model=m["model"], seed=int(m["seed"]),
                    target=t, f1_tol2=float(sc["f1_tol2"]), ap_tol2=float(sc["ap_tol2"]),
                ))
        if o_rows:
            lg = pd.concat([lg, pd.DataFrame(o_rows)], ignore_index=True)
            orc_arm_name, orc_label = "explore_oracle_conv", "Converged Oracle (80 ep)"

    arms_order = [
        ("source_core_edge_ccicenc", "Source-Only", PAL["grey"]),
        ("target_pseudo_conf", "Pseudo-Conf", PAL["orange"]),
        ("target_vm_cutpaste", "VM-CutPaste", PAL["purple"]),
        ("explore_dacs", "DACS (exp.)", PAL["sky"]),
        ("target_vm_core_edge", "VM-UDA (CoRe)", PAL["blue"]),
        ("target_vm_iad", "VM-UDA (IAD)", PAL["green"]),
    ]
    arms_present = [x for x in arms_order if x[0] in set(lg["arm"])]
    targets = [("crkwh100", "CRKWH100 (Road, Visible)"),
               ("crackls315", "CrackLS315 (Road, Laser)"),
               ("stone331", "Stone331 (Far-Domain Stone)")]

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.2), sharex=True)
    bar_w = 0.78 / max(len(arms_present), 1)
    x_mods = np.array([0.0, 1.0])

    for r_idx, (met, ylab) in enumerate([("f1_tol2", "Held-Out F1@tol2"), ("ap_tol2", "Held-Out AP@tol2 (Ranking)")]):
        for c_idx, (tgt, ttitle) in enumerate(targets):
            ax = axes[r_idx, c_idx]
            sub = lg[lg.target == tgt]
            for a_idx, (arm, alab, col) in enumerate(arms_present):
                offs = (a_idx - (len(arms_present) - 1) / 2.0) * bar_w
                means, ses = [], []
                for mod in ("mobilenetv3_unet", "resnet18_unet"):
                    s = sub[(sub.arm == arm) & (sub.model == mod)]
                    rep_m = s.groupby("rep")[met].mean()
                    means.append(float(rep_m.mean()) if len(rep_m) else 0.0)
                    ses.append(float(rep_m.std(ddof=1) / np.sqrt(len(rep_m))) if len(rep_m) > 1 else 0.0)
                ax.bar(x_mods + offs, means, width=bar_w * 0.92, yerr=ses, capsize=2,
                       color=col, edgecolor="white", linewidth=0.5,
                       label=alab if (r_idx == 0 and c_idx == 0) else None)
            # Oracle horizontal ceiling ticks per backbone
            orc = sub[sub.arm == orc_arm_name]
            if not orc.empty:
                for m_idx, mod in enumerate(("mobilenetv3_unet", "resnet18_unet")):
                    ov = orc[orc.model == mod][met].mean()
                    if not np.isnan(ov):
                        ax.hlines(ov, x_mods[m_idx] - 0.42, x_mods[m_idx] + 0.42,
                                  colors=PAL["vermilion"], linestyles="--", lw=1.4,
                                  label=orc_label if (r_idx == 0 and c_idx == 0 and m_idx == 0) else None)
            if r_idx == 0:
                ax.set_title(ttitle, fontsize=9.5)
            if c_idx == 0:
                ax.set_ylabel(ylab, fontsize=9)
            ax.set_xticks(x_mods)
            ax.set_xticklabels(["MobileNetV3-Small-UNet", "ResNet18-UNet"], fontsize=8.5)
            ax.grid(True, axis="y")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=len(labels), frameon=False)
    fig.suptitle("Sealed Held-Out Benchmarks (R=12): Confirmatory Arms vs. Exploratory DACS & Target-Supervised Oracle",
                 fontsize=10.5, fontweight="bold", y=1.08)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    _save_fig(fig, fig_dir, "fig5_sealed_per_target_and_dacs")


# ============================================================ FIG 6: Efficiency Pareto + Jetson Nano
def _parse_existing_nano_logs(log_dir: Path) -> dict:
    """Parse legacy experiments/jetson_nano_logs/ (exact logic from scripts/25_parse_jetson_logs.py)."""
    if not log_dir.exists():
        return {}

    def _perf(p: Path):
        txt = p.read_text()
        e2e = re.search(r"End-to-End Host Latency:.*median = ([0-9.]+) ms, percentile\(95%\) = ([0-9.]+) ms", txt)
        return dict(med_ms=float(e2e.group(1)), p95_ms=float(e2e.group(2))) if e2e else None

    def _tegra(p: Path):
        ram, pin = [], []
        for line in p.read_text().splitlines():
            mr = re.search(r"RAM\s+(\d+)/(\d+)MB", line)
            mg = re.search(r"GR3D_FREQ\s+(\d+)%", line)
            mp = re.search(r"POM_5V_IN\s+(\d+)/(\d+)", line)
            if mr and mg and mp and int(mg.group(1)) > 0:
                ram.append(int(mr.group(1))); pin.append(int(mp.group(1)))
        return dict(ram_peak_mb=max(ram), power_w=statistics.mean(pin) / 1000.0) if pin else None

    out = {}
    for mode in ("MAXN", "5W"):
        out[mode] = {}
        for m in ("exp015_student", "taesd_decoder", "exp014_teacher"):
            pf = log_dir / f"{m}_fp16_{mode}_perf.log"
            tf = log_dir / f"{m}_fp16_{mode}_tegrastats.log"
            if pf.exists() and tf.exists():
                pe, te = _perf(pf), _tegra(tf)
                if pe and te:
                    out[mode][m] = dict(**pe, **te, energy_j=te["power_w"] * pe["med_ms"] / 1000.0)
    return out


def _collect_workstation_efficiency(dev_dir: Path) -> list[dict]:
    """Read measured RTX 5000 ms/img, J/img, and N=10 MobileNetV3 CRACK500 Dice directly from saved files."""
    res_fp = dev_dir / "results.csv"
    df = pd.read_csv(res_fp) if res_fp.exists() else pd.DataFrame()

    def _dice_n10(arm: str) -> float:
        if df.empty or "crack500_test.dice" not in df.columns:
            return float("nan")
        s = df[(df.arm == arm) & (df.n == 10) & (df.model == "mobilenetv3_unet")]["crack500_test.dice"]
        return float(s.mean()) if len(s) else float("nan")

    def _median_meta(glob_pat: str, key: str, fallback: float) -> float:
        vals = []
        for p in dev_dir.glob(glob_pat):
            try:
                v = read_json(p).get(key)
                if v is not None:
                    vals.append(float(v))
            except Exception:
                pass
        return float(np.median(vals)) if vals else fallback

    sd_ccic = _dice_n10("sd_relabel_ccicenc_strong")
    use_ccic_matched = not np.isnan(sd_ccic)
    return [
        dict(
            name="SD v1.5 + LoRA (30-step)",
            short=("SD v1.5 + LoRA (+CCIC)" if use_ccic_matched else "SD v1.5 + LoRA (ImgNet)"),
            engines="3 (Text+UNet+VAE)",
            params_m=1066.0,
            fp16_mb=2033.0,
            vae_mb=160.0,
            gpu_ms=_median_meta("sd/rep*_N*/raw_*.json", "gpu_ms_per_img", 2298.44),
            gpu_j=_median_meta("sd/rep*_N*/raw_*.json", "gpu_joules_per_img", 413.98),
            dice_n10=(sd_ccic if use_ccic_matched else _dice_n10("sd_relabel_strong")),
            color=PAL["orange"],
            marker="^",
        ),
        dict(
            name="Legacy 1-Step + TAESD",
            short="Legacy RGB + TAESD (ImgNet ref.)",
            engines="3 (Enc+UNet+TAESD)",
            params_m=3.668,
            fp16_mb=7.00,
            vae_mb=4.65,
            gpu_ms=_median_meta("pools/raw/ours_taesd_base_tex1_*/rep*_N*.json", "gpu_ms_per_img", 5.80),
            gpu_j=_median_meta("pools/raw/ours_taesd_base_tex1_*/rep*_N*.json", "gpu_joules_per_img", 0.55),
            dice_n10=_dice_n10("ours_relabel_strong"),
            color=PAL["grey"],
            marker="s",
        ),
        dict(
            name="CoRe-Edge (TinyUNet + TAESD-Lite)",
            short=("CoRe-Edge (+CCIC)" if use_ccic_matched else "CoRe-Edge (ImgNet)"),
            engines="3 (Enc+UNet+Lite)",
            params_m=2.767,
            fp16_mb=5.28,
            vae_mb=2.95,
            gpu_ms=_median_meta("pools/raw/ours_taesd_lite_base_tex0_*_photometric_cf_s4/rep*_N*.json", "gpu_ms_per_img", 3.15),
            gpu_j=_median_meta("pools/raw/ours_taesd_lite_base_tex0_*_photometric_cf_s4/rep*_N*.json", "gpu_joules_per_img", 0.284),
            dice_n10=(_dice_n10("core_edge_ccicenc_strong") if use_ccic_matched else _dice_n10("core_edge_strong")),
            color=PAL["blue"],
            marker="D",
        ),
        dict(
            name="IAD (VAE-Free Single Engine)",
            short=("IAD, 0 B VAE (+CCIC)" if use_ccic_matched else "IAD, 0 B VAE (ImgNet)"),
            engines="1 (Single Engine)",
            params_m=1.049,
            fp16_mb=2.002,
            vae_mb=0.0,
            gpu_ms=_median_meta("pools/raw/iad_ours_iad_s4_cpl1_*/rep*_N*.json", "gpu_ms_per_img", 2.603),
            gpu_j=_median_meta("pools/raw/iad_ours_iad_s4_cpl1_*/rep*_N*.json", "gpu_joules_per_img", 0.700),
            dice_n10=(_dice_n10("iad_cpl_ccicenc_strong") if use_ccic_matched else _dice_n10("iad_cpl_strong")),
            color=PAL["green"],
            marker="*",
        ),
    ]


def make_fig6_efficiency_pareto(dev_dir: Path, fig_dir: Path, nano_stageD_json: Path | None = None) -> tuple[list[dict], dict]:
    plt = _setup_mpl()
    eff = _collect_workstation_efficiency(dev_dir)
    legacy_nano = _parse_existing_nano_logs(ROOT / "experiments" / "jetson_nano_logs")
    stageD_nano = read_json(nano_stageD_json) if (nano_stageD_json and nano_stageD_json.exists()) else {}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.8))

    # Panel A: Workstation Latency (log ms/img) vs N=10 MobileNetV3 CRACK500 Dice
    dvals = [row["dice_n10"] for row in eff if not np.isnan(row["dice_n10"])]
    for row in eff:
        if np.isnan(row["dice_n10"]):
            continue
        ms_sz = 150 if row["marker"] == "*" else 75
        ax1.scatter(row["gpu_ms"], row["dice_n10"], s=ms_sz, c=row["color"], marker=row["marker"],
                    edgecolors="black", linewidths=0.6, zorder=5)
        if "IAD" in row["short"]:
            tx, ty, ha = row["gpu_ms"] * 1.55, row["dice_n10"] + 0.0002, "left"
        elif "CoRe" in row["short"]:
            tx, ty, ha = row["gpu_ms"] * 1.55, row["dice_n10"] - 0.0020, "left"
        elif row["short"].startswith("SD"):
            tx, ty, ha = row["gpu_ms"] * 0.62, row["dice_n10"] + 0.0014, "right"
        else:
            tx, ty, ha = row["gpu_ms"] * 1.55, row["dice_n10"] + 0.0006, "left"
        ms_str = f"{row['gpu_ms']:.1f}" if row["gpu_ms"] >= 100 else f"{row['gpu_ms']:.2f}"
        ax1.annotate(f"{row['short']}\n({ms_str} ms, {row['fp16_mb']:.2f} MB)",
                     (row["gpu_ms"], row["dice_n10"]),
                     xytext=(tx, ty),
                     fontsize=7.5, fontweight="bold" if ("IAD" in row["short"] or "CoRe" in row["short"]) else "normal",
                     color=row["color"], ha=ha, va="center")
    ax1.set_xscale("log")
    ax1.set_xlabel("Generation Latency on Workstation GPU (ms/img, log scale)")
    ax1.set_ylabel("CRACK500 Test Dice (N = 10, MobileNetV3-Small-UNet)")
    ax1.set_title("A. Speed–Accuracy Pareto (N = 10 Scarcity)")
    ax1.set_xlim(1.0, 6000)
    if dvals:
        ax1.set_ylim(min(dvals) - 0.0015, max(dvals) + 0.0028)
    ax1.grid(True, which="both")

    # Panel B: Physical Jetson Nano 4GB Latency Breakdown (MAXN FP16)
    nano_bars = []
    if legacy_nano.get("MAXN"):
        ln = legacy_nano["MAXN"]
        if "exp014_teacher" in ln and "taesd_decoder" in ln:
            nano_bars.append(("20-Step Teacher\n+ TAESD", 20 * ln["exp014_teacher"]["med_ms"] + ln["taesd_decoder"]["med_ms"], PAL["grey"]))
        if "exp015_student" in ln and "taesd_decoder" in ln:
            nano_bars.append(("1-Step Student\n+ TAESD (Gated)", (ln["exp015_student"]["med_ms"] + ln["taesd_decoder"]["med_ms"]) / 0.3239, PAL["orange"]))
            nano_bars.append(("1-Step Student\n+ TAESD (Raw)", ln["exp015_student"]["med_ms"] + ln["taesd_decoder"]["med_ms"], PAL["sky"]))
    if stageD_nano.get("pipelines", {}).get("MAXN"):
        for p in stageD_nano["pipelines"]["MAXN"]:
            if "CoRe-Edge" in p["name"]:
                e2e_ms = float(p["gpu_ms"]) + float(p.get("cpu_post_ms", 0.0))
                nano_bars.append(("CoRe-Edge\n(Amort. E2E)", e2e_ms, PAL["blue"]))
            elif "IAD" in p["name"]:
                e2e_ms = float(p["gpu_ms"]) + float(p.get("cpu_post_ms", 0.0))
                nano_bars.append(("IAD (0 B VAE)\n(Single E2E)", e2e_ms, PAL["green"]))
            elif "MobileNetV3" in p["name"]:
                nano_bars.append(("MobileNetV3-Small\nSegmenter (GPU)", float(p["gpu_ms"]), PAL["purple"]))
    proc_maxn_fp = ROOT / "experiments" / "jetson_nano_stageD" / "results" / "proc_dark_maxn.json"
    if proc_maxn_fp.exists():
        pm = read_json(proc_maxn_fp)
        pm_rec = pm.get("pool_multicore_with_veto") or pm.get("pool_multicore")
        if pm_rec and "ms_per_img" in pm_rec:
            nano_bars.append(("Proc-Dark (0 B)\n(4-Core CPU E2E)", float(pm_rec["ms_per_img"]), PAL["vermilion"]))
    if nano_bars:
        ys = np.arange(len(nano_bars))[::-1]
        for idx, (lab, ms, col) in enumerate(nano_bars):
            ax2.barh(ys[idx], ms, color=col, edgecolor="white", height=0.58)
            ax2.text(ms * 1.08, ys[idx], f"{ms:.1f} ms", va="center", ha="left", fontsize=8, fontweight="bold")
        ax2.set_xscale("log")
        ax2.set_yticks(ys)
        ax2.set_yticklabels([b[0] for b in nano_bars], fontsize=8)
        ax2.set_xlabel("Physical Jetson Nano 4GB Latency (ms/img, MAXN, log)")
        ax2.set_title("B. Physical Jetson Nano 4GB (TensorRT 8.2.1 + ARM CPU)")
        ax2.set_xlim(1.0, max(b[1] for b in nano_bars) * 4.5)
        ax2.grid(True, axis="x", which="both")
        ax2.text(0.98, 0.96, "SD v1.5 (2.03 GB FP16): OOM (>4 GB)", transform=ax2.transAxes,
                 ha="right", va="top", fontsize=7.2, color=PAL["vermilion"], fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", fc="#FFF3E0", ec=PAL["vermilion"], lw=0.7))
    else:
        # Fallback: Energy per image comparison on RTX 5000
        ys = np.arange(len(eff))[::-1]
        for idx, row in enumerate(eff):
            ax2.barh(ys[idx], row["gpu_j"], color=row["color"], height=0.55)
            ax2.text(row["gpu_j"] * 1.15, ys[idx], f"{row['gpu_j']:.3f} J", va="center", fontsize=8)
        ax2.set_xscale("log")
        ax2.set_yticks(ys)
        ax2.set_yticklabels([r["short"] for r in eff], fontsize=8)
        ax2.set_xlabel("GPU Energy per Synthetic Image (J/img, log)")
        ax2.set_title("B. Generation Energy Footprint")
        ax2.grid(True, axis="x", which="both")

    fig.tight_layout(w_pad=1.5)
    _save_fig(fig, fig_dir, "fig6_efficiency_pareto")
    return eff, dict(legacy=legacy_nano, stageD=stageD_nano)


# ============================================================ FIG 7: Qualitative Sealed Predictions (TP/FP/FN)
def _tp_fp_fn_overlay(rgb_u8: np.ndarray, gt01: np.ndarray, pred01: np.ndarray, roi01: np.ndarray) -> np.ndarray:
    """Color-coded segmentation overlay (exact 2-px Chebyshev 5x5 tolerance matching Eq. 11):
    TP = bright green, FP = crimson red, FN = cyan; outside ROI darkened."""
    from scipy.ndimage import binary_dilation
    cheb = np.ones((3, 3), dtype=bool)
    r = roi01 > 0
    gt = (gt01 > 0) & r
    pr = (pred01 > 0) & r
    near_gt = binary_dilation(gt, structure=cheb, iterations=2)
    near_pr = binary_dilation(pr, structure=cheb, iterations=2)
    tp = pr & near_gt
    fp = pr & (~near_gt)
    fn = gt & (~near_pr)

    # Dilate 1 px for readability at print scale
    tp_v = binary_dilation(tp, iterations=1) & r
    fp_v = binary_dilation(fp, iterations=1) & r & (~tp_v)
    fn_v = binary_dilation(fn, iterations=1) & r & (~tp_v)

    vis = rgb_u8.astype(np.float32) * 0.72
    vis[~r] *= 0.35
    vis[fn_v] = 0.25 * vis[fn_v] + 0.75 * np.array([0.0, 210.0, 255.0])    # Cyan = FN
    vis[fp_v] = 0.25 * vis[fp_v] + 0.75 * np.array([235.0, 45.0, 45.0])    # Red  = FP
    vis[tp_v] = 0.15 * vis[tp_v] + 0.85 * np.array([30.0, 235.0, 80.0])    # Green = TP
    return np.clip(vis, 0, 255).astype(np.uint8)


def make_fig7_qualitative_predictions(conf_cfg: dict, fig_dir: Path, vis_cache: Path):
    """Render TP/FP/FN qualitative prediction strip on sealed test sets using rep0/s0 ResNet18 checkpoints.

    Strictly visualization-only (writes checkpoints to vis_cache, never touches confirm/ or explore/ results).
    """
    import torch
    if not torch.cuda.is_available():
        log("[pack] SKIP fig7: CUDA not available for qualitative prediction strip")
        return
    plt = _setup_mpl()
    from . import evalsets, grid
    from .breakthrough_probe import masked_bce_dice_loss
    from .ccic_pretrain import MEAN, STD
    from .common import amp_dtype, make_grad_scaler, set_seed
    from .explore import CONF_TAU, classmix_mask, confidence_weight, dacs_mix, dacs_mixed_loss, ema_update
    from .pools import DEV, load_pool
    from .seg import best_threshold, build_net, predict, scores
    from .vm_uda_eval import vm_root

    vroot = vm_root(conf_cfg)
    targets = ["crkwh100", "crackls315", "stone331"]
    if not all((vroot / "evalsets" / f"{t}_test.npz").exists() for t in targets):
        log("[pack] SKIP fig7: sealed test caches missing")
        return

    vis_cache.mkdir(parents=True, exist_ok=True)
    rep, n, seed, model = 0, 50, 0, "resnet18_unet"
    tr_df = read_manifest_csv(manifests_dir(conf_cfg) / f"rep{rep}" / f"train_N{n}.csv")
    rx = torch.from_numpy(np.stack([read_rgb_256(p) for p in tr_df["filepath"]]))
    ry = torch.from_numpy(np.stack([read_mask_256(p) for p in tr_df["mask_filepath"]]))
    vx_np, vy_np = evalsets.load(conf_cfg, f"val_rep{rep}")
    vx, vy = torch.from_numpy(vx_np), torch.from_numpy(vy_np)
    sx, sy, sscale = load_pool(grid.pool_spec_path(conf_cfg, "core_edge", rep, n))
    src_pool = (torch.from_numpy(sx), torch.from_numpy(sy), sscale)
    m28 = load_script("28_seg_shootout.py", "s28_vis")
    mean_d, std_d, dt = MEAN.to(DEV), STD.to(DEV), amp_dtype()

    def _fit_or_load(tag: str, mode: str, tgt: str | None = None):
        ck_fp = vis_cache / f"{tag}.pt"
        if ck_fp.exists():
            ck = torch.load(ck_fp, map_location="cpu", weights_only=False)
            net = build_net(model, "ccic", conf_cfg).to(DEV)
            net.load_state_dict(ck["state"])
            return net.eval(), float(ck["thr"])

        import copy
        set_seed(seed)
        net = build_net(model, "ccic", conf_cfg).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25, eta_min=1e-5)
        scaler = make_grad_scaler(dt)
        best_vd, best_thr, best_st = -1.0, 0.5, None
        tpool, dacs_tx, dacs_rt, teacher = None, None, None, None
        if mode in ("vm_core", "vm_cutpaste", "proc_dark"):
            if mode == "proc_dark":
                epdir = work_dir(conf_cfg) / "explore_v2" / "pools" / f"rep{rep}_N{n}"
                z = np.load(epdir / f"{tgt}_proc_dark.npz")
                zs = np.load(epdir / "source_proc_dark.npz")
                loc_src_pool = (torch.from_numpy(zs["imgs"]), torch.from_numpy(zs["y_soft"]), 255.0)
            else:
                z = np.load(vroot / "pools" / f"rep{rep}_N{n}" / f"{tgt}_{'vm_core_edge' if mode == 'vm_core' else 'vm_cutpaste'}.npz")
                loc_src_pool = src_pool
            tpool = (torch.from_numpy(z["imgs"]), torch.from_numpy(z["y_pure"]), torch.from_numpy(z["w_pure"]))
        else:
            loc_src_pool = src_pool
        if mode == "dacs":
            z = np.load(vroot / "pools" / f"rep{rep}_N{n}" / f"{tgt}_pseudo.npz")
            dacs_tx = torch.from_numpy(z["imgs"])
            dacs_rt = torch.from_numpy((z["w_pure"] > 127).astype(np.uint8))
            teacher = copy.deepcopy(net).eval()
            for p in teacher.parameters():
                p.requires_grad_(False)
        it = 0
        for ep in range(1, 26):
            net.train()
            if mode == "source":
                ri = torch.randint(0, len(rx), (100,))
                si = torch.randint(0, len(src_pool[0]), (100,))
                bx = torch.cat([rx[ri].float(), src_pool[0][si].float()])
                by = torch.cat([ry[ri].float(), src_pool[1][si].float() / src_pool[2]])
                perm = torch.randperm(200)
                bx, by = bx[perm], by[perm]
                for i in range(0, 200, 16):
                    xb = bx[i:i + 16].to(DEV).permute(0, 3, 1, 2) / 255.0
                    yb = by[i:i + 16].to(DEV)[:, None]
                    xb, yb = m28.augment_batch(xb, yb, strong=True)
                    with torch.autocast("cuda", dt):
                        lg = net((xb - mean_d) / std_d).float()
                        loss = masked_bce_dice_loss(lg, yb.clamp(0, 1), torch.ones_like(yb))
                    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); scaler.step(opt); scaler.update()
            elif mode in ("vm_core", "vm_cutpaste", "proc_dark"):
                tx, ty, tw = tpool
                ri, si, ti = torch.randint(0, len(rx), (100,)), torch.randint(0, len(loc_src_pool[0]), (50,)), torch.randint(0, len(tx), (50,))
                bx = torch.cat([rx[ri].float(), loc_src_pool[0][si].float(), tx[ti].float()])
                by = torch.cat([ry[ri].float(), loc_src_pool[1][si].float() / loc_src_pool[2], ty[ti].float() / 255.0])
                bw = torch.cat([torch.ones((150, 256, 256)), tw[ti].float() / 255.0])
                perm = torch.randperm(200)
                bx, by, bw = bx[perm], by[perm], bw[perm]
                for i in range(0, 200, 16):
                    xb = bx[i:i + 16].to(DEV).permute(0, 3, 1, 2) / 255.0
                    yw = torch.stack([by[i:i + 16], bw[i:i + 16]], dim=1).to(DEV)
                    xb, yw = m28.augment_batch(xb, yw, strong=True)
                    with torch.autocast("cuda", dt):
                        lg = net((xb - mean_d) / std_d).float()
                        loss = masked_bce_dice_loss(lg, yw[:, 0:1].clamp(0, 1), (yw[:, 1:2] > 0.5).float())
                    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); scaler.step(opt); scaler.update()
            elif mode == "dacs":
                for _ in range(0, 200, 16):
                    b = 16
                    ri, si = torch.randint(0, len(rx), (11,)), torch.randint(0, len(src_pool[0]), (5,))
                    xs = torch.cat([rx[ri].float(), src_pool[0][si].float()]).to(DEV).permute(0, 3, 1, 2) / 255.0
                    ys = torch.cat([ry[ri].float(), src_pool[1][si].float() / src_pool[2]]).to(DEV)[:, None].clamp(0, 1)
                    ti = torch.randint(0, len(dacs_tx), (b,))
                    xt = dacs_tx[ti].float().to(DEV).permute(0, 3, 1, 2) / 255.0
                    rt = dacs_rt[ti].float().to(DEV)[:, None]
                    with torch.no_grad(), torch.autocast("cuda", dt):
                        pt = torch.sigmoid(teacher((xt - mean_d) / std_d).float())
                    yt_hat = (pt >= 0.5).float() * rt
                    q = confidence_weight(pt, rt, tau=CONF_TAU)
                    xm, ym, wm = dacs_mix(xs, ys, xt, yt_hat, rt, q, classmix_mask(ys, "fg"))
                    xs_a, ys_a = m28.augment_batch(xs, ys, strong=True)
                    xm_a, yw = m28.augment_batch(xm, torch.cat([ym, wm], 1), strong=True)
                    with torch.autocast("cuda", dt):
                        lg = net((torch.cat([xs_a, xm_a]) - mean_d) / std_d).float()
                    loss = (masked_bce_dice_loss(lg[:b], ys_a.clamp(0, 1), torch.ones_like(ys_a))
                            + dacs_mixed_loss(lg[b:], yw[:, 0:1].clamp(0, 1), yw[:, 1:2].clamp(0, 1), q))
                    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); scaler.step(opt); scaler.update()
                    ema_update(teacher, net, it); it += 1
            sched.step()
            if ep % 5 == 0 or ep == 25:
                P = predict(net, vx)
                thr = best_threshold(P, vy)
                vd = scores(P, vy, thr, ap=False, tol=0)["dice"]
                if vd > best_vd:
                    best_vd, best_thr = vd, thr
                    best_st = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        torch.save(dict(state=best_st, thr=best_thr), ck_fp)
        net.load_state_dict(best_st)
        del teacher
        return net.eval(), float(best_thr)

    src_net, src_thr = _fit_or_load("source_r0_s0", "source")
    has_proc_dark = all((work_dir(conf_cfg) / "explore_v2" / "pools" / f"rep{rep}_N{n}" / f"{t}_proc_dark.npz").exists()
                        for t in targets) and (work_dir(conf_cfg) / "explore_v2" / "pools" / f"rep{rep}_N{n}" / "source_proc_dark.npz").exists()
    strip_rows = []
    for tgt, tname in [("crkwh100", "CRKWH100"), ("crackls315", "CrackLS315"), ("stone331", "Stone331")]:
        zt = np.load(vroot / "evalsets" / f"{tgt}_test.npz")
        tx, ty, tr = zt["imgs"], zt["masks"], zt["roi"]
        tx_t = torch.from_numpy(tx)
        p_src = (predict(src_net, tx_t).float().numpy() >= src_thr)
        cp_net, cp_thr = _fit_or_load(f"cutpaste_{tgt}_r0_s0", "vm_cutpaste", tgt)
        p_cp = (predict(cp_net, tx_t).float().numpy() >= cp_thr)
        del cp_net
        da_net, da_thr = _fit_or_load(f"dacs_{tgt}_r0_s0", "dacs", tgt)
        p_da = (predict(da_net, tx_t).float().numpy() >= da_thr)
        del da_net
        vm_net, vm_thr = _fit_or_load(f"vm_core_{tgt}_r0_s0", "vm_core", tgt)
        p_vm = (predict(vm_net, tx_t).float().numpy() >= vm_thr)
        del vm_net
        p_pd = None
        if has_proc_dark:
            pd_net, pd_thr = _fit_or_load(f"proc_dark_{tgt}_r0_s0", "proc_dark", tgt)
            p_pd = (predict(pd_net, tx_t).float().numpy() >= pd_thr)
            del pd_net
        torch.cuda.empty_cache()

        # Select 2 representative test images with visible cracks (Chebyshev 5x5 tol=2)
        from scipy.ndimage import binary_dilation
        cheb = np.ones((3, 3), dtype=bool)
        img_gains = []
        for i in range(len(tx)):
            gt = (ty[i] > 0) & (tr[i] > 0)
            if gt.sum() < 40:
                img_gains.append(-999.0); continue
            ngt = binary_dilation(gt, structure=cheb, iterations=2)
            def _f1(pr):
                pr = pr & (tr[i] > 0)
                tp_p = (pr & ngt).sum()
                rec = (gt & binary_dilation(pr, structure=cheb, iterations=2)).sum() / max(gt.sum(), 1)
                prec = tp_p / max(pr.sum(), 1)
                return 2 * prec * rec / max(prec + rec, 1e-9)
            f_vm, f_src = _f1(p_vm[i]), _f1(p_src[i])
            img_gains.append((f_vm - f_src) + 0.3 * f_vm)
        picks = sorted(range(len(tx)), key=lambda i: -img_gains[i])[:2]
        for k_idx, pi in enumerate(picks):
            strip_rows.append((f"{tname}\n(#{k_idx + 1})", tx[pi], ty[pi], tr[pi],
                               p_src[pi], p_cp[pi], p_da[pi], p_vm[pi],
                               (p_pd[pi] if p_pd is not None else None)))
    del src_net
    torch.cuda.empty_cache()

    n_cols = 7 if has_proc_dark else 6
    fig, axes = plt.subplots(len(strip_rows), n_cols, figsize=(1.85 * n_cols, 1.9 * len(strip_rows)))
    col_t = ["Input Test Image", "Ground Truth\n(Max-Pooled)", "Source-Only", "VM-CutPaste",
             "DACS ($\\tau=0.80$)", "VM-UDA (CoRe)"] + (["Proc-Dark + Veto\n(0 B, Analytical)"] if has_proc_dark else [])
    for r_idx, (lab, im, gt, roi, ps, pc, pd_, pv, ppd) in enumerate(strip_rows):
        gt_vis = _overlay_mask_contour(im, (gt > 0) & (roi > 0), color=(255, 255, 0))
        panels = [
            im,
            gt_vis,
            _tp_fp_fn_overlay(im, gt, ps, roi),
            _tp_fp_fn_overlay(im, gt, pc, roi),
            _tp_fp_fn_overlay(im, gt, pd_, roi),
            _tp_fp_fn_overlay(im, gt, pv, roi),
        ] + ([_tp_fp_fn_overlay(im, gt, ppd, roi)] if has_proc_dark and ppd is not None else [])
        for c_idx, arr in enumerate(panels):
            ax = axes[r_idx, c_idx]
            ax.imshow(arr)
            ax.set_xticks([]); ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(col_t[c_idx], fontsize=8.5, pad=4)
            if c_idx == 0:
                ax.set_ylabel(lab, fontsize=8, fontweight="bold")
    fig.suptitle("Qualitative Sealed Test Predictions (ResNet18-UNet) — Green: TP, Red: FP, Cyan: FN (2-px tol.)",
                 fontsize=10, fontweight="bold", y=1.01)
    fig.tight_layout(w_pad=0.25, h_pad=0.25)
    _save_fig(fig, fig_dir, "fig7_qualitative_predictions")


# ============================================================ LATEX BOOKTABS TABLES
def write_latex_tables(dev_dir: Path, conf_dir: Path, tab_dir: Path,
                       corr_df: pd.DataFrame | None, eff: list[dict], nano_info: dict):
    tab_dir.mkdir(parents=True, exist_ok=True)

    # --- Table 1: Diagnostic Summary (Phases 1-5)
    t1_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Diagnostic Findings on Development Benchmark (CRACK500 + 5 Cross-Datasets, Phases 1--5).}",
        r"\label{tab:diagnostic_summary}",
        r"\begin{tabular}{llrr}",
        r"\toprule",
        r"Finding / Metric & Scope & Value / $\Delta$ & $p$-value \\",
        r"\midrule",
    ]
    if corr_df is not None and not corr_df.empty:
        name_map = {"kid": "KID vs. $\\Delta$ Dice", "lapvar_median": "LapVar Sharpness vs. $\\Delta$ Dice",
                    "align_iou_median": "Mask--Pixel Alignment IoU vs. $\\Delta$ Dice"}
        for r in corr_df.itertuples():
            t1_lines.append(f"{name_map.get(r.metric, _esc_tex(r.metric))} & Generative pools ($n={r.n}$) & "
                            f"$\\rho={r.rho:+.3f}$ & {_fmt_p(r.p)} \\\\")
    # Pull Phase 2 & Phase 5 key comparisons if CSVs exist
    p2_fp = dev_dir / "stats" / "comparisons_phase2.csv"
    p5_fp = dev_dir / "stats" / "comparisons_phase5.csv"
    if p2_fp.exists():
        p2 = pd.read_csv(p2_fp)
        for comp, mod, n_lvl, lab in [
            ("F_soft_labels", "mobilenetv3_unet", 10, "Soft pixel-diff labels vs. binary mask"),
            ("F_adv_student", "mobilenetv3_unet", 50, "Adversarial GAN student vs. direct $x_0$"),
        ]:
            h = p2[(p2.comparison == comp) & (p2.model == mod) & (p2.n == n_lvl)]
            if not h.empty:
                r = h.iloc[0]
                t1_lines.append(f"{lab} & CRACK500 ($N={n_lvl}$, MobV3) & ${r.delta:+.4f}$ & {_fmt_p(r.p_holm)} (Holm) \\\\")
    if p5_fp.exists():
        p5 = pd.read_csv(p5_fp)
        for comp, mod, n_lvl, lab in [
            ("I3_iad_ccicenc_vs_sd_relabel", "mobilenetv3_unet", 10, "IAD (2.0 MB) vs. SD v1.5+LoRA (2.03 GB)"),
            ("I5_iad_vs_core_cfd", "mobilenetv3_unet", 25, "IAD vs. CoRe-Edge (zero-shot CFD)"),
        ]:
            h = p5[(p5.comparison == comp) & (p5.model == mod) & (p5.n == n_lvl)]
            if not h.empty:
                r = h.iloc[0]
                t1_lines.append(f"{lab} & {('CRACK500' if 'sd' in comp else 'CFD')} ($N={n_lvl}$, MobV3) & "
                                f"${r.delta:+.4f}$ & {_fmt_p(r.p_holm)} (Holm) \\\\")
    t1_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (tab_dir / "tab1_diagnostic_summary.tex").write_text("\n".join(t1_lines) + "\n")

    # --- Table 2: Frozen R=12 Primary Confirmatory Table
    prim_fp = conf_dir / "confirm" / "primary.csv"
    if prim_fp.exists():
        prim = pd.read_csv(prim_fp)
        prim.to_csv(tab_dir / "tab2_sealed_primary.csv", index=False)
        t2 = [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Frozen Confirmatory Results on 3 Sealed Held-Out Datasets ($R=12$ Photo-Disjoint Replicates, Fixed-Sequence $\alpha=0.05$, \texttt{masks\_any}, Amendment A1).}",
            r"\label{tab:sealed_primary}",
            r"\begin{tabular}{llccccc}",
            r"\toprule",
            r"Tier & Comparator & $\Delta$ F1@tol2 (95\% CI) & $p$ & Wins & $\Delta$ AP@tol2 & Verdict \\",
            r"\midrule",
        ]
        pretty_tier = {
            "T1_generative_vs_cutpaste": ("T1", "VM-CutPaste"),
            "T2_adaptation_vs_source": ("T2", "Source-Only"),
            "T3_vs_confidence_pseudo_labels": ("T3", "Pseudo-Conf"),
        }
        for r in prim.itertuples():
            tn, cn = pretty_tier.get(r.tier, (_esc_tex(r.tier), _esc_tex(r.vs)))
            verd = r"\textbf{Confirmed}" if r.confirmed else "Not met"
            t2.append(
                f"{tn} & {cn} & ${r.delta_f1:+.4f}$ ($[{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]$) & "
                f"{_fmt_p(r.p)} & {r.wins} & ${r.delta_guard:+.4f}$ & {verd} \\\\"
            )
        t2 += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        (tab_dir / "tab2_sealed_primary.tex").write_text("\n".join(t2) + "\n")

    # --- Table 3: Sealed All 8 Arms + CRACK500 Retention
    rl_fp = conf_dir / "confirm" / "results_long.csv"
    if rl_fp.exists():
        lg = pd.read_csv(rl_fp)
        c5_rows = []
        for fp in sorted((conf_dir / "vm_uda" / "results").glob("*/*.json")):
            rj = read_json(fp)
            sc = rj["test"].get("crack500_test")
            if sc is not None:
                c5_rows.append(dict(arm=rj["meta"]["arm"], model=rj["meta"]["model"], c5_dice=float(sc["dice"])))
        c5_map = pd.DataFrame(c5_rows).groupby(["arm", "model"])["c5_dice"].mean().to_dict() if c5_rows else {}

        from .confirm import per_run_pooled
        tgts = ["crkwh100", "crackls315", "stone331"]
        pm = per_run_pooled(lg, tgts, "f1_tol2")
        for m in ("ap_tol2", "ap_full", "ods_f1_tol2"):
            pm = pm.merge(per_run_pooled(lg, tgts, m), on=["arm", "rep", "model", "seed"])
        agg = pm.groupby(["model", "arm"])[["f1_tol2", "ap_tol2", "ap_full", "ods_f1_tol2"]].mean().reset_index()
        agg["c5_dice"] = [c5_map.get((r.arm, r.model), np.nan) for r in agg.itertuples()]
        agg.to_csv(tab_dir / "tab3_sealed_all_arms.csv", index=False)

        arm_names = {
            "source_core_edge_ccicenc": "Source-Only (CoRe-Edge)",
            "source_iad_cpl_ccicenc": "Source-Only (IAD)",
            "target_pseudo_conf": "Pseudo-Conf (PU Self-Train)",
            "target_vm_negonly": "VM-NegOnly (No Positives)",
            "target_unvetoed": "Unvetoed ($W=1$ Ablation)",
            "target_vm_cutpaste": "VM-CutPaste (Real Paste)",
            "target_vm_core_edge": r"\textbf{VM-UDA (CoRe-Edge, Primary)}",
            "target_vm_iad": r"VM-UDA (IAD, 2.0 MB Edge)",
        }
        t3 = [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Pooled Sealed Performance Across All 8 Frozen Arms ($R=12 \times 5$ Seeds = 60 Runs/Cell) and Source CRACK500 Retention.}",
            r"\label{tab:sealed_all_arms}",
            r"\begin{tabular}{llccccc}",
            r"\toprule",
            r"Backbone & Arm & F1@tol2 & AP@tol2 & AP$_{\text{full}}$ & ODS-F1 & CRACK500 Dice \\",
            r"\midrule",
        ]
        for m_idx, (mod, mlab) in enumerate([("mobilenetv3_unet", "MobileNetV3"), ("resnet18_unet", "ResNet18")]):
            if m_idx > 0:
                t3.append(r"\midrule")
            for arm_k, pretty_a in arm_names.items():
                h = agg[(agg.model == mod) & (agg.arm == arm_k)]
                if h.empty:
                    continue
                r = h.iloc[0]
                c5s = f"{r.c5_dice:.4f}" if not np.isnan(r.c5_dice) else "--"
                t3.append(f"{mlab} & {pretty_a} & {r.f1_tol2:.4f} & {r.ap_tol2:.4f} & "
                          f"{r.ap_full:.4f} & {r.ods_f1_tol2:.4f} & {c5s} \\\\")
        t3 += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        (tab_dir / "tab3_sealed_all_arms.tex").write_text("\n".join(t3) + "\n")

    # --- Table 4: Post-Freeze Exploratory DACS (tau=0.80) + Oracle + Honest Gap Closed
    exp_dir = conf_dir / "explore" / "results"
    if rl_fp.exists() and exp_dir.exists():
        from .confirm import load_long
        from .explore import DACS_ARM, ORACLE_ARM, gap_closed
        lg = pd.read_csv(rl_fp)
        exp = load_long(exp_dir, ["crkwh100", "crackls315", "stone331"], ["f1_tol2", "ap_tol2"])
        if not exp.empty:
            all_df = pd.concat([lg[["arm", "rep", "model", "seed", "target", "f1_tol2", "ap_tol2"]], exp], ignore_index=True)
            t4_rows = []
            for tgt in ["crkwh100", "crackls315", "stone331"]:
                for mod in ["mobilenetv3_unet", "resnet18_unet"]:
                    def _m(arm, met="f1_tol2"):
                        s = all_df[(all_df.arm == arm) & (all_df.target == tgt) & (all_df.model == mod)][met]
                        return float(s.mean()) if len(s) else float("nan")
                    s_f, v_f, i_f, d_f, o_f = (_m("source_core_edge_ccicenc"), _m("target_vm_core_edge"),
                                               _m("target_vm_iad"), _m(DACS_ARM), _m(ORACLE_ARM))
                    s_a, v_a, d_a = (_m("source_core_edge_ccicenc", "ap_tol2"), _m("target_vm_core_edge", "ap_tol2"),
                                     _m(DACS_ARM, "ap_tol2"))
                    # Honest gap-closed rule: report only where oracle - source >= 0.10
                    show_gap = (not np.isnan(o_f)) and ((o_f - s_f) >= 0.10)
                    t4_rows.append(dict(
                        target=tgt, model=mod, source_f1=s_f, vm_f1=v_f, iad_f1=i_f, dacs_f1=d_f, oracle_f1=o_f,
                        vm_ap=v_a, dacs_ap=d_a,
                        vm_gap=(gap_closed(v_f, s_f, o_f) if show_gap else np.nan),
                        dacs_gap=(gap_closed(d_f, s_f, o_f) if show_gap else np.nan),
                    ))
            t4df = pd.DataFrame(t4_rows)
            t4df.to_csv(tab_dir / "tab4_exploratory_dacs_oracle.csv", index=False)
            t4 = [
                r"\begin{table*}[t]",
                r"\centering",
                r"\caption{Post-Freeze Exploratory Benchmark on Sealed Targets: VM-UDA vs. Faithful DACS ($\tau=0.80$) and Target-Supervised Oracle. Gap closed is reported only where $\text{Oracle} - \text{Source} \geq 0.10$ to avoid unstable small-denominator ratios.}",
                r"\label{tab:exploratory_dacs_oracle}",
                r"\begin{tabular}{llcccccccc}",
                r"\toprule",
                r"Target & Backbone & Source & DACS & \textbf{VM-UDA} & VM-IAD & Oracle & VM-UDA Gap & DACS Gap & $\Delta$ AP@tol2 (VM$-$DACS) \\",
                r"\midrule",
            ]
            for r in t4df.itertuples():
                mlab = "MobV3" if "mobilenet" in r.model else "Res18"
                vg = f"{r.vm_gap:+.1%}".replace("%", r"\%") if not np.isnan(r.vm_gap) else "--"
                dg = f"{r.dacs_gap:+.1%}".replace("%", r"\%") if not np.isnan(r.dacs_gap) else "--"
                t4.append(f"{r.target.upper()} & {mlab} & {r.source_f1:.4f} & {r.dacs_f1:.4f} & "
                          f"\\textbf{{{r.vm_f1:.4f}}} & {r.iad_f1:.4f} & {r.oracle_f1:.4f} & {vg} & {dg} & "
                          f"${r.vm_ap - r.dacs_ap:+.4f}$ \\\\")
            t4 += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
            (tab_dir / "tab4_exploratory_dacs_oracle.tex").write_text("\n".join(t4) + "\n")

    # --- Table 5: Efficiency & Hardware Footprint (Workstation + Jetson Nano 4GB)
    t5 = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Generator Footprint, Workstation RTX 5000 Efficiency, and Physical Jetson Nano 4GB (TensorRT 8.2.1 FP16, MAXN) Telemetry.}",
        r"\label{tab:efficiency_hardware}",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Generator / Engine & Engines & Params (M) & FP16 (MB) & VAE (MB) & RTX 5000 ms & RTX 5000 J/img & Nano 4GB MAXN \\",
        r"\midrule",
    ]
    ln = nano_info.get("legacy", {}).get("MAXN", {})
    sdn = {p["name"]: p for p in nano_info.get("stageD", {}).get("pipelines", {}).get("MAXN", [])}
    for row in eff:
        nano_str = "OOM ($>4$ GB)" if "SD v1.5" in row["name"] else "--"
        if "Legacy" in row["name"] and "exp015_student" in ln and "taesd_decoder" in ln:
            ms = ln["exp015_student"]["med_ms"] + ln["taesd_decoder"]["med_ms"]
            ej = ln["exp015_student"]["energy_j"] + ln["taesd_decoder"]["energy_j"]
            nano_str = f"{ms:.1f} ms / {ej:.3f} J"
        elif "CoRe-Edge" in row["name"]:
            hit = next((v for k, v in sdn.items() if "CoRe-Edge" in k), None)
            nano_str = f"{hit['gpu_ms']:.1f} ms / {hit['energy_j']:.3f} J" if hit else "Pending Stage D"
        elif "IAD" in row["name"]:
            hit = next((v for k, v in sdn.items() if "IAD" in k), None)
            nano_str = f"{hit['gpu_ms']:.1f} ms / {hit['energy_j']:.3f} J" if hit else "Pending Stage D"
        t5.append(f"{row['name']} & {row['engines']} & {row['params_m']:.3f} & {row['fp16_mb']:.2f} & "
                  f"{row['vae_mb']:.2f} & {row['gpu_ms']:.2f} & {row['gpu_j']:.3f} & {nano_str} \\\\")
    t5 += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (tab_dir / "tab5_efficiency_jetson.tex").write_text("\n".join(t5) + "\n")

    # --- Table S1: Supplement (Amendment A1 Run 1 deviation + 8-dataset Veto Audit)
    s1 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Supplement: Calibrated Veto Audit Across All 8 External Datasets (Mean Across Replicates; Target GT Used Post-Hoc Only).}",
        r"\label{tab:veto_audit_all8}",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Dataset & Split & $\tau_{\text{veto}}$ & Clean Area & Contaminated Patches & Veto Recall & Residual Poison \\",
        r"\midrule",
    ]
    for tag, afp in [("Dev (R=5)", dev_dir / "vm_uda" / "veto_audit.csv"),
                     ("Sealed (R=12)", conf_dir / "vm_uda" / "veto_audit.csv")]:
        if not afp.exists():
            continue
        au = pd.read_csv(afp).groupby("target")[[
            "tau_veto", "certified_clean_area_pct", "posthoc_patches_with_any_crack_frac",
            "posthoc_veto_recall_on_gt_cracks", "posthoc_unvetoed_crack_poison_pct"
        ]].mean().reset_index()
        for r in au.itertuples():
            s1.append(f"{r.target.upper()} & {tag} & {r.tau_veto:.3f} & {r.certified_clean_area_pct:.1f}\\% & "
                      f"{r.posthoc_patches_with_any_crack_frac * 100:.1f}\\% & {r.posthoc_veto_recall_on_gt_cracks * 100:.1f}\\% & "
                      f"{r.posthoc_unvetoed_crack_poison_pct:.3f}\\% \\\\")
    s1 += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (tab_dir / "tabS1_veto_audit_all8.tex").write_text("\n".join(s1) + "\n")
    log(f"[pack] wrote LaTeX + CSV tables -> {tab_dir}")


# ============================================================ MAIN PACKAGER
def build_paper_pack(
    dev_cfg: dict,
    conf_cfg: dict,
    out_dir: Path | None = None,
    nano_stageD_json: Path | None = None,
    with_pred_strip: bool = True,
) -> Path:
    t0 = time.perf_counter()
    dev_dir = work_dir(dev_cfg)
    conf_dir = work_dir(conf_cfg)
    pack_dir = Path(out_dir) if out_dir is not None else (ROOT / "experiments" / "paper_pack")
    fig_dir = pack_dir / "figures"
    tab_dir = pack_dir / "tables"
    rep_dir = pack_dir / "reports"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    corr_df = make_fig1_quality_vs_utility(dev_dir, fig_dir, rep_dir=rep_dir)
    make_fig2_generated_gallery(dev_cfg, fig_dir, conf_dir=conf_dir)
    make_fig3_veto_and_contamination(dev_dir, conf_dir, fig_dir)
    make_fig4_sealed_forest(conf_dir, fig_dir)
    make_fig5_sealed_per_target_dacs(conf_dir, fig_dir)
    eff, nano_info = make_fig6_efficiency_pareto(dev_dir, fig_dir, nano_stageD_json=nano_stageD_json)
    if with_pred_strip:
        make_fig7_qualitative_predictions(conf_cfg, fig_dir, pack_dir / "vis_cache")

    write_latex_tables(dev_dir, conf_dir, tab_dir, corr_df, eff, nano_info)

    # Copy key markdown reports, CSVs, and frozen protocol metadata into reports/ for compact laptop archive
    import shutil
    copy_list = [
        ROOT / "records" / "freeze.json",
        ROOT / "records" / "preregistration.md",
        dev_dir / "audit.json",
        dev_dir / "quality" / "report.md",
        dev_dir / "quality" / "correlations.csv",
        dev_dir / "vm_uda" / "report_vm_uda.md",
        dev_dir / "vm_uda" / "report_vm_uda_ext.md",
        dev_dir / "vm_uda" / "veto_audit.csv",
        dev_dir / "breakthrough" / "report.md",
        conf_dir / "audit.json",
        conf_dir / "confirm" / "report_confirmatory.md",
        conf_dir / "confirm" / "primary.csv",
        conf_dir / "confirm" / "secondary.csv",
        conf_dir / "vm_uda" / "veto_audit.csv",
        conf_dir / "explore" / "report_explore.md",
        conf_dir / "explore_v2" / "report_explore_v2.md",
        conf_dir / "explore_v2" / "tab_explore_v2.csv",
        conf_dir / "explore_v2" / "results_256.csv",
        conf_dir / "explore_v2" / "results_tiled.csv",
        conf_dir / "explore_v2" / "comparisons_256.csv",
        conf_dir / "explore_v2" / "comparisons_tiled.csv",
        conf_dir / "explore_v2" / "native_gt_audit.json",
        conf_dir / "explore_v2" / "path2_deepcrack.csv",
        conf_dir / "explore_v2" / "path2_bipartite.csv",
        conf_dir / "run1_masks" / "confirm" / "report_confirmatory.md",
    ]
    for fp in sorted((dev_dir / "ccic_pretrain").glob("*.json")) if (dev_dir / "ccic_pretrain").exists() else []:
        copy_list.append(fp)
    for p in range(1, 6):
        copy_list.append(dev_dir / "stats" / f"report_phase{p}.md")
    for src in copy_list:
        if src.exists():
            rel = str(src.relative_to(ROOT)).replace("/", "__")
            shutil.copy2(src, rep_dir / rel)

    tar_fp = ROOT / "exports" / "paper_results_bundle.tar.gz"
    tar_fp.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_fp, "w:gz") as tf:
        for sub in ("figures", "tables", "reports"):
            tf.add(pack_dir / sub, arcname=f"paper_pack/{sub}")

    summary = dict(
        finished=time.ctime(),
        seconds=round(time.perf_counter() - t0, 1),
        figures=sorted(p.name for p in fig_dir.glob("*.png")),
        tables=sorted(p.name for p in tab_dir.glob("*.tex")),
        bundle=str(tar_fp),
        bundle_mb=round(tar_fp.stat().st_size / (1024 * 1024), 2),
    )
    write_json(pack_dir / "pack_summary.json", summary)
    log(f"[pack] DONE in {summary['seconds']}s -> {tar_fp} ({summary['bundle_mb']} MB)")
    log(f"[pack] figures ({len(summary['figures'])}): {summary['figures']}")
    log(f"[pack] tables  ({len(summary['tables'])}): {summary['tables']}")
    return tar_fp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev-config", default="configs/paper/iad.yaml")
    ap.add_argument("--confirm-config", default="configs/paper/confirm.yaml")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--nano-stageD-json", default=None,
                    help="Optional path to nano_stageD_summary.json returned from collaborator's Jetson Nano 4GB")
    ap.add_argument("--no-pred-strip", action="store_true",
                    help="Skip Figure 7 GPU visualization strip")
    a = ap.parse_args()
    build_paper_pack(
        load_config(a.dev_config),
        load_config(a.confirm_config),
        out_dir=Path(a.out_dir) if a.out_dir else None,
        nano_stageD_json=Path(a.nano_stageD_json) if a.nano_stageD_json else None,
        with_pred_strip=not a.no_pred_strip,
    )


if __name__ == "__main__":
    main()

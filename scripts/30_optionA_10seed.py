#!/usr/bin/env python3
"""Option A: 10-seed leak-free CRACK500 shootout (N_real=50) + asphalt-only background control."""
import gc
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import ttest_rel, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


s28 = load_module("scripts/28_seg_shootout.py", "m28_optA")
OUT_DIR = Path("experiments/EXP_018_seg_shootout")
TARGET_ARMS = [
    "real_only",
    "real_strong_aug",
    "student_ungated_strong_aug",
    "student_asphalt_strong_aug",
]
SEEDS = list(range(10))


def build_asphalt_pool(out_dir: Path, n_syn: int = 500):
    pool_fp = out_dir / "pools" / "student_asphalt.npz"
    if pool_fp.exists():
        print("[pools] student_asphalt.npz already cached.", flush=True)
        return

    print(f"[pools] Generating {n_syn} EXP-015 student samples on crack500_nocrack backgrounds only...", flush=True)
    S12 = load_module("scripts/12_rejection_gate_and_dsyn.py", "m12_optA")
    S11G = load_module("scripts/11g_train_direct_x0_student.py", "m11g_optA")
    M11, E04B = S12.M11, S12.E04B

    ck = torch.load("experiments/EXP_015_student_direct_x0/ckpt_student_direct_x0.pt",
                    map_location="cpu", weights_only=False)
    student = M11.TinyUNet(w=(32, 64, 96), tem=128)
    student.load_state_dict(ck["ema_state"], strict=True)
    student = student.to(s28.DEV).eval()

    unet, _, vae, _, scaling = E04B.build_latent_stack(str(ck["args"]["base_ckpt"]), s28.DEV)
    del unet
    torch.cuda.empty_cache()
    vae.eval()

    bank_path = "experiments/EXP_005_mask_synthesis/synthetic_masks_fp16.npy"
    raw_masks = np.load(bank_path).astype(np.float32)
    hard_bank, holes_all = S11G.build_mask_bank(M11, bank_path)

    bg_df = pd.read_csv("data/manifests/background_manifest.csv")
    c5_idx = np.where(bg_df["source"].to_numpy() == "crack500_nocrack")[0]
    assert len(c5_idx) == 32, f"Expected 32 crack500_nocrack backgrounds, got {len(c5_idx)}"
    bg_latents, bg_imgs = M11.build_eval_bg_latents(vae, float(scaling), len(bg_df), s28.DEV)

    rng = np.random.default_rng(2026 + 30)
    xs, ys = [], []
    chunk = 16
    i0 = 0
    while len(xs) < n_syn:
        mi = rng.integers(len(raw_masks), size=chunk)
        bi = rng.choice(c5_idx, size=chunk, replace=True)
        sel_m = torch.as_tensor(mi, dtype=torch.long)
        sel_b = torch.as_tensor(bi, dtype=torch.long)
        m = hard_bank[sel_m].float().to(s28.DEV)
        z_inp = bg_latents[sel_b].float().to(s28.DEV)

        z0 = S11G.sample_student(student, z_inp, m, s28.SEED + 120000 + i0, s28.DEV)
        dec = M11.decode_basis(vae, z0, float(scaling))
        bg01 = bg_imgs[sel_b].float() / 255.0
        mpx = torch.stack([torch.from_numpy(holes_all[int(k)]) for k in sel_m])[:, None].float()
        pre = (mpx * dec + (1.0 - mpx) * bg01).clamp(0, 1)
        grain = torch.randn(*pre.shape, generator=torch.Generator().manual_seed(s28.SEED + 130000 + i0))
        tex = S12.texture_pass(pre, mpx, s28.TEX_LAM, s28.TEX_ALPHA, grain=grain)
        tex_u8 = (tex * 255.0).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()

        for j in range(chunk):
            if len(xs) < n_syn:
                xs.append(tex_u8[j])
                ys.append((raw_masks[int(mi[j])] > 0.5).astype(np.uint8))
        i0 += chunk

    np.savez_compressed(pool_fp, imgs=np.stack(xs), masks=np.stack(ys))
    print(f"[pools] Saved {pool_fp} ({len(xs)} asphalt-only pairs).", flush=True)
    del student, vae, bg_latents, bg_imgs
    gc.collect()
    torch.cuda.empty_cache()


def paired_report(out_dir: Path):
    summary = {}
    for m in s28.MODELS:
        summary[m] = {}
        print(f"\n==================== {m} (10 SEEDS) ====================")
        print(f"{'Arm':28s} | {'Dice':15s} | {'IoU':15s} | {'PR-AUC':15s} | {'vs strong_aug (Dice)'}")
        print("-" * 108)

        ref_real = np.array([json.load(open(out_dir / "runs" / m / "real_only" / f"seed{s}.json"))["test"]["dice"] for s in SEEDS])
        ref_saug = np.array([json.load(open(out_dir / "runs" / m / "real_strong_aug" / f"seed{s}.json"))["test"]["dice"] for s in SEEDS])

        for arm in TARGET_ARMS:
            runs = [json.load(open(out_dir / "runs" / m / arm / f"seed{s}.json"))["test"] for s in SEEDS]
            d = np.array([r["dice"] for r in runs])
            iou = np.array([r["iou"] for r in runs])
            ap = np.array([r["ap"] for r in runs])

            rec = dict(
                dice_mean=float(d.mean()), dice_std=float(d.std(ddof=1)),
                iou_mean=float(iou.mean()), iou_std=float(iou.std(ddof=1)),
                ap_mean=float(ap.mean()), ap_std=float(ap.std(ddof=1)),
            )
            if arm != "real_only":
                rec["vs_real_delta"] = float((d - ref_real).mean())
                rec["vs_real_t_p"] = float(ttest_rel(d, ref_real).pvalue)
                rec["vs_real_w_p"] = float(wilcoxon(d, ref_real).pvalue)
            if arm not in ("real_only", "real_strong_aug"):
                delta = float((d - ref_saug).mean())
                tp = float(ttest_rel(d, ref_saug).pvalue)
                wp = float(wilcoxon(d, ref_saug).pvalue)
                wins = int((d > ref_saug).sum())
                rec.update(vs_saug_delta=delta, vs_saug_t_p=tp, vs_saug_w_p=wp, vs_saug_wins=wins)
                cmp_str = f"{delta:+.4f} (t_p={tp:.4f}, w_p={wp:.4f}, {wins}/10)"
            else:
                cmp_str = "ref" if arm == "real_strong_aug" else "baseline"

            summary[m][arm] = rec
            print(f"{arm:28s} | {d.mean():.4f}+-{d.std(ddof=1):.4f} | "
                  f"{iou.mean():.4f}+-{iou.std(ddof=1):.4f} | "
                  f"{ap.mean():.4f}+-{ap.std(ddof=1):.4f} | {cmp_str}")

    json.dump(summary, open(out_dir / "optionA_10seed_summary.json", "w"), indent=2)


def main():
    build_asphalt_pool(OUT_DIR, n_syn=500)
    tr_real, va, te = s28.load_real_splits()
    syn_cache = {arm: s28.load_syn_pool(OUT_DIR, arm) for arm in TARGET_ARMS}

    for m in s28.MODELS:
        for arm in TARGET_ARMS:
            for s in SEEDS:
                s28.train_one(m, arm, s, tr_real, va, te, syn_cache[arm], OUT_DIR, epochs=25, force=False)

    paired_report(OUT_DIR)


if __name__ == "__main__":
    main()

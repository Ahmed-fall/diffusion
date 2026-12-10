"""Phase 1: retrain the whole generator chain for one (replicate, N, variant).

Chain per run directory ``<work>/gen/<variant>/rep<r>_N<n>/``:
  1. masks.npy       stochastic-walk mask bank, orientation prior from the N real masks
  2. bg.csv          crack-free backgrounds (CCIC negatives + crops of the N images)
  3. base/           (variant "noccic" only) base latent LDM trained without CCIC cracks
  4. teacher/        LoRA masked-inpaint teacher (scripts/11, EXP-014 recipe)
  5. student/        one-step direct-x0 student (scripts/11g, EXP-015 recipe)
Each step is skipped when its output exists, so an interrupted run resumes.

Variants:
  ours    CCIC-pretrained base LDM + 50 CCIC crack tiles as extra teacher bases (EXP-014/015)
  noccic  no image-level crack data anywhere: base LDM trained on CCIC negatives (label 0)
          and the N CRACK500 images (label 1); teacher bases are the N CRACK500 images only
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .backgrounds import build_pool
from .common import (BASE_LDM_CKPT, CCIC_BASE_SUBSET, CCIC_SCARCITY, ROOT, hf_cache_has, load_config, load_script,
                     log, manifests_dir, read_json, read_manifest_csv, work_dir, write_json)

COND = "clean_bg_hardlatent_geomaug_local_v1"


def variant_def(cfg: dict, variant: str) -> dict:
    """Variants live in generator.variants; 'ours' and 'noccic' have built-in defaults."""
    builtin = {"ours": {"base": "ccic"}, "noccic": {"base": "noccic"}}
    v = dict(builtin.get(variant, {}))
    v.update((cfg["generator"].get("variants") or {}).get(variant, {}))
    if "base" not in v:
        raise ValueError(f"generator variant {variant!r} is not defined in generator.variants")
    return v


def gen_params(cfg: dict, variant: str) -> dict:
    gp = {k: v for k, v in cfg["generator"].items() if k != "variants"}
    gp.update(variant_def(cfg, variant).get("overrides", {}))
    return gp


def gen_dir(cfg: dict, variant: str, rep: int, n: int) -> Path:
    return work_dir(cfg) / "gen" / variant / f"rep{rep}_N{n}"


def build_mask_bank(train_csv: Path, out_fp: Path, n_masks: int, seed: int) -> dict:
    s10 = load_script("10_mask_synthesis_and_bg.py", "s10_masks")
    from PIL import Image
    rng = np.random.default_rng(seed)
    mask_paths = list(read_manifest_csv(train_csv)["mask_filepath"])
    base, sig = s10.estimate_orientation_prior(mask_paths, rng)
    syn, redrawn = [], 0
    while len(syn) < n_masks:
        m = s10.synthesize_mask(256, 256, rng, base, sig, inward=True)[0]
        if (m > 0.5).sum() < 20:  # never emit a "crack" sample with an empty label
            redrawn += 1
            continue
        syn.append(m.astype(np.float16))
    real = [(np.asarray(Image.open(p).convert("L")) > 127).astype(np.float32) for p in mask_paths]
    stats = dict(theta_base=base, theta_sigma=sig, seed=seed, redrawn_empty=redrawn,
                 real=s10.mask_stats(real), synthetic=s10.mask_stats([m.astype(np.float64) for m in syn]))
    tmp = out_fp.with_name(out_fp.stem + ".tmp.npy")
    np.save(tmp, np.stack(syn))
    os.replace(tmp, out_fp)
    return stats


def run_logged(cmd: list[str], log_fp: Path, env: dict):
    log_fp.parent.mkdir(parents=True, exist_ok=True)
    log(f"[gen] $ {' '.join(cmd)}  (log: {log_fp})")
    with open(log_fp, "a") as f:
        f.write(f"\n$ {' '.join(cmd)}\n")
        f.flush()
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
    if proc.returncode != 0:
        tail = "".join(open(log_fp).readlines()[-25:])
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd)}\n--- log tail ---\n{tail}")


def train_base_noccic(cfg, gp: dict, d: Path, train_csv: Path, env: dict, meta: dict) -> Path:
    ckpt_dir = d / "base" / "checkpoints"
    steps = int(gp.get("base_steps", 15000))
    final = ckpt_dir / f"ckpt_step_{steps:06d}.pt"
    if final.exists():
        return final
    neg = read_manifest_csv(CCIC_BASE_SUBSET)
    neg = neg[neg["label"] == 0][["filepath", "label"]]
    pos = read_manifest_csv(train_csv)[["filepath"]].assign(label=1)
    csv = d / "base_train.csv"
    pd.concat([neg, pos], ignore_index=True).to_csv(csv, index=False)
    t0 = time.perf_counter()
    run_logged([sys.executable, "scripts/06_train_latent_tiny_ldm.py", "--train_csv", str(csv),
                "--output_dir", str(d / "base"), "--latent_cache", str(d / "base" / "latents.pt"),
                "--max_steps", str(steps), "--save_every", str(steps),
                "--batch_size", str(gp.get("base_batch", 32))], d / "logs" / "base.log", env)
    meta["base_seconds"] = round(time.perf_counter() - t0, 1)
    if not final.exists():
        raise FileNotFoundError(final)
    return final


def prepare_inputs(cfg: dict, variant: str, rep: int, n: int) -> tuple[Path, Path, dict]:
    """Mask bank + background pool for a run (cheap; also used by the control pools)."""
    gp = gen_params(cfg, variant)
    d = gen_dir(cfg, variant, rep, n)
    d.mkdir(parents=True, exist_ok=True)
    meta_fp = d / "gen_meta.json"
    meta = read_json(meta_fp) if meta_fp.exists() else dict(variant=variant, rep=rep, n=n)
    train_csv = manifests_dir(cfg) / f"rep{rep}" / f"train_N{n}.csv"
    if not train_csv.exists():
        raise FileNotFoundError(f"{train_csv} (run the 'splits' stage first)")
    seed = int(gp.get("seed", 42)) + 1000 * rep + n
    masks_fp = d / "masks.npy"
    if not masks_fp.exists():
        t0 = time.perf_counter()
        meta["mask_stats"] = build_mask_bank(train_csv, masks_fp, int(gp.get("n_masks", 512)), seed)
        meta["mask_seconds"] = round(time.perf_counter() - t0, 1)
    bg_csv = d / "bg.csv"
    if not bg_csv.exists():
        bgp = dict(cfg["backgrounds"])
        bgp.update(variant_def(cfg, variant).get("backgrounds", {}))
        build_pool(train_csv, bg_csv, d / "bg_crops", n_ccic=int(bgp.get("n_ccic", 50)),
                   crops_per_image=int(bgp.get("crops_per_image", 1)), seed=seed)
    write_json(meta_fp, meta)
    return d, train_csv, meta


def run_one(cfg: dict, variant: str, rep: int, n: int) -> dict:
    gp = gen_params(cfg, variant)
    d, train_csv, meta = prepare_inputs(cfg, variant, rep, n)
    meta_fp = d / "gen_meta.json"
    student_ck = d / "student" / "ckpt_student_direct_x0.pt"
    if student_ck.exists() and meta.get("done"):
        return meta
    masks_fp = d / "masks.npy"
    bg_csv = d / "bg.csv"
    env = dict(os.environ, DIFFRES_BG_MANIFEST=str(bg_csv), DIFFRES_MASK_BANK=str(masks_fp),
               EDGE_SEED=str(42 + rep), PYTHONUNBUFFERED="1")
    if "HF_HUB_OFFLINE" not in os.environ and hf_cache_has("madebyollin/taesd"):
        env["HF_HUB_OFFLINE"] = "1"

    base = variant_def(cfg, variant)["base"]
    if base == "noccic":
        base_ckpt = train_base_noccic(cfg, gp, d, train_csv, env, meta)
        ccic_csv = d / "ccic_none.csv"
        sc = read_manifest_csv(CCIC_SCARCITY)
        sc[sc["label"] == 0].to_csv(ccic_csv, index=False)  # negatives only -> zero CCIC crack bases
    elif base == "ccic":
        base_ckpt = BASE_LDM_CKPT
        ccic_csv = d / "ccic_scarcity_resolved.csv"
        read_manifest_csv(CCIC_SCARCITY).to_csv(ccic_csv, index=False)
    else:
        raise ValueError(f"unknown base {base!r} for generator variant {variant}")
    meta["base_ckpt"] = str(base_ckpt)

    teacher_ck = d / "teacher" / "ckpt_inpaint_teacher.pt"
    if not teacher_ck.exists():
        t0 = time.perf_counter()
        run_logged([sys.executable, "scripts/11_train_inpaint_and_distill.py",
                    "--teacher_ckpt", str(base_ckpt), "--out_teacher_dir", str(d / "teacher"),
                    "--cond_version", COND, "--scarcity_ccic_csv", str(ccic_csv),
                    "--scarcity_c5_csv", str(train_csv), "--bg_manifest", str(bg_csv),
                    "--teacher_iters", str(gp.get("teacher_iters", 4000)),
                    "--batch", str(gp.get("teacher_batch", 64)), "--n_bg", str(gp.get("n_bg", 4)),
                    "--geom_aug_prob", "1.0", "--lora_conv_targets", "conv_shortcut",
                    "--x0_hole_weight", "0.0", "--lr", "2e-4", "--skip_eval"],
                   d / "logs" / "teacher.log", env)
        meta["teacher_seconds"] = round(time.perf_counter() - t0, 1)
        write_json(meta_fp, meta)

    if not student_ck.exists():
        t0 = time.perf_counter()
        n_masks = int(gp.get("n_masks", 512))
        run_logged([sys.executable, "scripts/11g_train_direct_x0_student.py",
                    "--teacher_ckpt", str(teacher_ck), "--base_ckpt", str(base_ckpt),
                    "--mask_bank", str(masks_fp), "--bg_manifest", str(bg_csv),
                    "--out_dir", str(d / "student"),
                    "--train_pairs", str(gp.get("student_pairs", 4096)),
                    "--val_pairs", str(gp.get("student_val_pairs", 256)),
                    "--eval_n", str(min(int(gp.get("student_eval_n", 256)), n_masks // 2)),
                    "--student_iters", str(gp.get("student_iters", 5000)),
                    "--batch", str(gp.get("student_batch", 64)),
                    "--val_every", str(gp.get("student_val_every", 250)),
                    "--seed", str(42 + rep)],
                   d / "logs" / "student.log", env)
        meta["student_seconds"] = round(time.perf_counter() - t0, 1)
    ev = d / "student" / "eval_student_direct_x0.json"
    if ev.exists():
        meta["student_eval"] = read_json(ev)
    meta["done"] = True
    write_json(meta_fp, meta)
    log(f"[gen] {variant} rep{rep} N{n} done "
        f"(teacher {meta.get('teacher_seconds', '-')}s, student {meta.get('student_seconds', '-')}s)")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--variant", default="ours")
    ap.add_argument("--rep", type=int, required=True)
    ap.add_argument("--n", type=int, required=True)
    a = ap.parse_args()
    run_one(load_config(a.config), a.variant, a.rep, a.n)


if __name__ == "__main__":
    main()

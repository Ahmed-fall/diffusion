"""Weeks-4 Stage 2, script 15 (EXP-018): raw-vs-EMA 1-step student ablation.

Loads the accepted EXP-015 direct-x0 student checkpoint (which stores both the
raw final weights and the EMA/held-out-best weights), evaluates each variant at
the contract 1 step (t=999) on the fixed EXP-005 eval masks and locked val
set, and writes variant-comparison metrics to
experiments/EXP_018_student_raw_vs_ema/eval_student_variants.json.

This closes the "raw vs EMA at 1 step" question left open after the legacy
LCD family (2/4-step rows were structurally inapplicable to the direct-x0
contract; see records/decisions.md).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def load_s11(path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("s11", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_s11g(path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("s11g", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    here = Path(__file__).parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--s11", default=str(here / "11_train_inpaint_and_distill.py"))
    ap.add_argument("--s11g", default=str(here / "11g_train_direct_x0_student.py"))
    ap.add_argument("--student_ckpt", default="experiments/EXP_015_student_direct_x0/ckpt_student_direct_x0.pt")
    ap.add_argument("--base_ckpt", default="experiments/EXP_003_latent_tiny_ldm/checkpoints/ckpt_step_015000.pt")
    ap.add_argument("--val_csv", default="data/manifests/val_locked_1000_balanced.csv")
    ap.add_argument("--mask_bank", default="experiments/EXP_005_mask_synthesis/synthetic_masks_fp16.npy")
    ap.add_argument("--out_dir", default="experiments/EXP_018_student_raw_vs_ema")
    ap.add_argument("--eval_n", type=int, default=256)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.eval_n = 16
        args.out_dir += "_smoke"
    if args.eval_n < 16:
        raise ValueError("eval_n must be at least 16")

    s11 = load_s11(args.s11)
    s11g = load_s11g(args.s11g)
    dev = s11.DEV
    ck = torch.load(args.student_ckpt, map_location="cpu", weights_only=False)
    if ck.get("kind") != "direct_x0_student":
        raise RuntimeError(f"{args.student_ckpt} is not a direct_x0_student checkpoint")
    variants = {}
    if ck.get("student_state") is not None:
        variants["raw"] = ck["student_state"]
    if ck.get("ema_state") is not None:
        variants["ema"] = ck["ema_state"]
    if not variants:
        raise RuntimeError("checkpoint has neither student_state nor ema_state")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    unet, _, vae, _, scaling = s11._HELP["04b"].build_latent_stack(args.base_ckpt, dev)
    vae.requires_grad_(False)

    hard_bank, all_holes = s11g.build_mask_bank(s11, args.mask_bank)
    n_masks = len(all_holes)
    eval_ids = np.random.RandomState(s11.SEED + 5).choice(
        n_masks, min(args.eval_n, n_masks), replace=False)
    eval_holes = [all_holes[i] for i in eval_ids]
    eval_masks = hard_bank[torch.as_tensor(eval_ids, dtype=torch.long)]

    eval_bg_latents, eval_bg_imgs = s11.build_eval_bg_latents(vae, scaling, args.eval_n, dev)
    val = pd.read_csv(args.val_csv)
    pos = val[val["label"] == 1].reset_index(drop=True)
    neg = val[val["label"] == 0].reset_index(drop=True)
    real_pos_256 = s11._HELP["04b"].load_real_256(pos, "cpu")
    real_neg_256 = s11._HELP["04b"].load_real_256(neg, "cpu")
    real_crack_128, real_crack_contrast = s11.build_real_crack_reference(pos, real_pos_256)
    real_pos_128 = (s11._HELP["04b"].downsample_128(real_pos_256.float() / 255) * 255).round().to(torch.uint8)
    real_neg_128 = (s11._HELP["04b"].downsample_128(real_neg_256.float() / 255) * 255).round().to(torch.uint8)

    results = {}
    for name, state in variants.items():
        student = s11.TinyUNet().to(dev)
        student.load_state_dict(state, strict=True)
        student.eval()
        for p in student.parameters():
            p.requires_grad_(False)
        (out / f"variant_{name}").mkdir(parents=True, exist_ok=True)
        print(f"[15] evaluating variant: {name}", flush=True)
        r = s11g.evaluate_student(s11, student, vae, scaling, eval_bg_latents,
                                  eval_bg_imgs, eval_holes, eval_masks,
                                  real_pos_128, real_neg_128, real_crack_128,
                                  real_crack_contrast, out / f"variant_{name}",
                                  args.eval_n, dev, s11.SEED)
        r = dict(variant=name,
                 source_keys=[k for k in ("student_state", "ema_state") if ck.get(k) is not None],
                 **r)
        results[name] = r
        student.cpu()
        s11.gc_cuda()
    if len(results) == 2:
        raw, ema = results["raw"], results["ema"]
        summary = dict(
            closer_to_real_KID=min(("raw", "ema"), key=lambda k: results[k]["pos_KID_mean_128"]),
            closer_to_real_FID=min(("raw", "ema"), key=lambda k: results[k]["pos_FID_128"]),
            higher_contrast=max(("raw", "ema"), key=lambda k: results[k]["crack_contrast_retention"]),
            higher_mask_iou=max(("raw", "ema"), key=lambda k: results[k]["mask_otsu_iou_median"]),
        )
    else:
        summary = {}
    payload = dict(student_ckpt=args.student_ckpt, eval_n=args.eval_n,
                   seed=s11.SEED, variants=results, summary=summary)
    json.dump(payload, open(out / "eval_student_variants.json", "w"), indent=2)
    print("[15] done", json.dumps(dict(variants={k: {kk: v[kk] for kk in
                                                     ("pos_KID_mean_128", "pos_FID_128",
                                                      "crack_contrast_retention", "mask_otsu_iou_median")}
                                          for k, v in results.items()},
                                      summary=summary)))


if __name__ == "__main__":
    main()

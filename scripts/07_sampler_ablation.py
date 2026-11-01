"""Phase 1D -- EXP-004: sampler / step-count ablation (pixel and latent).

Pixel:  evaluates an EXP-002 checkpoint with DDIM vs fixed dpmsolver++ at
        10/20/50 steps against the locked validation split (KID/FID + latency).
Latent: evaluates an EXP-003 checkpoint (Tiny-LDM + frozen TAESD decode to
        256x256) with DDIM vs dpmsolver++ at 4/8/10/20/50 steps, reporting
        KID/FID at 256, latent-only and end-to-end latency.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import pandas as pd
import torch


def _load_eval_module():
    spec = importlib.util.spec_from_file_location(
        "eval04", Path(__file__).with_name("04_evaluate_phase1.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_latent_module():
    spec = importlib.util.spec_from_file_location(
        "eval04b", Path(__file__).with_name("04b_evaluate_latent.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_pixel(eval04, ckpt, val_csv, n, device, out_dir):
    unet, meta, image_size = eval04.load_ema_unet(ckpt, device)
    val = pd.read_csv(val_csv)
    real_pos = eval04.load_real_uint8(val[val["label"] == 1].head(n), device)
    real_neg = eval04.load_real_uint8(val[val["label"] == 0].head(n), device)
    results = {"checkpoint": ckpt, "step": meta["step"], "kind": "pixel"}
    for sampler in ["ddim", "dpm"]:
        for steps in [10, 20, 50]:
            s = eval04.make_scheduler(sampler, steps, device)
            gpos = eval04.generate(unet, s, 1, n, image_size, 12345, device)
            s = eval04.make_scheduler(sampler, steps, device)
            gneg = eval04.generate(unet, s, 0, n, image_size, 12345, device)
            kf = eval04.kid_fid(gpos, real_pos, device, subset_size=100, subsets=50)
            lat = eval04.latency_profile(unet, sampler, steps, image_size, device)
            key = f"{sampler}_{steps}"
            results[key] = {"KID_mean": kf["KID_mean"], "KID_std": kf["KID_std"],
                            "FID": kf["FID"], "latency": lat}
            print(key, results[key])
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(out_dir) / "sampler_ablation.json", "w") as f:
        json.dump(results, f, indent=2)
    return results


def run_latent(eval04, eval04b, ckpt, val_csv, train_csv, n, device, out_dir):
    unet, meta, vae, latent_size, scaling = eval04b.build_latent_stack(ckpt, device)
    val = pd.read_csv(val_csv)
    train = pd.read_csv(train_csv)
    real_pos = eval04b.load_real_256(val[val["label"] == 1].head(n), device)
    real_neg = eval04b.load_real_256(val[val["label"] == 0].head(n), device)
    results = {"checkpoint": ckpt, "step": meta["step"], "kind": "latent",
               "resolution": 256}
    for sampler in ["ddim", "dpm"]:
        for steps in [4, 8, 10, 20, 50]:
            s = eval04b.make_latent_scheduler(sampler, steps, device)
            zpos = eval04b.sample_latent_batch(unet, s, latent_size, 1, n, 12345, device)
            s = eval04b.make_latent_scheduler(sampler, steps, device)
            zneg = eval04b.sample_latent_batch(unet, s, latent_size, 0, n, 12345, device)
            gpos = (eval04b.decode(vae, zpos, scaling) * 255).round().to(torch.uint8)
            gneg = (eval04b.decode(vae, zneg, scaling) * 255).round().to(torch.uint8)
            kf = eval04.kid_fid(gpos, real_pos, device, subset_size=min(100, n), subsets=50)
            lat = eval04b.latency_profile_latent(unet, vae, sampler, steps, latent_size,
                                                 scaling, device, warmup=2, iters=10)
            key = f"{sampler}_{steps}"
            results[key] = {"KID_mean": kf["KID_mean"], "KID_std": kf["KID_std"],
                            "FID": kf["FID"], "latency": lat}
            print(key, results[key])
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(out_dir) / "sampler_ablation_latent.json", "w") as f:
        json.dump(results, f, indent=2)
    return results


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Model kind: {args.kind}")
    if args.kind == "pixel":
        run_pixel(_load_eval_module(), args.checkpoint, args.val_csv, args.n, device, args.out_dir)
    else:
        run_latent(_load_eval_module(), _load_latent_module(), args.checkpoint,
                   args.val_csv, args.train_csv, args.n, device, args.out_dir)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=["pixel", "latent"], default="pixel")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--val_csv", default="data/manifests/val_locked_1000_balanced.csv")
    p.add_argument("--train_csv", default="data/manifests/subset_seed_1000_balanced.csv")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--n", type=int, default=200)
    main(p.parse_args())

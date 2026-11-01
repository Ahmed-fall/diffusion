"""Phase 1G -- Empirical KID reference bands for acceptance gates.

Computes:
  * KID_real_floor : KID between two disjoint 500-image REAL subsets
                     (train split vs val split) -- the ideal lower bound.
  * KID_noise_ceil : KID between val and heavily Gaussian-blurred/noisy real
                     images -- the upper failure boundary.

Writes data/manifests/reference_bands.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from torchmetrics.image import KernelInceptionDistance
from torchvision import transforms

TF = transforms.Compose(
    [
        transforms.Resize((128, 128), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
        transforms.ToTensor(),
    ]
)


def load_uint8(df, device):
    imgs = []
    for fp in df["filepath"]:
        img = Image.open(fp).convert("RGB")
        imgs.append((TF(img) * 255).round().to(torch.uint8))
    return torch.stack(imgs).to(device)


def degrade(df, device, blur_radius=3.0, noise_sigma=0.12):
    imgs = []
    for fp in df["filepath"]:
        img = Image.open(fp).convert("RGB")
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        t = TF(img)
        t = (t + torch.randn_like(t) * noise_sigma).clamp(0, 1)
        imgs.append((t * 255).round().to(torch.uint8))
    return torch.stack(imgs).to(device)


def _update_chunked(metric, imgs, real, chunk=50):
    for i in range(0, imgs.shape[0], chunk):
        metric.update(imgs[i : i + chunk], real=real)


def kid(a, b, device, subset_size, subsets):
    m = KernelInceptionDistance(subset_size=subset_size, subsets=subsets, normalize=False).to(device)
    _update_chunked(m, a, True)
    _update_chunked(m, b, False)
    val = m.compute()
    return {"kid_mean": float(val[0]), "kid_std": float(val[1])}


def main(manifest_csv, out_json, seed, subset_size, subsets, n):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    df = pd.read_csv(manifest_csv)
    train = df[df["split"] == "train"].sample(n=n, random_state=seed)
    val = df[df["split"] == "val"].sample(n=n, random_state=42)
    real_train = load_uint8(train, device)
    real_val = load_uint8(val, device)

    results = {"seed": seed, "n": n, "subset_size": subset_size, "subsets": subsets}

    # Floor uses half of each disjoint real subset to stay balanced.
    half = n // 2
    results["KID_real_floor"] = kid(
        real_train[:half], real_val[:half], device, subset_size, subsets
    )
    degraded = degrade(val, device)
    results["KID_noise_ceil"] = kid(real_val, degraded, device, subset_size, subsets)

    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest_csv", type=str, default="data/manifests/ccic_master_manifest.csv")
    parser.add_argument("--out_json", type=str, default="data/manifests/reference_bands.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--subset_size", type=int, default=100)
    parser.add_argument("--subsets", type=int, default=50)
    parser.add_argument("--n", type=int, default=500)
    args = parser.parse_args()
    main(**vars(args))

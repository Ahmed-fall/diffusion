"""Phase 1D -- classical augmentation reference (for Weeks 6-8 comparison).

Produces a synthetic pool of 500 positive + 500 negative images by applying
only classical transforms (flips, gaussian blur, brightness/shadow overlay,
gaussian noise) to the seed subset, then scores it with the same KID/FID
protocol used for the diffusion baselines. This is the non-generative control.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from torchmetrics.image import FrechetInceptionDistance, KernelInceptionDistance
from torchvision import transforms

TF = transforms.Compose(
    [
        transforms.Resize((128, 128), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
        transforms.ToTensor(),
    ]
)


def augment_one(img, rng):
    if rng.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if rng.random() < 0.5:
        img = img.transpose(Image.FLIP_TOP_BOTTOM)
    if rng.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.4, 1.6))))
    t = np.asarray(img).astype(np.float32) / 255.0
    gain = rng.uniform(0.75, 1.25)
    t = np.clip(t * gain, 0, 1)
    if rng.random() < 0.5:  # shadow overlay
        h, w, _ = t.shape
        yy = np.linspace(0, 1, h)[:, None]
        grad = (yy * rng.uniform(0.2, 0.6)).astype(np.float32)
        t = np.clip(t * (1 - grad[..., None]), 0, 1)
    t = np.clip(t + rng.normal(0, 0.02, t.shape).astype(np.float32), 0, 1)
    return (torch.from_numpy(t).permute(2, 0, 1) * 255).round().to(torch.uint8)


def build_pool(df, n, rng):
    out = []
    for _, row in df.sample(n=n, random_state=int(rng.integers(1e9))).iterrows():
        img = Image.open(row["filepath"]).convert("RGB")
        out.append(augment_one(img, rng))
    return torch.stack(out)


def _update_chunked(m, imgs, real, chunk=50):
    for i in range(0, imgs.shape[0], chunk):
        m.update(imgs[i : i + chunk], real=real)


def kid_fid(gen, real, device, subset_size=100, subsets=50):
    k = KernelInceptionDistance(subset_size=subset_size, subsets=subsets, normalize=False).to(device)
    _update_chunked(k, real, True); _update_chunked(k, gen, False)
    km, ks = k.compute(); del k; torch.cuda.empty_cache()
    f = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
    _update_chunked(f, real, True); _update_chunked(f, gen, False)
    fid = float(f.compute()); del f; torch.cuda.empty_cache()
    return {"KID_mean": float(km), "KID_std": float(ks), "FID": fid}


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(args.seed)
    train = pd.read_csv(args.train_csv)
    val = pd.read_csv(args.val_csv)
    pos = train[train["label"] == 1]
    neg = train[train["label"] == 0]

    gen_pos = build_pool(pos, args.n, rng).to(device)
    gen_neg = build_pool(neg, args.n, rng).to(device)
    real_pos = torch.stack([(TF(Image.open(f).convert("RGB")) * 255).round().to(torch.uint8)
                            for f in val[val["label"] == 1].head(args.n)["filepath"]]).to(device)
    real_neg = torch.stack([(TF(Image.open(f).convert("RGB")) * 255).round().to(torch.uint8)
                            for f in val[val["label"] == 0].head(args.n)["filepath"]]).to(device)

    res = {"seed": args.seed, "n": args.n,
           "pos": kid_fid(gen_pos, real_pos, device, args.subset_size, args.subsets),
           "neg": kid_fid(gen_neg, real_neg, device, args.subset_size, args.subsets)}
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(args.out_dir) / "classical_aug_metrics.json", "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train_csv", default="data/manifests/subset_seed_1000_balanced.csv")
    p.add_argument("--val_csv", default="data/manifests/val_locked_1000_balanced.csv")
    p.add_argument("--out_dir", default="experiments/EXP_004_classical_aug")
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--subset_size", type=int, default=100)
    p.add_argument("--subsets", type=int, default=50)
    main(p.parse_args())

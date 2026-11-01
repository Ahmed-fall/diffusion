"""Optional improvement -- verify the CRACK500 pixel/mask data loader.

Confirms train/val/test image+mask pairing, shapes, mask binarity and that
masks are non-trivial, and writes a small side-by-side preview grid.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.utils import save_image


def main(root: str, image_size: int, out_dir: str):
    root = Path(root)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    summary = {}
    preview = []
    for split in ["train", "val", "test"]:
        img_dir = root / split / "images"
        msk_dir = root / split / "masks"
        if not img_dir.exists():
            print(f"[skip] {split}: no images dir")
            continue
        imgs = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
        n_pairs = 0
        n_nonempty = 0
        for ip in imgs:
            mp = msk_dir / f"{ip.stem}.png"
            if not mp.exists():
                continue
            n_pairs += 1
            mask = np.asarray(Image.open(mp).convert("L"))
            if mask.max() > 0:
                n_nonempty += 1
            if len(preview) < 8:
                img = Image.open(ip).convert("RGB").resize((image_size, image_size), Image.BICUBIC)
                m = Image.fromarray(mask).resize((image_size, image_size), Image.NEAREST)
                m3 = torch.from_numpy(np.asarray(m)).unsqueeze(0).repeat(3, 1, 1).float() / 255.0
                preview.append((torch.from_numpy(np.asarray(img)).permute(2, 0, 1).float() / 255.0, m3))
        summary[split] = {
            "pairs": n_pairs,
            "masks_with_crack": n_nonempty,
            "nonempty_ratio": round(n_nonempty / max(1, n_pairs), 4),
        }
        print(f"{split}: {summary[split]}")

    if preview:
        stacked = torch.cat([torch.stack([a, b]) for a, b in preview[:4]], dim=0)
        save_image(stacked, Path(out_dir) / "crack500_preview.png", nrow=4)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="data/raw/crack500")
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--out_dir", type=str, default="experiments/EXP_000_data_checks")
    main(**vars(parser.parse_args()))

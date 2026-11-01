"""Phase 1C -- Day 2 Autoencoder Reconstruction Gate.

Tests whether the MIT-licensed (4.9 MB) madebyollin/taesd autoencoder preserves
concrete crack geometry at 256x256. Writes a side-by-side reconstruction grid
to <out_dir>/taesd_recon_grid.png and prints PSNR / SSIM.

Latents use the AutoencoderTiny scaling convention: encode input in [-1, 1]
then multiply by `scaling_factor`; decode after dividing by the same factor.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from diffusers import AutoencoderTiny
from PIL import Image
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchvision import transforms
from torchvision.utils import save_image


def verify_taesd_on_cracks(manifest_csv: str, out_dir: str, device: str = "cuda", n: int = 100):
    vae = AutoencoderTiny.from_pretrained("madebyollin/taesd", torch_dtype=torch.float32).to(device)
    vae.eval()
    scaling = getattr(vae.config, "scaling_factor", 1.0)
    print(f"TAESD scaling_factor={scaling}  params={sum(p.numel() for p in vae.parameters()):,}")

    df = pd.read_csv(manifest_csv)
    pos_df = df[df["label"] == 1].head(n)

    tf = transforms.Compose(
        [
            transforms.Resize(
                (256, 256), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True
            ),
            transforms.ToTensor(),
        ]
    )

    psnr_metric = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)

    rows = []
    with torch.no_grad():
        for _, row in pos_df.iterrows():
            img = Image.open(row["filepath"]).convert("RGB")
            x = tf(img).unsqueeze(0).to(device)
            x_norm = x * 2.0 - 1.0
            latents = vae.encode(x_norm).latents * scaling
            recon_norm = vae.decode(latents / scaling).sample
            recon = ((recon_norm + 1.0) / 2.0).clamp(0.0, 1.0)
            psnr_metric.update(recon, x)
            ssim_metric.update(recon, x)
            if len(rows) < 8:
                rows.append(torch.cat([x, recon], dim=0)[0:1])

    psnr = psnr_metric.compute().item()
    ssim = ssim_metric.compute().item()
    print(f"TAESD 256x256 Crack Reconstruction | PSNR: {psnr:.2f} dB | SSIM: {ssim:.4f}")

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    grid = torch.cat(rows[:4], dim=0) if rows else None
    if grid is not None:
        save_image(grid, Path(out_dir) / "taesd_recon_pairs.png", nrow=2)
    return {"psnr": psnr, "ssim": ssim, "scaling_factor": scaling}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest_csv", type=str, default="data/manifests/val_locked_1000_balanced.csv")
    parser.add_argument("--out_dir", type=str, default="experiments/EXP_000_taesd_gate")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--n", type=int, default=100)
    args = parser.parse_args()
    verify_taesd_on_cracks(args.manifest_csv, args.out_dir, args.device, args.n)

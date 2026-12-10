"""Phase 1D -- EXP-003: Tiny-LDM + frozen TAESD (256x256 latent diffusion).

Pre-caches 4x32x32 latents of the seed subset at 256x256 using the frozen
madebyollin/taesd encoder, trains a compact latent UNet2DModel, and samples by
decoding predicted latents through the frozen TAESD decoder.

Stage-1 (EXP-003b) additions:
  * --snr_gamma      Min-SNR-gamma per-sample epsilon-MSE weighting;
  * --edge_loss_weight  Sobel-gradient L1 aux loss between the decoded
    x0-hat image and the (precomputed) decoded x0 target, gated to
    t < --edge_t_threshold (x0 recon: (z_t - sqrt(1-a)*eps)/sqrt(a));
  * --resume_from    warm continuation from an EXP-003 checkpoint
    (weights + EMA + optimizer state, LR schedule continues from that step).

Controlled comparison against EXP-002 (pixel-space 128x128).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from diffusers import AutoencoderTiny, DDIMScheduler, DDPMScheduler, UNet2DModel
from diffusers.optimization import get_cosine_schedule_with_warmup
from diffusers.training_utils import EMAModel
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.utils import save_image


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


_SOBEL_X = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
_SOBEL_Y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3)


def _sobel_mag(x):
    """Depthwise Sobel gradient-magnitude on a (N,1,H,W) grayscale map."""
    kx = _SOBEL_X.to(x.device, x.dtype).expand(1, 1, 3, 3)
    ky = _SOBEL_Y.to(x.device, x.dtype).expand(1, 1, 3, 3)
    gx = F.conv2d(x, kx, padding=1)
    gy = F.conv2d(x, ky, padding=1)
    return torch.sqrt(gx * gx + gy * gy + 1e-12)


def _decode_to_unit(vae, z_scaled, chunk=8):
    imgs = []
    for i in range(0, z_scaled.shape[0], chunk):
        d = vae.decode(z_scaled[i : i + chunk]).sample
        imgs.append(((d + 1) / 2).clamp(0, 1))
    return torch.cat(imgs, 0)


class LatentCrackDataset(Dataset):
    def __init__(self, latents, labels, edges=None, hflip=True):
        self.latents = latents
        self.labels = labels
        self.edges = edges  # (N,1,256,256) fp16 grayscale sobel-mag targets or None
        self.hflip = hflip

    def __len__(self):
        return self.latents.shape[0]

    def __getitem__(self, idx):
        z = self.latents[idx]
        e = self.edges[idx] if self.edges is not None else None
        if self.hflip:
            if random.random() < 0.5:
                z = torch.flip(z, dims=[2])
                if e is not None:
                    e = torch.flip(e, dims=[2])   # W axis
            if random.random() < 0.5:
                z = torch.flip(z, dims=[1])
                if e is not None:
                    e = torch.flip(e, dims=[1])   # H axis
        return z, int(self.labels[idx]), e if e is not None else torch.zeros(1)


@torch.no_grad()
def cache_latents(df, vae, image_size, device, cache_path):
    if Path(cache_path).exists():
        obj = torch.load(cache_path, map_location="cpu", weights_only=False)
        print(f"Loaded latent cache {cache_path}: {tuple(obj['latents'].shape)}")
        return obj["latents"], obj["labels"]
    tf = transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
        transforms.ToTensor(),
    ])
    scaling = getattr(vae.config, "scaling_factor", 1.0)
    lat, lab = [], []
    for _, row in df.iterrows():
        img = Image.open(row["filepath"]).convert("RGB")
        x = tf(img).unsqueeze(0).to(device)
        z = vae.encode(x * 2.0 - 1.0).latents * scaling
        lat.append(z.squeeze(0).to(torch.float16).cpu())
        lab.append(int(row["label"]))
    obj = {"latents": torch.stack(lat), "labels": torch.tensor(lab, dtype=torch.long)}
    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, cache_path)
    print(f"Cached {tuple(obj['latents'].shape)} -> {cache_path}")
    return obj["latents"], obj["labels"]


def build_latent_unet(latent_size=32, channels=4):
    return UNet2DModel(
        sample_size=latent_size,
        in_channels=channels,
        out_channels=channels,
        layers_per_block=2,
        block_out_channels=(64, 128, 256),
        down_block_types=("DownBlock2D", "AttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "AttnUpBlock2D", "UpBlock2D"),
        num_class_embeds=2,
    )


@torch.no_grad()
def sample_grid(unet, ema, vae, scheduler_config, step, out_dir, latent_size, scaling, steps, seed, device):
    ema.store(unet.parameters()); ema.copy_to(unet.parameters())
    unet.eval()
    ddim = DDIMScheduler.from_config(scheduler_config)
    ddim.set_timesteps(steps, device=device)
    gen = torch.Generator(device=device).manual_seed(seed)
    labels = torch.tensor([0] * 8 + [1] * 8, device=device)
    z = torch.randn((16, unet.config.in_channels, latent_size, latent_size), generator=gen, device=device)
    t0 = time.perf_counter()
    for t in ddim.timesteps:
        tb = torch.full((16,), t, device=device, dtype=torch.long)
        z = ddim.step(unet(z, tb, class_labels=labels).sample, t, z).prev_sample
    torch.cuda.synchronize()
    lat_ms = (time.perf_counter() - t0) * 1000 / 16
    imgs = ((vae.decode(z / scaling).sample + 1) / 2).clamp(0, 1)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    save_image(imgs, Path(out_dir) / f"samples_step_{step:06d}.png", nrow=8)
    unet.train()
    return lat_ms


def train(args):
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.output_dir)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out_dir / "samples").mkdir(parents=True, exist_ok=True)

    vae = AutoencoderTiny.from_pretrained("madebyollin/taesd", torch_dtype=torch.float32).to(device).eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    scaling = getattr(vae.config, "scaling_factor", 1.0)

    df = pd.read_csv(args.train_csv)
    latents, labels = cache_latents(df, vae, args.image_size, device, args.latent_cache)
    latent_size = latents.shape[-1]
    print(f"latent shape {tuple(latents.shape)} latent_size={latent_size}")

    # Precompute decoded-x0 grayscale Sobel targets once (no grad) if edge loss on
    edge_targets = None
    if args.edge_loss_weight > 0:
        edge_targets = []
        for i in range(0, latents.shape[0], 16):
            z = latents[i : i + 16].to(torch.float32).to(device)
            img = _decode_to_unit(vae, z / scaling, chunk=8)
            gray = img.mean(dim=1, keepdim=True)
            edge_targets.append(_sobel_mag(gray).to(torch.float16).cpu())
        edge_targets = torch.cat(edge_targets, dim=0)
        print(f"edge targets {tuple(edge_targets.shape)} mean={edge_targets.float().mean():.4f}")

    ds = LatentCrackDataset(latents, labels, edges=edge_targets)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)

    unet = build_latent_unet(latent_size, channels=latents.shape[1]).to(device)
    total_params = sum(p.numel() for p in unet.parameters())
    print(f"Latent UNet params: {total_params:,}")

    noise_scheduler = DDPMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2", prediction_type="epsilon")
    ema = EMAModel(unet.parameters(), decay=0.9995, use_ema_warmup=True, inv_gamma=1.0, power=0.75)
    ema.to(device)
    optimizer = torch.optim.AdamW(unet.parameters(), lr=args.lr, weight_decay=1e-4)

    start_step = 0
    if args.resume_from:
        ck = torch.load(args.resume_from, map_location=device, weights_only=False)
        unet.load_state_dict(ck["unet_state_dict"])
        ema.load_state_dict(ck["ema_state_dict"])
        if "optimizer_state_dict" in ck:
            optimizer.load_state_dict(ck["optimizer_state_dict"])
        else:
            print("checkpoint has no optimizer state -> fresh AdamW (warm restart)")
        start_step = int(ck["step"])
        print(f"Resumed from {args.resume_from} at step {start_step}")

    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer, (0 if start_step > 0 else args.warmup_steps),
        max(1, args.max_steps - start_step))

    ac = noise_scheduler.alphas_cumprod.clamp_min(1e-10).to(device)
    sqrt_ac = ac.sqrt()
    sqrt_om = (1.0 - ac).sqrt()
    snr = ac / (1.0 - ac)

    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
    scaler = (torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16 and torch.cuda.is_available()))
              if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler")
              else torch.cuda.amp.GradScaler(enabled=(amp_dtype == torch.float16 and torch.cuda.is_available())))

    step = start_step
    start = time.time()
    log = open(out_dir / "training_log.jsonl", "a")
    unet.train()
    while step < args.max_steps:
        for lat, lab, e_tgt in loader:
            lat = lat.to(device, dtype=torch.float32); lab = lab.to(device)
            noise = torch.randn_like(lat)
            t = torch.randint(0, 1000, (lat.shape[0],), device=device).long()
            xt = noise_scheduler.add_noise(lat, noise, t)
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                pred = unet(xt, t, class_labels=lab).sample
            if args.snr_gamma > 0:
                per = ((pred.float() - noise) ** 2).mean(dim=(1, 2, 3))
                t_snr = snr[t]
                wsnr = t_snr.clamp(max=args.snr_gamma) / t_snr
                loss = (wsnr * per).mean()
            else:
                loss = F.mse_loss(pred.float(), noise)
            if args.edge_loss_weight > 0 and edge_targets is not None:
                x0hat = (xt - sqrt_om[t].view(-1, 1, 1, 1) * pred.float()) \
                        / sqrt_ac[t].view(-1, 1, 1, 1)
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    img_hat = _decode_to_unit(vae, x0hat / scaling, chunk=8)
                g_hat = _sobel_mag(img_hat.float().mean(dim=1, keepdim=True))
                edge = (g_hat - e_tgt.to(device).float()).abs().mean(dim=(1, 2, 3))
                gate = (t.float() < args.edge_t_threshold).float()
                loss = loss + args.edge_loss_weight * ((gate * edge).sum() / gate.sum().clamp_min(1.0))
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
            scaler.step(optimizer); scaler.update(); lr_scheduler.step(); ema.step(unet.parameters())
            step += 1
            if step % args.log_every == 0:
                log.write(json.dumps({"step": step, "loss": round(loss.item(), 5),
                                      "elapsed_sec": round(time.time() - start, 1)}) + "\n"); log.flush()
            if step % args.save_every == 0 or step == args.max_steps:
                lat_ms = sample_grid(unet, ema, vae, noise_scheduler.config, step, out_dir / "samples",
                                     latent_size, scaling, args.num_inference_steps, args.seed, device)
                torch.save({"step": step, "unet_state_dict": unet.state_dict(),
                            "ema_state_dict": ema.state_dict(), "args": vars(args),
                            "scaling_factor": scaling, "latent_size": latent_size,
                            "total_params": total_params, "sample_latency_ms": lat_ms},
                           out_dir / "checkpoints" / f"ckpt_step_{step:06d}.pt")
                print(f"[step {step}] loss={loss.item():.4f} latent_latency={lat_ms:.1f} ms/img")
            if step >= args.max_steps:
                break
    log.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train_csv", default="data/manifests/subset_seed_1000_balanced.csv")
    p.add_argument("--output_dir", default="experiments/EXP_003_latent_tiny_ldm")
    p.add_argument("--latent_cache", default="data/manifests/taesd_latents_seed_1000_256.pt")
    p.add_argument("--image_size", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup_steps", type=int, default=500)
    p.add_argument("--max_steps", type=int, default=15000)
    p.add_argument("--save_every", type=int, default=2500)
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--num_inference_steps", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--snr_gamma", type=float, default=0.0)
    p.add_argument("--edge_loss_weight", type=float, default=0.0)
    p.add_argument("--edge_t_threshold", type=int, default=250)
    p.add_argument("--resume_from", type=str, default="")
    train(p.parse_args())

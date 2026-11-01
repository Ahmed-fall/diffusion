"""Phase 1C/1D -- Compact class-conditioned pixel-space DDPM baseline.

Adaptations vs the Deliverable 5 draft (see configs/hardware_manifest.yaml DEV-02/03,
configs/assumptions_register.yaml OVR-02/03):
  * bf16 autocast instead of fp16 GradScaler (Blackwell/sm_120);
  * optional gradient accumulation and an automatic batch-size fallback that
    probes a dummy step and halves the batch with grad_accum=2 on OOM;
  * logs peak VRAM and per-sample sampling latency;
  * deterministic seeding + bit-exact checkpoint reload.

Produces checkpoints, a JSONL training log and sample grids.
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
from diffusers import DDIMScheduler, DDPMScheduler, UNet2DModel
from diffusers.optimization import get_cosine_schedule_with_warmup
from diffusers.training_utils import EMAModel
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.utils import save_image


def set_deterministic_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class CrackManifestDataset(Dataset):
    def __init__(self, csv_path: str, image_size: int = 128, augment: bool = True):
        self.df = pd.read_csv(csv_path)
        tf_list = [
            transforms.Resize(
                (image_size, image_size),
                interpolation=transforms.InterpolationMode.BICUBIC,
                antialias=True,
            )
        ]
        if augment:
            tf_list.extend(
                [transforms.RandomHorizontalFlip(p=0.5), transforms.RandomVerticalFlip(p=0.5)]
            )
        tf_list.extend(
            [
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ]
        )
        self.transform = transforms.Compose(tf_list)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["filepath"]).convert("RGB")
        return self.transform(img), int(row["label"])


def build_compact_unet(image_size: int = 128, in_channels: int = 3) -> UNet2DModel:
    return UNet2DModel(
        sample_size=image_size,
        in_channels=in_channels,
        out_channels=in_channels,
        layers_per_block=2,
        block_out_channels=(64, 128, 256, 256),
        down_block_types=("DownBlock2D", "DownBlock2D", "AttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "AttnUpBlock2D", "UpBlock2D", "UpBlock2D"),
        num_class_embeds=2,
    )


def _probe_batch_fits(unet, noise_scheduler, batch_size, image_size, device, accum):
    """Return (batch_size, accum) that fits a dummy fwd/bwd, halving on OOM."""
    while batch_size >= 2:
        try:
            x = torch.randn(batch_size, 3, image_size, image_size, device=device)
            labels = torch.randint(0, 2, (batch_size,), device=device)
            t = torch.randint(0, 1000, (batch_size,), device=device).long()
            noise = torch.randn_like(x)
            xt = noise_scheduler.add_noise(x, noise, t)
            unet.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                pred = unet(xt, t, class_labels=labels).sample
                loss = F.mse_loss(pred.float(), noise)
            loss.backward()
            unet.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            print(f"[probe] batch_size={batch_size} fits (accum={accum}).")
            return batch_size, accum
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"[probe] batch_size={batch_size} OOM -> retry.")
            batch_size //= 2
            accum *= 2
    raise RuntimeError("Could not fit even batch_size=2; reduce image_size or model width.")


@torch.no_grad()
def sample_validation_grid(
    unet, ema, noise_scheduler, step, out_dir, image_size, num_steps, seed, device
):
    ema.store(unet.parameters())
    ema.copy_to(unet.parameters())
    was_training = unet.training
    unet.eval()

    ddim = DDIMScheduler.from_config(noise_scheduler.config)
    ddim.set_timesteps(num_steps, device=device)

    gen = torch.Generator(device=device).manual_seed(seed)
    labels = torch.tensor([0] * 8 + [1] * 8, dtype=torch.long, device=device)
    x = torch.randn((16, 3, image_size, image_size), generator=gen, device=device)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for t in ddim.timesteps:
        t_batch = torch.full((16,), t, device=device, dtype=torch.long)
        noise_pred = unet(x, t_batch, class_labels=labels).sample
        x = ddim.step(noise_pred, t, x).prev_sample
    end.record()
    torch.cuda.synchronize()
    latency_ms_per_img = start.elapsed_time(end) / 16.0

    imgs = (x.clamp(-1.0, 1.0) + 1.0) / 2.0
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    save_image(imgs, Path(out_dir) / f"samples_step_{step:06d}.png", nrow=8)

    ema.restore(unet.parameters())
    if was_training:
        unet.train()
    return latency_ms_per_img


_SOBEL_X = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
_SOBEL_Y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3)


def _sobel_mag(x):
    """Differentiable Sobel gradient-magnitude, depthwise, fp32 in/out."""
    c = x.shape[1]
    kx = _SOBEL_X.to(x.device, x.dtype).expand(c, 1, 3, 3)
    ky = _SOBEL_Y.to(x.device, x.dtype).expand(c, 1, 3, 3)
    gx = F.conv2d(x, kx, padding=1, groups=c)
    gy = F.conv2d(x, ky, padding=1, groups=c)
    return torch.sqrt(gx * gx + gy * gy + 1e-12)


def train(args):
    set_deterministic_seed(args.seed)
    out_dir = Path(args.output_dir)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out_dir / "samples").mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = CrackManifestDataset(args.train_csv, image_size=args.image_size, augment=True)
    print(f"Train subset: {len(dataset)} images from {args.train_csv}")

    unet = build_compact_unet(args.image_size).to(device)
    total_params = sum(p.numel() for p in unet.parameters())
    print(f"Initialized Compact UNet2DModel | Total Parameters: {total_params:,}")

    noise_scheduler = DDPMScheduler(
        num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2", prediction_type="epsilon"
    )

    # Min-SNR weighting + Sobel-edge aux loss state (Stage-1 fix, EXP-002b)
    ac = noise_scheduler.alphas_cumprod.clamp_min(1e-10).to(device)
    sqrt_ac = ac.sqrt()
    sqrt_om = (1.0 - ac).sqrt()
    snr = ac / (1.0 - ac)

    batch_size, grad_accum = args.batch_size, args.grad_accum
    if args.auto_batch and device == "cuda":
        batch_size, grad_accum = _probe_batch_fits(
            unet, noise_scheduler, batch_size, args.image_size, device, grad_accum
        )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    steps_per_epoch = max(1, len(loader) // grad_accum)
    print(f"batch_size={batch_size} grad_accum={grad_accum} steps/epoch={steps_per_epoch}")

    ema = EMAModel(
        unet.parameters(), decay=0.9995, use_ema_warmup=True, inv_gamma=1.0, power=0.75
    )
    ema.to(device)

    optimizer = torch.optim.AdamW(unet.parameters(), lr=args.lr, weight_decay=1e-4)

    start_step = 0
    if args.resume_from:
        ck = torch.load(args.resume_from, map_location=device, weights_only=False)
        unet.load_state_dict(ck["unet_state_dict"])
        ema.load_state_dict(ck["ema_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        start_step = int(ck["step"])
        print(f"Resumed from {args.resume_from} at step {start_step}")

    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=(0 if start_step > 0 else args.warmup_steps),
        num_training_steps=max(1, args.max_steps - start_step),
    )

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.precision]
    use_autocast = dtype in (torch.bfloat16, torch.float16)
    scaler = torch.cuda.amp.GradScaler(enabled=(dtype == torch.float16))

    step = start_step
    micro = 0
    start_time = time.time()
    log_file = open(out_dir / "training_log.jsonl", "a")
    unet.train()

    while step < args.max_steps:
        for clean_images, labels in loader:
            clean_images = clean_images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            bsz = clean_images.shape[0]

            noise = torch.randn_like(clean_images)
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps, (bsz,), device=device
            ).long()
            noisy_images = noise_scheduler.add_noise(clean_images, noise, timesteps)

            with torch.autocast(device_type="cuda", dtype=dtype, enabled=use_autocast):
                noise_pred = unet(noisy_images, timesteps, class_labels=labels).sample

            if args.snr_gamma > 0 or args.edge_loss_weight > 0:
                per = ((noise_pred.float() - noise) ** 2).mean(dim=(1, 2, 3))
                if args.snr_gamma > 0:
                    t_snr = snr[timesteps]
                    wsnr = t_snr.clamp(max=args.snr_gamma) / t_snr
                    loss = (wsnr * per).mean() / grad_accum
                else:
                    loss = per.mean() / grad_accum
                if args.edge_loss_weight > 0:
                    x0hat = (noisy_images.float()
                             - sqrt_om[timesteps].view(-1, 1, 1, 1) * noise_pred.float()) \
                            / sqrt_ac[timesteps].view(-1, 1, 1, 1)
                    edge = (_sobel_mag(x0hat)
                            - _sobel_mag(clean_images.float())).abs().mean(dim=(1, 2, 3))
                    gate = (timesteps.float() < args.edge_t_threshold).float()
                    edge = (gate * edge).sum() / gate.sum().clamp_min(1.0)
                    loss = loss + args.edge_loss_weight * edge / grad_accum
            else:
                loss = F.mse_loss(noise_pred.float(), noise) / grad_accum

            scaler.scale(loss).backward()
            micro += 1

            if micro % grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                lr_scheduler.step()
                ema.step(unet.parameters())
                step += 1

                if step % args.log_every == 0:
                    vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
                    rec = {
                        "step": step,
                        "loss": round(loss.item() * grad_accum, 5),
                        "lr": lr_scheduler.get_last_lr()[0],
                        "vram_gb": round(vram_gb, 3),
                        "elapsed_sec": round(time.time() - start_time, 1),
                    }
                    log_file.write(json.dumps(rec) + "\n")
                    log_file.flush()

                if step % args.save_every == 0 or step == args.max_steps:
                    lat_ms = sample_validation_grid(
                        unet, ema, noise_scheduler, step, out_dir / "samples",
                        args.image_size, args.num_inference_steps, args.seed, device,
                    )
                    ckpt_path = out_dir / "checkpoints" / f"ckpt_step_{step:06d}.pt"
                    torch.save(
                        {
                            "step": step,
                            "unet_state_dict": unet.state_dict(),
                            "ema_state_dict": ema.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "args": vars(args),
                            "total_params": total_params,
                            "sample_latency_ms": lat_ms,
                        },
                        ckpt_path,
                    )
                    print(f"[step {step}] ckpt saved | loss={loss.item()*grad_accum:.4f} "
                          f"| sample_latency={lat_ms:.1f} ms/img")

                if step >= args.max_steps:
                    break

    log_file.close()
    print("Training complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", type=str, default="data/manifests/subset_seed_1000_balanced.csv")
    parser.add_argument("--output_dir", type=str, default="experiments/EXP_002_baseline_pixel_128")
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--auto_batch", action="store_true", default=True)
    parser.add_argument("--no_auto_batch", dest="auto_batch", action="store_false")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup_steps", type=int, default=500)
    parser.add_argument("--max_steps", type=int, default=15000)
    parser.add_argument("--save_every", type=int, default=2500)
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--num_inference_steps", type=int, default=20)
    parser.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--snr_gamma", type=float, default=0.0,
                        help="Min-SNR-gamma weighting (0 disables); e.g. 5.0")
    parser.add_argument("--edge_loss_weight", type=float, default=0.0,
                        help="Sobel-edge L1 aux loss weight at t<edge_t_threshold")
    parser.add_argument("--edge_t_threshold", type=int, default=250)
    parser.add_argument("--resume_from", type=str, default="",
                        help="checkpoint to resume weights/EMA/optimizer from")
    train(parser.parse_args())

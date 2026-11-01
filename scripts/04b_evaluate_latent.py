"""Phase 1E (EXP-003) -- full evaluation of a Tiny-LDM checkpoint.

Loads an EXP-003 latent checkpoint, generates 500 positive + 500 negative
latents, decodes through frozen TAESD to 256x256 and measures:
  * KID/FID at native 256x256 AND bicubic-downsampled 128x128 (apples-to-apples
    with the EXP-002 pixel flow and the Phase 1 128x128 reference band);
  * fixed IC-LPIPS, memorization (d1/d2 + SSIM_nearest), morphology, latency
    (latent-only and end-to-end UNet+TAESD ms/img) at 256x256.

Fixed latent helpers (build_latent_stack / sample_latent_batch /
make_latent_scheduler) are shared with scripts/07_sampler_ablation.py.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from diffusers import AutoencoderTiny, DDIMScheduler, DDPMScheduler, DPMSolverMultistepScheduler, UNet2DModel
from diffusers.training_utils import EMAModel
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image

_spec = importlib.util.spec_from_file_location("eval04", Path(__file__).with_name("04_evaluate_phase1.py"))
eval04 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eval04)

TF256 = transforms.Compose([
    transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
    transforms.ToTensor(),
])


def build_latent_unet(latent_size=32, channels=4):
    return UNet2DModel(
        sample_size=latent_size, in_channels=channels, out_channels=channels,
        layers_per_block=2, block_out_channels=(64, 128, 256),
        down_block_types=("DownBlock2D", "AttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "AttnUpBlock2D", "UpBlock2D"),
        num_class_embeds=2,
    )


def build_latent_stack(ckpt_path, device):
    """Returns (unet_ema_loaded, ckpt, vae, latent_size, scaling)."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    latent_size = ckpt["latent_size"]
    scaling = ckpt["scaling_factor"]
    unet = build_latent_unet(latent_size, channels=4).to(device)
    ema = EMAModel(unet.parameters(), decay=0.9995, use_ema_warmup=True, inv_gamma=1.0, power=0.75)
    ema.load_state_dict(ckpt["ema_state_dict"])
    ema.copy_to(unet.parameters())
    unet.eval()
    vae = AutoencoderTiny.from_pretrained("madebyollin/taesd", torch_dtype=torch.float32).to(device).eval()
    return unet, ckpt, vae, latent_size, scaling


def make_latent_scheduler(name, num_steps, device):
    """DDIM or fixed dpmsolver++ for the 4x32x32 latent space.
    thresholding stays off (latents are unbounded codec codes, not [0,1] images)."""
    base = dict(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2",
                prediction_type="epsilon")
    if name == "ddim":
        s = DDIMScheduler(clip_sample=True, **base)
    elif name == "dpm":
        order = 2 if num_steps >= 4 else 1
        s = DPMSolverMultistepScheduler.from_config(
            DDPMScheduler(**base).config,
            algorithm_type="dpmsolver++",
            solver_order=order,
            timestep_spacing="trailing",
            final_sigmas_type="sigma_min",
        )
    else:
        raise ValueError(f"unknown sampler {name}")
    s.set_timesteps(num_steps, device=device)
    return s


@torch.no_grad()
def sample_latent_batch(unet, scheduler, latent_size, label, n, seed, device, batch=128):
    """scheduler must already have set_timesteps applied. Returns (n,4,H,W)."""
    gen = torch.Generator(device=device).manual_seed(seed)
    out, done = [], 0
    while done < n:
        b = min(batch, n - done)
        z = torch.randn((b, 4, latent_size, latent_size), generator=gen, device=device)
        labels = torch.full((b,), label, device=device, dtype=torch.long)
        scheduler.set_timesteps(len(scheduler.timesteps), device=device)
        for t in scheduler.timesteps:
            tb = torch.full((b,), t, device=device, dtype=torch.long)
            z = scheduler.step(unet(z, tb, class_labels=labels).sample, t, z).prev_sample
        out.append(z)
        done += b
    return torch.cat(out)


@torch.no_grad()
def decode(vae, z, scaling, chunk=64):
    imgs = []
    for i in range(0, z.shape[0], chunk):
        d = vae.decode(z[i : i + chunk] / scaling).sample
        imgs.append(((d + 1) / 2).clamp(0, 1))
    return torch.cat(imgs)


def downsample_128(img01):
    return F.interpolate(img01, size=(128, 128), mode="bicubic", antialias=True).clamp(0, 1)


def load_real_256(df, device):
    imgs = [(TF256(Image.open(fp).convert("RGB")) * 255).round().to(torch.uint8) for fp in df["filepath"]]
    return torch.stack(imgs).to(device)


@torch.no_grad()
def latency_profile_latent(unet, vae, scheduler_name, steps, latent_size, scaling, device,
                           warmup=3, iters=20, batch=16):
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    sched = make_latent_scheduler(scheduler_name, steps, device)
    def _run(e2e: bool):
        z0 = torch.randn((batch, 4, latent_size, latent_size), device=device)
        lb = torch.ones((batch,), device=device, dtype=torch.long)
        sched.set_timesteps(steps, device=device)
        z = z0
        for t in sched.timesteps:
            tb = torch.full((batch,), t, device=device, dtype=torch.long)
            z = sched.step(unet(z, tb, class_labels=lb).sample, t, z).prev_sample
        if e2e:
            _ = ((vae.decode(z / scaling).sample + 1) / 2).clamp(0, 1)
    for _ in range(warmup):
        _run(True)
    lat, e2e = [], []
    for _ in range(iters):
        s0 = torch.cuda.Event(enable_timing=True); s1 = torch.cuda.Event(enable_timing=True)
        s2 = torch.cuda.Event(enable_timing=True); s3 = torch.cuda.Event(enable_timing=True)
        s0.record(); _run(False); s1.record()
        s2.record(); _run(True); s3.record()
        torch.cuda.synchronize()
        lat.append(s0.elapsed_time(s1) / batch)
        e2e.append(s2.elapsed_time(s3) / batch)
    return {
        "ms_per_img_b16_latent": float(sum(lat) / len(lat)),
        "ms_per_img_b16_e2e": float(sum(e2e) / len(e2e)),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
    }


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    unet, ckpt, vae, latent_size, scaling = build_latent_stack(args.checkpoint, device)
    total_params = sum(p.numel() for p in unet.parameters())
    vae_params = sum(p.numel() for p in vae.parameters())
    print(f"Loaded step={ckpt['step']} latent_unet={total_params:,} taesd={vae_params:,}")

    torch.manual_seed(12345)
    sched = make_latent_scheduler(args.sampler, args.num_inference_steps, device)
    t0 = time.perf_counter()
    zpos = sample_latent_batch(unet, sched, latent_size, 1, args.n_per_class, 12345, device)
    zneg = sample_latent_batch(unet, make_latent_scheduler(args.sampler, args.num_inference_steps, device),
                               latent_size, 0, args.n_per_class, 12345, device)
    gen_ms = (time.perf_counter() - t0) * 1000 / (2 * args.n_per_class)

    gpos = (decode(vae, zpos, scaling) * 255).round().to(torch.uint8)
    gneg = (decode(vae, zneg, scaling) * 255).round().to(torch.uint8)
    save_image(gpos.float() / 255, out_dir / "generated_pos.png", nrow=16)
    save_image(gneg.float() / 255, out_dir / "generated_neg.png", nrow=16)

    val = pd.read_csv(args.val_csv)
    train = pd.read_csv(args.train_csv)
    real_pos_256 = load_real_256(val[val["label"] == 1].head(args.n_per_class), device)
    real_neg_256 = load_real_256(val[val["label"] == 0].head(args.n_per_class), device)
    train_pos_256 = load_real_256(train[train["label"] == 1].head(args.n_per_class), device)

    gpos_f = gpos.float() / 255.0
    results = {
        "checkpoint": args.checkpoint,
        "step": ckpt["step"],
        "sampler": args.sampler,
        "num_inference_steps": args.num_inference_steps,
        "seed": 12345,
        "total_params": total_params,
        "vae_params": vae_params,
        "resolution": 256,
        "gen_ms_per_img": round(gen_ms, 2),
    }

    if not args.skip_kid:
        results["pos_kid_fid_256"] = eval04.kid_fid(gpos, real_pos_256, device, args.subset_size, args.subsets)
        results["neg_kid_fid_256"] = eval04.kid_fid(gneg, real_neg_256, device, args.subset_size, args.subsets)
        gpos_128 = (downsample_128(gpos_f) * 255).round().to(torch.uint8)
        gneg_128 = (downsample_128(gneg.float() / 255.0) * 255).round().to(torch.uint8)
        real_pos_128 = eval04.load_real_uint8(val[val["label"] == 1].head(args.n_per_class), device)
        real_neg_128 = eval04.load_real_uint8(val[val["label"] == 0].head(args.n_per_class), device)
        results["pos_kid_fid_128"] = eval04.kid_fid(gpos_128, real_pos_128, device, args.subset_size, args.subsets)
        results["neg_kid_fid_128"] = eval04.kid_fid(gneg_128, real_neg_128, device, args.subset_size, args.subsets)

    if not args.skip_heavy:
        results["pos_ic_lpips"] = eval04.ic_lpips(gpos, train_pos_256, device)
        results["pos_memorization"] = eval04.memorization(gpos, train_pos_256, device)
        results["morphology_real_pos"] = eval04.morphology_stats(real_pos_256.cpu().numpy())
        results["morphology_gen_pos"] = eval04.morphology_stats(gpos.cpu().numpy())
        pos128 = (downsample_128(gpos_f) * 255).round().to(torch.uint8)
        train_pos_128 = eval04.load_real_uint8(train[train["label"] == 1].head(args.n_per_class), device)
        results["pos_ic_lpips_128"] = eval04.ic_lpips(pos128, train_pos_128, device)
        results["pos_memorization_128"] = eval04.memorization(pos128, train_pos_128, device)

    lat = latency_profile_latent(unet, vae, args.sampler, args.num_inference_steps,
                                 latent_size, scaling, device)
    results["latency"] = lat

    with open(out_dir / "eval_metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--train_csv", default="data/manifests/subset_seed_1000_balanced.csv")
    p.add_argument("--val_csv", default="data/manifests/val_locked_1000_balanced.csv")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--n_per_class", type=int, default=500)
    p.add_argument("--sampler", choices=["ddim", "dpm"], default="ddim")
    p.add_argument("--num_inference_steps", type=int, default=20)
    p.add_argument("--subset_size", type=int, default=100)
    p.add_argument("--subsets", type=int, default=50)
    p.add_argument("--skip_heavy", action="store_true",
                   help="skip IC-LPIPS / memorization / morphology (keep KID/FID)")
    p.add_argument("--skip_kid", action="store_true", help="skip KID/FID entirely")
    main(p.parse_args())

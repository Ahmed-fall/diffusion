"""Phase 1E -- Initial evaluation protocol for a Phase 1 checkpoint.

Generates 500 synthetic Positive + 500 synthetic Negative images (fixed seed
12345) from a checkpoint's EMA weights, then measures six dimensions:
  1. KID (+ std) and FID against the locked validation split.
  2. IC-LPIPS intra-class perceptual diversity.
  3. Memorization: nearest-neighbour L2 ratio d1/d2 and nearest SSIM.
  4. Defect morphology: Otsu area fraction and connected-component counts.
  5. Human-rubric sampling sheet (50 images) for manual scoring.
  6. Hardware/latency profiling (params, ckpt size, peak VRAM, per-image ms).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler, DDPMScheduler, DPMSolverMultistepScheduler, UNet2DModel
from diffusers.training_utils import EMAModel
from PIL import Image
from skimage.filters import threshold_otsu
from skimage.measure import label
from skimage.morphology import binary_opening, disk
from torchmetrics.image import FrechetInceptionDistance, KernelInceptionDistance
from torchvision import transforms
from torchvision.utils import save_image

TF = transforms.Compose(
    [
        transforms.Resize((128, 128), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
        transforms.ToTensor(),
    ]
)


def build_compact_unet(image_size=128, in_channels=3):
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


def load_ema_unet(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    args = ckpt.get("args", {})
    image_size = args.get("image_size", 128)
    unet = build_compact_unet(image_size).to(device)
    ema = EMAModel(unet.parameters(), decay=0.9995, use_ema_warmup=True, inv_gamma=1.0, power=0.75)
    ema.load_state_dict(ckpt["ema_state_dict"])
    ema.copy_to(unet.parameters())
    unet.eval()
    return unet, ckpt, image_size


def make_scheduler(name, num_steps, device, is_pixel_space=True):
    base = dict(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2",
                prediction_type="epsilon")
    if name == "ddim":
        s = DDIMScheduler(clip_sample=True, **base)
    elif name == "dpm":
        # squaredcos_cap_v2 + epsilon: default final_sigmas_type="zero" divides by
        # alpha_t -> 0 at the leading step (KID ~0.47). dpmsolver++ with
        # sigma_min terminal sigma + trailing spacing + dynamic thresholding is
        # the stable configuration for the cosine epsilon schedule.
        s = DPMSolverMultistepScheduler.from_config(
            DDPMScheduler(**base).config,
            algorithm_type="dpmsolver++",
            solver_order=2,
            timestep_spacing="trailing",
            final_sigmas_type="sigma_min",
            thresholding=bool(is_pixel_space),
            dynamic_thresholding_ratio=0.995,
        )
    else:
        raise ValueError(f"unknown sampler {name}")
    s.set_timesteps(num_steps, device=device)
    return s


@torch.no_grad()
def generate(unet, scheduler, label, n, image_size, seed, device, batch=64):
    gen = torch.Generator(device=device).manual_seed(seed)
    out = []
    done = 0
    num_steps = len(scheduler.timesteps)
    while done < n:
        b = min(batch, n - done)
        x = torch.randn((b, 3, image_size, image_size), generator=gen, device=device)
        labels = torch.full((b,), label, device=device, dtype=torch.long)
        # Reset scheduler internal step_index per batch (stateful samplers such
        # as DPMSolverMultistep crash / drift otherwise).
        scheduler.set_timesteps(num_steps, device=device)
        for t in scheduler.timesteps:
            tb = torch.full((b,), t, device=device, dtype=torch.long)
            x = scheduler.step(unet(x, tb, class_labels=labels).sample, t, x).prev_sample
        out.append(((x.clamp(-1, 1) + 1) / 2 * 255).round().to(torch.uint8))
        done += b
    return torch.cat(out)


def load_real_uint8(df, device):
    imgs = [(TF(Image.open(fp).convert("RGB")) * 255).round().to(torch.uint8) for fp in df["filepath"]]
    return torch.stack(imgs).to(device)


def _update_chunked(metric, imgs, real, chunk=50):
    for i in range(0, imgs.shape[0], chunk):
        metric.update(imgs[i : i + chunk], real=real)


def kid_fid(gen_uint8, real_uint8, device, subset_size=100, subsets=50):
    res = {}
    gen_uint8 = gen_uint8.to(device)
    real_uint8 = real_uint8.to(device)
    k = KernelInceptionDistance(subset_size=subset_size, subsets=subsets, normalize=False).to(device)
    _update_chunked(k, real_uint8, True)
    _update_chunked(k, gen_uint8, False)
    km, ks = k.compute()
    res["KID_mean"] = float(km)
    res["KID_std"] = float(ks)
    del k
    torch.cuda.empty_cache()
    f = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
    _update_chunked(f, real_uint8, True)
    _update_chunked(f, gen_uint8, False)
    res["FID"] = float(f.compute())
    del f
    torch.cuda.empty_cache()
    return res


def _lpips_net(device):
    import lpips as lpips_lib

    net = lpips_lib.LPIPS(net="alex").to(device).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def _lpips_calib_sqrt(lpm):
    """Per-layer sqrt(|w|) of the 1x1 LPIPS calibration convs. Multiplying the
    normalized backbone features by these factors makes squared-L2 over the
    flattened feature pyramid an EXACT LPIPS distance:
    d(a,b) = sum_l mean_spatial sum_c w_c (f^a_l,c - f^b_l,c)^2
           = ||V_a||^2 + ||V_b||^2 - 2 <V_a, V_b>,
    with V_i = concat_l flatten(g_l)/sqrt(H_l W_l), g_l = sqrt(|w|) * norm(f_l)."""
    ws = []
    for lin in lpm.lins:
        w = None
        for sub in lin.model:
            if isinstance(sub, torch.nn.Conv2d):
                w = sub.weight.data.view(-1).float()
        ws.append(w.abs().sqrt())
    return ws


@torch.inference_mode()
def _extract_lpips_flats(lpm, calib, imgs_m1, device, batch_size=32):
    """imgs_m1: (N,3,H,W) float32 in [-1,1] on `device`.
    Returns (N, D) float16 tensor of flattened scaled feature pyramids."""
    from lpips import normalize_tensor

    flats = []
    for i in range(0, imgs_m1.shape[0], batch_size):
        xb = imgs_m1[i : i + batch_size]
        with torch.autocast("cuda", dtype=torch.float16,
                            enabled=device.startswith("cuda")):
            outs = lpm.net.forward(lpm.scaling_layer(xb))
        vs = []
        for k, out in enumerate(outs):
            f = normalize_tensor(out.float())
            g = f * calib[k].view(1, -1, 1, 1)
            s = float(f.shape[2] * f.shape[3])
            vs.append(g.reshape(g.shape[0], -1) / math.sqrt(s))
        flats.append(torch.cat(vs, dim=1).to(torch.float16).cpu())
    return torch.cat(flats, dim=0)


def _flat_gemm_dists(fa_rows, fb, ea, eb, device):
    """Squared-L2 (== LPIPS) between rows of fa and all rows of fb, computed by
    chunked GPU GEMM from CPU-stored fp16 pyramids."""
    res = []
    ea = ea.to(device)
    eb = eb.to(device)
    for i in range(0, fa_rows.shape[0], 128):
        a = fa_rows[i : i + 128].to(device, torch.float16)
        b = fb.to(device, torch.float16)
        dot = (a @ b.T).float()
        d = ea[i : i + 128, None] + eb[None, :] - 2.0 * dot
        res.append(d.clamp_(0.0).cpu())
        del a, b, dot, d
    return torch.cat(res, dim=0).to(device)


@torch.no_grad()
def ic_lpips(gen_uint8, real_uint8, device, feature_batch=32, downsample_size=64,
             diversity_cap=20):
    """Exact-LPIPS IC-LPIPS via pre-extracted feature pyramids (Stage-1 fix).
    Peak VRAM stays < 1.5 GiB (pyramids on CPU fp16, chunked GEMM on GPU)."""
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    lpm = _lpips_net(device)
    calib = _lpips_calib_sqrt(lpm)
    g = (gen_uint8.float() / 127.5 - 1.0).to(device)
    r = (real_uint8.float() / 127.5 - 1.0).to(device)
    device_s = "cuda" if device.startswith("cuda") else "cpu"

    # -- 64x64 features for nearest-train assignment (500x500 closed-form) --
    g64 = F.interpolate(g, size=(downsample_size, downsample_size), mode="bilinear",
                        antialias=True)
    r64 = F.interpolate(r, size=(downsample_size, downsample_size), mode="bilinear",
                        antialias=True)
    fa64 = _extract_lpips_flats(lpm, calib, g64, device_s).to(device_s)
    fb64 = _extract_lpips_flats(lpm, calib, r64, device_s).to(device_s)
    da = (fa64.float() * fa64.float()).sum(dim=1)
    db = (fb64.float() * fb64.float()).sum(dim=1)
    dmat = _flat_gemm_dists(fa64, fb64, da, db, device_s)  # (N_g, N_r) numpy-free
    assign = dmat.argmin(dim=1).cpu()
    del fa64, fb64, da, db, dmat, g64, r64

    # -- <=128x128 features stored on CPU for within-cluster pairwise diversity --
    dsize = min(g.shape[-1], 128)
    if g.shape[-1] != dsize:
        g = F.interpolate(g, size=(dsize, dsize), mode="bilinear", antialias=True)
    fa128 = _extract_lpips_flats(lpm, calib, g.to(device_s), device_s)
    fa128 = fa128.to("cpu")
    ea128 = (fa128.float() * fa128.float()).sum(dim=1)
    del g, r
    torch.cuda.empty_cache()

    divs = []
    for j in torch.unique(assign):
        members = (assign == j).nonzero(as_tuple=True)[0][:diversity_cap]
        if members.numel() < 2:
            continue
        m = fa128[members]
        em = ea128[members]
        d = _flat_gemm_dists(m, m, em, em, device_s)
        idx = torch.triu_indices(m.shape[0], m.shape[0], 1, device=device_s)
        divs.append(float(d[idx[0], idx[1]].mean()))
    peak_gb = round(torch.cuda.max_memory_allocated() / 1024**3, 3)
    del lpm, fa128
    torch.cuda.empty_cache()
    n = float(np.mean(divs)) if divs else None
    return {"IC_LPIPS_mean": n,
            "IC_LPIPS_n_clusters": int(len(divs)),
            "ic_lpips_peak_vram_gb": peak_gb}


@torch.no_grad()
def memorization(gen_uint8, train_uint8, device, ssim_flag_thresh=0.85):
    from skimage.metrics import structural_similarity as ssim_fn

    g = gen_uint8.float().flatten(1)
    tr = train_uint8.float().flatten(1)
    g_n = F.normalize(g, dim=1)
    tr_n = F.normalize(tr, dim=1)
    sims = g_n @ tr_n.T  # cosine similarity (monotone in L2 for equal-norm uint8)
    d = torch.sqrt(torch.clamp(2 - 2 * sims, min=0))
    top2 = torch.topk(-d, k=2, dim=1).values * -1
    d1 = top2[:, 0]
    d2 = top2[:, 1]
    ratio = (d1 / (d2 + 1e-8)).cpu().numpy()
    nn_idx = torch.topk(sims, k=1, dim=1).indices.squeeze(1).cpu().numpy()
    g_np = gen_uint8.cpu().numpy()
    tr_np = train_uint8.cpu().numpy()
    ssims = []
    for i, j in enumerate(nn_idx):
        s = ssim_fn(g_np[i].transpose(1, 2, 0).mean(2), tr_np[j].transpose(1, 2, 0).mean(2),
                    data_range=255)
        ssims.append(float(s))
    ssims = np.asarray(ssims)
    return {
        "d1_d2_mean": float(ratio.mean()),
        "d1_d2_min": float(ratio.min()),
        "frac_d1_d2_lt_0.35": float((ratio < 0.35).mean()),
        "ssim_nearest_mean": float(ssims.mean()),
        "frac_ssim_gt_0.85": float((ssims > 0.85).mean()),
        "flagged_memorized": float(((ratio < 0.35) | (ssims > 0.85)).mean()),
    }


def morphology_stats(imgs_uint8):
    areas, comps = [], []
    for im in imgs_uint8:
        g = np.asarray(Image.fromarray(im.transpose(1, 2, 0)).convert("L"))
        try:
            t = threshold_otsu(g)
        except ValueError:
            continue
        mask = binary_opening(g < t, disk(1))
        areas.append(float(mask.mean()))
        comps.append(int(label(mask).max()))
    return {
        "area_fraction_mean": float(np.mean(areas)) if areas else None,
        "area_fraction_std": float(np.std(areas)) if areas else None,
        "components_mean": float(np.mean(comps)) if comps else None,
        "components_std": float(np.std(comps)) if comps else None,
    }


@torch.no_grad()
def latency_profile(unet, scheduler_name, steps, image_size, device, warmup=3, iters=20):
    sched = make_scheduler(scheduler_name, steps, device)
    results = {}
    for batch in [1, 16]:
        for _ in range(warmup):
            x = torch.randn((batch, 3, image_size, image_size), device=device)
            lb = torch.ones((batch,), device=device, dtype=torch.long)
            sched.set_timesteps(steps, device=device)
            for t in sched.timesteps:
                tb = torch.full((batch,), t, device=device, dtype=torch.long)
                x = sched.step(unet(x, tb, class_labels=lb).sample, t, x).prev_sample
        times = []
        for _ in range(iters):
            x = torch.randn((batch, 3, image_size, image_size), device=device)
            lb = torch.ones((batch,), device=device, dtype=torch.long)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            sched.set_timesteps(steps, device=device)
            start.record()
            for t in sched.timesteps:
                tb = torch.full((batch,), t, device=device, dtype=torch.long)
                x = sched.step(unet(x, tb, class_labels=lb).sample, t, x).prev_sample
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end) / batch)
        results[f"ms_per_img_batch{batch}"] = float(np.mean(times))
    results["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1024**3, 3)
    return results


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    unet, ckpt, image_size = load_ema_unet(args.checkpoint, device)
    total_params = sum(p.numel() for p in unet.parameters())
    ckpt_mb = Path(args.checkpoint).stat().st_size / 1024**2
    print(f"Loaded step={ckpt['step']} params={total_params:,} ckpt={ckpt_mb:.2f} MB")

    # ---- generate ----
    torch.manual_seed(12345)
    sched = make_scheduler(args.sampler, args.num_inference_steps, device)
    gen_pos = generate(unet, sched, 1, args.n_per_class, image_size, 12345, device)
    sched = make_scheduler(args.sampler, args.num_inference_steps, device)
    gen_neg = generate(unet, sched, 0, args.n_per_class, image_size, 12345, device)
    save_image(gen_pos.float() / 255, out_dir / "generated_pos.png", nrow=16)
    save_image(gen_neg.float() / 255, out_dir / "generated_neg.png", nrow=16)

    train_df = pd.read_csv(args.train_csv)
    val_df = pd.read_csv(args.val_csv)
    train_pos_df = train_df[train_df["label"] == 1].head(args.n_per_class)
    val_pos_df = val_df[val_df["label"] == 1].head(args.n_per_class)
    val_neg_df = val_df[val_df["label"] == 0].head(args.n_per_class)
    train_pos = load_real_uint8(train_pos_df, device)
    val_pos = load_real_uint8(val_pos_df, device)
    val_neg = load_real_uint8(val_neg_df, device)

    results = {
        "checkpoint": args.checkpoint,
        "step": ckpt["step"],
        "sampler": args.sampler,
        "num_inference_steps": args.num_inference_steps,
        "seed": 12345,
        "total_params": total_params,
        "checkpoint_mb": ckpt_mb,
    }

    if not args.skip_kid:
        results["pos_kid_fid"] = kid_fid(gen_pos, val_pos, device, args.subset_size, args.subsets)
        results["neg_kid_fid"] = kid_fid(gen_neg, val_neg, device, args.subset_size, args.subsets)
    if not args.skip_heavy:
        results["pos_ic_lpips"] = ic_lpips(gen_pos, train_pos, device)
        results["pos_memorization"] = memorization(gen_pos, train_pos, device)
        results["morphology_real_pos"] = morphology_stats(val_pos.cpu().numpy())
        results["morphology_gen_pos"] = morphology_stats(gen_pos.cpu().numpy())

    results["latency"] = latency_profile(
        unet, args.sampler, args.num_inference_steps, image_size, device
    )

    # human rubric sampling sheet
    rng = np.random.default_rng(12345)
    idx = rng.choice(gen_pos.shape[0], size=min(50, gen_pos.shape[0]), replace=False)
    sheet = out_dir / "human_rubric_samples"
    sheet.mkdir(exist_ok=True)
    rows = []
    for k, i in enumerate(idx):
        p = sheet / f"sample_{k:02d}.png"
        save_image(gen_pos[i].float() / 255, p)
        rows.append({"sample": p.name, "crack_continuity_1to3": "", "background_realism_1to3": "",
                     "boundary_blending_1to3": "", "notes": ""})
    with open(out_dir / "human_rubric_template.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    with open(out_dir / "eval_metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--train_csv", type=str, default="data/manifests/subset_seed_1000_balanced.csv")
    parser.add_argument("--val_csv", type=str, default="data/manifests/val_locked_1000_balanced.csv")
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--n_per_class", type=int, default=500)
    parser.add_argument("--sampler", choices=["ddim", "dpm"], default="ddim")
    parser.add_argument("--num_inference_steps", type=int, default=20)
    parser.add_argument("--subset_size", type=int, default=100)
    parser.add_argument("--subsets", type=int, default=50)
    parser.add_argument("--skip_heavy", action="store_true",
                        help="skip IC-LPIPS / memorization / morphology (keep KID/FID)")
    parser.add_argument("--skip_kid", action="store_true", help="skip KID/FID entirely")
    main(parser.parse_args())

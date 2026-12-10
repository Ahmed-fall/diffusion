"""EXP-022: train a small pixel-space refiner on controlled blurred crack pairs.

Training targets are real CRACK500 train images. Inputs are TAESD round-trips
with additional mask-local blur, so the model learns a supervised pixel-space
detail restoration. Source-disjoint CRACK500 validation pairs select the best
checkpoint. Final evaluation applies the refiner to fixed EXP-014 samples.
"""
import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]


def load_script(filename, name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


M11 = load_script("11_train_inpaint_and_distill.py", "exp022_m11")
S12 = load_script("12_rejection_gate_and_dsyn.py", "exp022_s12")
S21 = load_script("21_diag_pixel_crack_refinement.py", "exp022_s21")
DEV = M11.DEV


class ResBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.n1 = nn.GroupNorm(8, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.n2 = nn.GroupNorm(8, cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = F.silu(self.n1(self.c1(x)))
        h = self.n2(self.c2(h))
        return F.silu(h + self.skip(x))


class PixelRefiner(nn.Module):
    """Residual U-Net: RGB+mask in, RGB detail residual out."""
    def __init__(self, widths=(24, 48, 96)):
        super().__init__()
        a, b, c = widths
        self.inp = nn.Conv2d(4, a, 3, padding=1)
        self.e0 = nn.Sequential(ResBlock(a, a), ResBlock(a, a))
        self.d1 = nn.Conv2d(a, b, 3, stride=2, padding=1)
        self.e1 = nn.Sequential(ResBlock(b, b), ResBlock(b, b))
        self.d2 = nn.Conv2d(b, c, 3, stride=2, padding=1)
        self.mid = nn.Sequential(ResBlock(c, c), ResBlock(c, c))
        self.u1 = nn.Conv2d(c, b, 3, padding=1)
        self.r1 = ResBlock(2 * b, b)
        self.u0 = nn.Conv2d(b, a, 3, padding=1)
        self.r0 = ResBlock(2 * a, a)
        self.out = nn.Sequential(nn.GroupNorm(8, a), nn.SiLU(), nn.Conv2d(a, 3, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, image_and_mask):
        image = image_and_mask[:, :3]
        mask = image_and_mask[:, 3:4]
        h0 = self.e0(self.inp(image_and_mask))
        h1 = self.e1(self.d1(h0))
        h2 = self.mid(self.d2(h1))
        u1 = self.u1(F.interpolate(h2, size=h1.shape[-2:], mode="nearest"))
        u1 = self.r1(torch.cat([u1, h1], dim=1))
        u0 = self.u0(F.interpolate(u1, size=h0.shape[-2:], mode="nearest"))
        u0 = self.r0(torch.cat([u0, h0], dim=1))
        return image + self.out(u0) * mask


def read_pairs(split, limit=None):
    root = ROOT / "data/raw/crack500" / split
    image_paths = sorted((root / "images").glob("*.jpg"))
    if limit:
        image_paths = image_paths[:limit]
    images, masks, binary_masks = [], [], []
    for path in image_paths:
        mask_path = root / "masks" / f"{path.stem}.png"
        if not mask_path.is_file():
            raise FileNotFoundError(f"mask missing for {path}")
        image = Image.open(path).convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
        mask_img = Image.open(mask_path).convert("L").resize((256, 256), Image.Resampling.BILINEAR)
        mask = np.asarray(mask_img, np.float32) / 255.0
        binary = mask > 0.5
        hole = M11.make_hole(mask, dilate_px=6, feather=4.0)
        images.append(np.asarray(image, np.uint8).copy())
        masks.append(hole.astype(np.float16))
        binary_masks.append(binary.astype(bool))
    image_t = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous()
    mask_t = torch.from_numpy(np.stack(masks))[:, None].contiguous()
    binary_t = np.stack(binary_masks)
    return image_t, mask_t, binary_t


@torch.no_grad()
def vae_roundtrip(images_u8, vae, scaling, chunk=16):
    recon = []
    for i in range(0, len(images_u8), chunk):
        x = images_u8[i:i + chunk].float().to(DEV) / 127.5 - 1.0
        with torch.autocast("cuda", torch.bfloat16):
            z = vae.encode(x).latents
            decoded = vae.decode(z).sample
        recon.append(((decoded + 1) / 2).clamp(0, 1).cpu())
    return (torch.cat(recon) * 255).round().to(torch.uint8)


def gaussian_blur(x, sigma):
    coords = torch.arange(-3, 4, device=x.device, dtype=x.dtype)
    k = torch.exp(-(coords ** 2) / (2 * sigma * sigma))
    k = k / k.sum()
    kernel = (k[:, None] * k[None, :]).view(1, 1, 7, 7).expand(x.shape[1], 1, 7, 7)
    return F.conv2d(x, kernel, padding=3, groups=x.shape[1])


def degraded_input(target, roundtrip, mask, sigma, mix, identity_prob, rng):
    blurred = gaussian_blur(roundtrip, sigma)
    soft = roundtrip * (1.0 - mix) + blurred * mix
    strength = torch.empty((target.shape[0], 1, 1, 1), device=target.device).uniform_(0.4, 1.0)
    if identity_prob > 0:
        identity = torch.rand((target.shape[0], 1, 1, 1), device=target.device) < identity_prob
        strength = torch.where(identity, torch.zeros_like(strength), strength)
    low = roundtrip * (1.0 - strength) + soft * strength
    return target * (1.0 - mask) + low * mask


def augment_batch(target, roundtrip, mask, generator):
    # Apply identical geometry to the paired target, codec input, and mask.
    if torch.rand((), generator=generator).item() < 0.5:
        target, roundtrip, mask = target.flip(-1), roundtrip.flip(-1), mask.flip(-1)
    if torch.rand((), generator=generator).item() < 0.5:
        target, roundtrip, mask = target.flip(-2), roundtrip.flip(-2), mask.flip(-2)
    k = int(torch.randint(4, (), generator=generator).item())
    if k:
        target = torch.rot90(target, k, (-2, -1))
        roundtrip = torch.rot90(roundtrip, k, (-2, -1))
        mask = torch.rot90(mask, k, (-2, -1))
    return target, roundtrip, mask


def sobel_luma(x):
    y = (x * x.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]).sum(1, keepdim=True)
    kx = x.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).view(1, 1, 3, 3) / 8.0
    ky = kx.transpose(2, 3)
    return F.conv2d(y, kx, padding=1), F.conv2d(y, ky, padding=1)


def refiner_loss(pred, target, mask, edge_weight=0.15):
    weight = 1.0 + 8.0 * mask
    pixel = (F.smooth_l1_loss(pred, target, beta=0.03, reduction="none") * weight).mean()
    px, py = sobel_luma(pred)
    tx, ty = sobel_luma(target)
    edge = ((px - tx).abs() + (py - ty).abs()) * mask
    edge = edge.sum() / (2 * mask.sum() + 1e-6)
    return pixel + edge_weight * edge, pixel.detach(), edge.detach()


@torch.no_grad()
def validate(model, images_u8, roundtrip_u8, masks, batch_size=8):
    model.eval()
    values = []
    for i in range(0, len(images_u8), batch_size):
        t = images_u8[i:i + batch_size].float().to(DEV) / 255.0
        r = roundtrip_u8[i:i + batch_size].float().to(DEV) / 255.0
        m = masks[i:i + batch_size].float().to(DEV)
        low = t * (1 - m) + (r * 0.25 + gaussian_blur(r, 1.1) * 0.75) * m
        with torch.autocast("cuda", torch.bfloat16):
            pred = model(torch.cat([low, m], dim=1)).float()
        pred = (pred * m + low * (1 - m)).clamp(0, 1)
        base_err = ((low - t).abs() * m).sum() / (3 * m.sum() + 1e-6)
        pred_err = ((pred - t).abs() * m).sum() / (3 * m.sum() + 1e-6)
        loss, _, _ = refiner_loss(pred, t, m)
        values.append((float(loss), float(base_err), float(pred_err)))
    model.train()
    a = np.asarray(values)
    return dict(val_loss=float(a[:, 0].mean()), baseline_hole_mae=float(a[:, 1].mean()),
                refined_hole_mae=float(a[:, 2].mean()))


def apply_refiner(model, images_u8, masks, batch_size=16):
    results = []
    model.eval()
    for i in range(0, len(images_u8), batch_size):
        x = images_u8[i:i + batch_size].float().to(DEV) / 255.0
        m = torch.from_numpy(masks[i:i + batch_size].copy())[:, None].float().to(DEV)
        with torch.autocast("cuda", torch.bfloat16):
            pred = model(torch.cat([x, m], dim=1)).float()
        out = (pred * m + x * (1 - m)).clamp(0, 1)
        results.append((out.cpu() * 255).round().to(torch.uint8))
    return torch.cat(results)


@torch.no_grad()
def generate_teacher_set(teacher_ckpt, base_ckpt, n):
    model, vae, scaling = S12.build_teacher(
        teacher_ckpt, base_ckpt, "clean_bg_hardlatent_geomaug_local_v1", DEV)
    abar = M11.ab1000()
    ts = M11.ts_grid_teacher(20, DEV)
    bg_latents, bg_imgs = M11.build_eval_bg_latents(vae, scaling, n, DEV)
    _, holes = M11.build_eval_holes(n)
    masks = np.stack(holes).astype(np.float32)
    mpx = torch.from_numpy(masks)[:, None].float()
    ml32 = (F.interpolate(mpx, size=(32, 32), mode="area") > 0.5).float()
    outputs = []
    for i in range(0, n, 16):
        j = min(i + 16, n)
        z0 = M11.sample_inpaint(model, bg_latents[i:j].float().to(DEV), ml32[i:j].to(DEV),
                                abar, ts, seed=M11.SEED + 999 + i)
        decoded = M11.decode_basis(vae, z0, scaling)
        bg01 = bg_imgs[i:j].float() / 255.0
        syn = (mpx[i:j] * decoded + (1 - mpx[i:j]) * bg01).clamp(0, 1)
        outputs.append((syn.cpu() * 255).round().to(torch.uint8))
        del z0, decoded, syn
    del model, vae
    M11.gc_cuda()
    return torch.cat(outputs), bg_imgs, masks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_split", default="train")
    ap.add_argument("--val_split", default="val")
    ap.add_argument("--teacher_ckpt", default="experiments/EXP_014_masked_inpaint_teacher_geomaug/ckpt_inpaint_teacher.pt")
    ap.add_argument("--base_ckpt", default="experiments/EXP_003_latent_tiny_ldm/checkpoints/ckpt_step_015000.pt")
    ap.add_argument("--val_csv", default="data/manifests/val_locked_1000_balanced.csv")
    ap.add_argument("--out_dir", default="experiments/EXP_022_pixel_crack_refiner")
    ap.add_argument("--iters", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--val_every", type=int, default=250)
    ap.add_argument("--eval_n", type=int, default=256)
    ap.add_argument("--seed", type=int, default=222)
    args = ap.parse_args()
    if args.iters < 1 or args.batch < 1 or args.val_every < 1 or args.eval_n < 128:
        raise ValueError("iters, batch, val_every must be positive and eval_n >= 128")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "refiner_best.pt"
    if ckpt_path.exists():
        raise FileExistsError(f"refusing to overwrite existing experiment checkpoint: {ckpt_path}")

    train_images, train_masks, _ = read_pairs(args.train_split)
    val_images, val_masks, val_binary = read_pairs(args.val_split)
    print(f"[22 data] CRACK500 source-disjoint pairs train={len(train_images)} val={len(val_images)}", flush=True)

    unet, _, vae, _, scaling = M11._HELP["04b"].build_latent_stack(args.base_ckpt, DEV)
    del unet
    train_roundtrip = vae_roundtrip(train_images, vae, scaling)
    val_roundtrip = vae_roundtrip(val_images, vae, scaling)
    del vae
    M11.gc_cuda()

    model = PixelRefiner().to(DEV)
    params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.iters, eta_min=2e-5)
    cpu_rng = torch.Generator().manual_seed(args.seed + 7)
    log = []
    best_val = float("inf")
    started = time.perf_counter()
    model.train()
    for step in range(1, args.iters + 1):
        ids = torch.randint(len(train_images), (args.batch,), generator=cpu_rng)
        target = train_images[ids].float().to(DEV) / 255.0
        recon = train_roundtrip[ids].float().to(DEV) / 255.0
        mask = train_masks[ids].float().to(DEV)
        target, recon, mask = augment_batch(target, recon, mask, cpu_rng)
        sigma = float(torch.empty(1).uniform_(0.7, 1.8).item())
        mix = float(torch.empty(1).uniform_(0.45, 0.9).item())
        low = degraded_input(target, recon, mask, sigma, mix, identity_prob=0.12, rng=cpu_rng)
        inp = torch.cat([low, mask], dim=1)
        with torch.autocast("cuda", torch.bfloat16):
            pred = model(inp).float()
        loss, pix_loss, edge_loss = refiner_loss(pred, target, mask)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % 100 == 0 or step == 1:
            record = dict(step=step, train_loss=float(loss.item()), pixel=float(pix_loss),
                          edge=float(edge_loss), grad_norm=float(grad_norm),
                          lr=float(optimizer.param_groups[0]["lr"]))
            print(f"[22 train] {step}/{args.iters} loss={record['train_loss']:.5f} "
                  f"pixel={record['pixel']:.5f} edge={record['edge']:.5f}", flush=True)
        else:
            record = None

        if step % args.val_every == 0 or step == args.iters:
            val_stats = validate(model, val_images, val_roundtrip, val_masks, args.batch)
            val_stats["step"] = step
            log.append({**(record or {"step": step}), **val_stats})
            print(f"[22 val] step={step} loss={val_stats['val_loss']:.5f} "
                  f"hole_mae {val_stats['baseline_hole_mae']:.4f} -> "
                  f"{val_stats['refined_hole_mae']:.4f}", flush=True)
            if val_stats["val_loss"] < best_val:
                best_val = val_stats["val_loss"]
                torch.save(dict(model_state=model.state_dict(), args=vars(args),
                                params=params, best_val=best_val, step=step,
                                train_pairs=len(train_images), val_pairs=len(val_images)), ckpt_path)
        if record:
            with open(out_dir / "train_log.jsonl", "a") as f:
                f.write(json.dumps(record) + "\n")

    train_seconds = time.perf_counter() - started
    ck = torch.load(ckpt_path, map_location=DEV, weights_only=False)
    model.load_state_dict(ck["model_state"], strict=True)
    model.eval()
    with open(out_dir / "val_metrics.json", "w") as f:
        json.dump(dict(best_step=ck["step"], best_val=best_val, validation=log,
                       train_seconds=train_seconds, params=params), f, indent=2)

    # Source-disjoint held-out restoration check on official CRACK500 validation.
    with torch.no_grad():
        val_refined = []
        for i in range(0, len(val_images), args.batch):
            t = val_images[i:i + args.batch].float().to(DEV) / 255.0
            r = val_roundtrip[i:i + args.batch].float().to(DEV) / 255.0
            m = val_masks[i:i + args.batch].float().to(DEV)
            low = t * (1 - m) + (r * 0.25 + gaussian_blur(r, 1.1) * 0.75) * m
            with torch.autocast("cuda", torch.bfloat16):
                pred = model(torch.cat([low, m], dim=1)).float()
            out = (pred * m + low * (1 - m)).clamp(0, 1)
            val_refined.append((out.cpu() * 255).round().to(torch.uint8))
        val_refined = torch.cat(val_refined)
    val_report = []
    for source, output in (("roundtrip_blur", None), ("refined", val_refined)):
        if output is None:
            output = []
            for i in range(0, len(val_images), args.batch):
                t = val_images[i:i + args.batch].float().to(DEV) / 255.0
                r = val_roundtrip[i:i + args.batch].float().to(DEV) / 255.0
                m = val_masks[i:i + args.batch].float().to(DEV)
                low = t * (1 - m) + (r * 0.25 + gaussian_blur(r, 1.1) * 0.75) * m
                output.append((low.cpu() * 255).round().to(torch.uint8))
            output = torch.cat(output)
        hole_mae = []
        lapvars, contrasts, ious = [], [], []
        for i in range(len(val_images)):
            t = val_images[i].permute(1, 2, 0).numpy()
            o = output[i].permute(1, 2, 0).numpy()
            hard = val_binary[i]
            hole_mae.append(float(np.abs(t.astype(np.float32) - o.astype(np.float32))[hard].mean()
                                  if hard.any() else 0.0))
            lapvars.append(S12.lapvar_128(S12.crop_square(o.astype(np.float32) / 255, hard)))
            contrasts.append(M11.crack_contrast(o, hard))
            ious.append(M11.otsu_mask_iou(o, hard))
        val_report.append(dict(source=source, hole_mae=float(np.mean(hole_mae)),
                               lapvar_median=float(np.nanmedian(lapvars)),
                               contrast_median=float(np.nanmedian(contrasts)),
                               otsu_iou_median=float(np.nanmedian(ious))))
    with open(out_dir / "crack500_val_restoration.json", "w") as f:
        json.dump(val_report, f, indent=2)

    # Fixed EXP-014 generation eval; keep base model and accepted data untouched.
    base_u8, bg_imgs, eval_masks = generate_teacher_set(args.teacher_ckpt, args.base_ckpt, args.eval_n)
    refined_u8 = apply_refiner(model, base_u8, eval_masks)
    val_df = pd.read_csv(args.val_csv)
    pos_rows = val_df[val_df["label"] == 1].reset_index(drop=True)
    real_pos_256 = M11._HELP["04b"].load_real_256(pos_rows, "cpu")
    real_crack_128, real_contrast = M11.build_real_crack_reference(pos_rows, real_pos_256)
    real_pos_128 = (M11._HELP["04b"].downsample_128(real_pos_256.float() / 255.0) * 255).round().to(torch.uint8)
    lpm = S12.build_lpm(DEV)
    base_metrics = S21.image_metrics(base_u8, bg_imgs, eval_masks, real_contrast, lpm)
    refined_metrics = S21.image_metrics(refined_u8, bg_imgs, eval_masks, real_contrast, lpm)
    base_quality = S21.score_against_reals(base_u8, eval_masks, real_pos_128, real_crack_128,
                                           M11._HELP["04"].kid_fid)
    refined_quality = S21.score_against_reals(refined_u8, eval_masks, real_pos_128, real_crack_128,
                                              M11._HELP["04"].kid_fid)
    final = dict(
        experiment="EXP-022 learned pixel-space crack refiner",
        train_data="official CRACK500 train pairs; source-disjoint official val pairs",
        n_train_pairs=len(train_images), n_val_pairs=len(val_images),
        best_step=int(ck["step"]), params=params, train_seconds=train_seconds,
        crack500_val_restoration=val_report,
        fixed_exp014_eval=dict(raw={**base_metrics, **base_quality},
                               refined={**refined_metrics, **refined_quality}),
        artifacts=dict(checkpoint=str(ckpt_path), grid=str(out_dir / "refiner_eval_grid.png")),
    )
    S21.save_grid([base_u8[:8], refined_u8[:8]], ["EXP-014 raw", "EXP-022 refiner"],
                  list(range(8)), out_dir / "refiner_eval_grid.png")
    with open(out_dir / "eval_pixel_refiner.json", "w") as f:
        json.dump(final, f, indent=2)
    print("[22 eval] raw", json.dumps(final["fixed_exp014_eval"]["raw"], indent=1), flush=True)
    print("[22 eval] refined", json.dumps(final["fixed_exp014_eval"]["refined"], indent=1), flush=True)
    print(f"[22 done] {out_dir}", flush=True)


if __name__ == "__main__":
    main()

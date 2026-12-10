"""EXP-021 diagnostic: test pixel-space crack sharpening on paired EXP-014 samples.

The teacher and sampler stay fixed. We compare raw output, the EXP-016
unsharp-plus-grain pass, and luminance-only unsharp variants with no added
grain. The first --tune_n samples select a candidate; remaining samples are
held out for final metrics and a visual comparison grid.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]


def load_script(filename, name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


M11 = load_script("11_train_inpaint_and_distill.py", "exp021_m11")
S12 = load_script("12_rejection_gate_and_dsyn.py", "exp021_s12")
DEV = M11.DEV


def luma_unsharp(images01, masks01, amount, sigma):
    """Sharpen luminance only and preserve the original RGB channel offsets."""
    if amount == 0:
        return images01.clone()
    rgb = images01
    y = (rgb * rgb.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]).sum(1, keepdim=True)
    coords = torch.arange(-2, 3, device=rgb.device, dtype=rgb.dtype)
    g = torch.exp(-(coords ** 2) / (2 * sigma * sigma))
    g = g / g.sum()
    kernel = (g[:, None] * g[None, :]).view(1, 1, 5, 5)
    detail = y - F.conv2d(y, kernel, padding=2)
    delta = amount * detail * masks01
    return (rgb + delta).clamp(0, 1)


def make_luma_variant(base_u8, masks, amount, sigma, offset=0):
    x = base_u8.float() / 255.0
    m = torch.from_numpy(masks.copy())[:, None].float()
    y = luma_unsharp(x, m, amount, sigma)
    return (y * 255).round().clamp(0, 255).to(torch.uint8)


def make_exp016_variant(base_u8, masks, offset=0):
    outs = []
    for i0 in range(0, len(base_u8), 16):
        i1 = min(i0 + 16, len(base_u8))
        x = base_u8[i0:i1].float() / 255.0
        m = torch.from_numpy(masks[i0:i1].copy())[:, None].float()
        grain = torch.randn(
            x.shape,
            generator=torch.Generator().manual_seed(M11.SEED + 777 + offset + i0),
        )
        y = S12.texture_pass(x, m, lam=1.0, alpha=0.1, grain=grain)
        outs.append((y * 255).round().clamp(0, 255).to(torch.uint8))
    return torch.cat(outs)


def lpm_distances(images_u8, bg_imgs, masks, lpm):
    crops = S12.gen_defect_crops(images_u8, masks)
    bg_crops = S12.bg_defect_crops(bg_imgs, masks)
    fg = S12.build_flats(lpm, torch.from_numpy(crops).permute(0, 3, 1, 2).float() / 127.5 - 1.0)
    fb = S12.build_flats(lpm, torch.from_numpy(bg_crops).permute(0, 3, 1, 2).float() / 127.5 - 1.0)
    return S12.lpips_pairs(fg, fb, DEV).sqrt().numpy()


def image_metrics(images_u8, bg_imgs, masks, real_contrast, lpm):
    lapvars, contrasts, ious, ssims = [], [], [], []
    for i in range(len(images_u8)):
        img = images_u8[i].permute(1, 2, 0).contiguous().numpy()
        bg = bg_imgs[i].float() / 255.0
        mask = masks[i]
        lapvars.append(S12.lapvar_128(S12.crop_square(img.astype(np.float32) / 255.0, mask)))
        contrasts.append(M11.crack_contrast(img, mask))
        ious.append(M11.otsu_mask_iou(img, mask))
        ssims.append(S12.ssim_repaired_vs_bg(images_u8[i].float() / 255.0, bg,
                                             torch.from_numpy(mask.copy())[None]))
    d_bg = lpm_distances(images_u8, bg_imgs, masks, lpm)
    c_real = float(np.nanmedian(real_contrast))
    c_gen = float(np.nanmedian(contrasts))
    return dict(
        n=len(images_u8),
        lapvar_median=float(np.nanmedian(lapvars)),
        lapvar_p20=float(np.nanpercentile(lapvars, 20)),
        lapvar_p90=float(np.nanpercentile(lapvars, 90)),
        contrast_median=c_gen,
        contrast_retention=c_gen / c_real if abs(c_real) > 1e-8 else None,
        mask_iou_median=float(np.nanmedian(ious)),
        ssim_bg_median=float(np.nanmedian(ssims)),
        lpips_to_bg_median=float(np.nanmedian(d_bg)),
        lpips_gate_pass=float(np.mean(d_bg >= 0.35)),
    )


def score_against_reals(images_u8, masks, real_pos_128, real_crack_128, kid_fid):
    images01 = images_u8.float() / 255.0
    gen128 = (M11._HELP["04b"].downsample_128(images01) * 255).round().to(torch.uint8)
    full = kid_fid(gen128, real_pos_128, DEV, 100, 50)
    crops = [
        torch.from_numpy(M11.crop_masked_tile(images_u8[i].permute(1, 2, 0).numpy(), masks[i]).copy())
        .permute(2, 0, 1)
        for i in range(len(images_u8))
    ]
    crack128 = torch.stack(crops)
    crack = kid_fid(crack128, real_crack_128, DEV, 100, 50)
    return dict(full_kid_mean=full["KID_mean"], full_kid_std=full["KID_std"],
                full_fid=full["FID"], crack_crop_kid_mean=crack["KID_mean"],
                crack_crop_kid_std=crack["KID_std"], crack_crop_fid=crack["FID"])


def save_grid(variants, labels, indices, path):
    tile, head = 256, 36
    canvas = Image.new("RGB", (tile * len(variants), (tile + head) * len(indices)), (24, 28, 36))
    draw = ImageDraw.Draw(canvas)
    for row, idx in enumerate(indices):
        y0 = row * (tile + head)
        for col, (imgs, label) in enumerate(zip(variants, labels)):
            x0 = col * tile
            draw.text((x0 + 5, y0 + 5), label, fill=(245, 245, 245))
            im = imgs[idx].permute(1, 2, 0).numpy().astype(np.uint8)
            canvas.paste(Image.fromarray(im), (x0, y0 + head))
    canvas.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher_ckpt", default="experiments/EXP_014_masked_inpaint_teacher_geomaug/ckpt_inpaint_teacher.pt")
    ap.add_argument("--base_ckpt", default="experiments/EXP_003_latent_tiny_ldm/checkpoints/ckpt_step_015000.pt")
    ap.add_argument("--val_csv", default="data/manifests/val_locked_1000_balanced.csv")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--tune_n", type=int, default=64)
    ap.add_argument("--out_dir", default="experiments/EXP_021_pixel_refinement_ablation")
    args = ap.parse_args()
    if args.n < 128 or not 32 <= args.tune_n < args.n:
        raise ValueError("use --n >= 128 and 32 <= --tune_n < --n")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    model, vae, scaling = S12.build_teacher(
        args.teacher_ckpt, args.base_ckpt, "clean_bg_hardlatent_geomaug_local_v1", DEV)
    abar = M11.ab1000()
    ts = M11.ts_grid_teacher(20, DEV)
    bg_latents, bg_imgs = M11.build_eval_bg_latents(vae, scaling, args.n, DEV)
    _, holes = M11.build_eval_holes(args.n)
    masks = np.stack(holes).astype(np.float32)
    mpx = torch.from_numpy(masks)[:, None].float()
    ml32_soft = F.interpolate(mpx, size=(32, 32), mode="area")
    ml32 = (ml32_soft > 0.5).float()

    base = []
    for i0 in range(0, args.n, 16):
        i1 = min(i0 + 16, args.n)
        z0 = M11.sample_inpaint(model, bg_latents[i0:i1].float().to(DEV),
                                ml32[i0:i1].to(DEV), abar, ts, seed=M11.SEED + 999 + i0)
        decoded = M11.decode_basis(vae, z0, scaling).cpu()
        bg01 = bg_imgs[i0:i1].float() / 255.0
        syn = (mpx[i0:i1] * decoded + (1.0 - mpx[i0:i1]) * bg01).clamp(0, 1)
        base.append((syn * 255).round().to(torch.uint8))
        del z0, decoded, syn
    base_u8 = torch.cat(base)
    del model, vae
    M11.gc_cuda()

    val = pd.read_csv(args.val_csv)
    val_pos = val[val["label"] == 1].reset_index(drop=True)
    real_pos_256 = M11._HELP["04b"].load_real_256(val_pos, "cpu")
    real_crack_128, real_contrast = M11.build_real_crack_reference(val_pos, real_pos_256)
    real_pos_128 = (M11._HELP["04b"].downsample_128(real_pos_256.float() / 255.0) * 255).round().to(torch.uint8)
    band = json.load(open(ROOT / "records/diag_vae_ceiling.json"))["roundtrip_real"]
    lower, upper = float(band["p20"]), float(band["p99"])
    lpm = S12.build_lpm(DEV)

    tune_masks = masks[:args.tune_n]
    tune_bg = bg_imgs[:args.tune_n]
    tune_real_contrast = real_contrast
    base_tune = base_u8[:args.tune_n]
    base_stats = image_metrics(base_tune, tune_bg, tune_masks, tune_real_contrast, lpm)
    candidates = {"exp016_unsharp1_grain01": None}
    for sigma in (0.75, 1.25):
        for amount in (0.5, 1.0, 1.5, 2.0):
            candidates[f"luma_us_s{sigma:.2f}_a{amount:.1f}"] = (sigma, amount)

    tune = {}
    old_tune = make_exp016_variant(base_tune, tune_masks)
    tune["exp016_unsharp1_grain01"] = image_metrics(old_tune, tune_bg, tune_masks, tune_real_contrast, lpm)
    for name, params in candidates.items():
        if params is None:
            continue
        sigma, amount = params
        images = make_luma_variant(base_tune, tune_masks, amount, sigma)
        tune[name] = image_metrics(images, tune_bg, tune_masks, tune_real_contrast, lpm)
        del images
        M11.gc_cuda()

    feasible = []
    for name, metrics in tune.items():
        if name == "exp016_unsharp1_grain01":
            continue  # comparison control, not a new candidate
        if (lower <= metrics["lapvar_median"] <= upper
                and metrics["mask_iou_median"] >= base_stats["mask_iou_median"] - 0.02
                and metrics["ssim_bg_median"] > 0.95
                and metrics["lpips_to_bg_median"] >= 0.35
                and metrics["contrast_median"] > base_stats["contrast_median"]):
            feasible.append(name)
    selected = max(feasible, key=lambda k: tune[k]["contrast_median"]) if feasible else None

    hold_start = args.tune_n
    hold_masks = masks[hold_start:]
    hold_bg = bg_imgs[hold_start:]
    hold_base = base_u8[hold_start:]
    hold_old = make_exp016_variant(hold_base, hold_masks, offset=hold_start)
    hold_variants = {"raw": hold_base, "exp016_unsharp1_grain01": hold_old}
    if selected and selected != "exp016_unsharp1_grain01":
        sigma, amount = candidates[selected]
        hold_variants[selected] = make_luma_variant(hold_base, hold_masks, amount, sigma)

    heldout_metrics = {}
    for name, images in hold_variants.items():
        core = image_metrics(images, hold_bg, hold_masks, real_contrast, lpm)
        quality = score_against_reals(images, hold_masks, real_pos_128, real_crack_128,
                                      M11._HELP["04"].kid_fid)
        heldout_metrics[name] = {**core, **quality}
        print(f"[21] {name}: lapvar={core['lapvar_median']:.3f} "
              f"contrast_ret={core['contrast_retention']:.3f} "
              f"IoU={core['mask_iou_median']:.3f} "
              f"crack_KID={quality['crack_crop_kid_mean']:.4f}", flush=True)

    labels = ["Raw teacher", "EXP-016 pass"]
    grids = [hold_base, hold_old]
    if selected and selected != "exp016_unsharp1_grain01":
        labels.append(f"Selected {selected}")
        grids.append(hold_variants[selected])
    grid_indices = list(range(min(8, len(hold_base))))
    save_grid(grids, labels, grid_indices, out_dir / "heldout_refinement_grid.png")

    summary = dict(
        experiment="EXP-021 pixel-space crack refinement",
        teacher_ckpt=args.teacher_ckpt,
        sampling="EXP-014 DDIM-20; same fixed eval masks/backgrounds/seeds",
        n=args.n,
        tune_n=args.tune_n,
        heldout_n=args.n - args.tune_n,
        heldout_indices=list(range(hold_start, args.n)),
        texture_band=dict(roundtrip_p20=lower, roundtrip_p99=upper),
        selection_rule=("tune subset: texture band + LPIPS defect gate + background SSIM "
                        "+ no >0.02 IoU regression + greater crack contrast"),
        raw_tune=base_stats,
        tune_metrics=tune,
        selected_candidate=selected,
        heldout_metrics=heldout_metrics,
        verdict=("candidate passed tuning gates; inspect heldout KID/FID and grid" if selected
                 else "no candidate passed all tuning gates"),
    )
    with open(out_dir / "eval_pixel_refinement.json", "w") as f:
        json.dump(summary, f, indent=2)
    pd.DataFrame([{"variant": key, **value} for key, value in tune.items()]).to_csv(
        out_dir / "tune_metrics.csv", index=False)
    print(f"[21] selected={selected}; results -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()

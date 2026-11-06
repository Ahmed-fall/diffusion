"""No-training mask-guidance sweep for the hard-latent teacher."""
import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def load_s11(path):
    spec = importlib.util.spec_from_file_location("s11", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@torch.no_grad()
def sample_guided(model, z_inp, mask, abar, ts, scale, seed, dev):
    b = z_inp.shape[0]
    gen = torch.Generator(device=dev).manual_seed(seed)
    z = torch.randn(z_inp.shape, generator=gen, device=dev)
    mask_null = torch.zeros_like(mask)
    for i, t in enumerate(ts):
        ab = abar[int(t)].view(1, 1, 1, 1)
        tb = torch.full((2 * b,), int(t), device=dev, dtype=torch.long)
        cond = torch.cat([z, mask, z_inp], dim=1)
        uncond = torch.cat([z, mask_null, z_inp], dim=1)
        both = torch.cat([uncond, cond], dim=0)
        with torch.autocast("cuda", torch.bfloat16):
            eps_u, eps_c = model(both, tb).float().chunk(2, dim=0)
        eps = eps_u + scale * (eps_c - eps_u)
        z0 = (z - (1 - ab).sqrt() * eps) / ab.sqrt()
        z0 = z0.clamp(-float(model.x0_clip), float(model.x0_clip))
        z0 = mask * z0 + (1 - mask) * z_inp
        if i + 1 < len(ts):
            abp = abar[int(ts[i + 1])].view(1, 1, 1, 1)
            eps_proj = (z - ab.sqrt() * z0) / (1 - ab).sqrt()
            z = abp.sqrt() * z0 + (1 - abp).sqrt() * eps_proj
    return z0


def summarize(s11, images, backgrounds, holes):
    rows = []
    for i, h in enumerate(holes):
        im = images[i].permute(1, 2, 0).contiguous().numpy().copy()
        bg = backgrounds[i].permute(1, 2, 0).contiguous().numpy()
        outside = np.asarray(h) < 0.05
        mae = float(np.abs(im.astype(np.float32) - bg.astype(np.float32))[outside].mean())
        rows.append(dict(contrast=s11.crack_contrast(im, h),
                         mask_iou=s11.otsu_mask_iou(im, h),
                         outside_bg_mae_0_255=mae))
    res = {"n": len(rows)}
    for k in ("contrast", "mask_iou", "outside_bg_mae_0_255"):
        v = np.asarray([r[k] for r in rows], np.float32)
        res[k + "_median"] = round(float(np.nanmedian(v)), 4)
        res[k + "_p25"] = round(float(np.nanquantile(v, .25)), 4)
        res[k + "_p75"] = round(float(np.nanquantile(v, .75)), 4)
    return res


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    here = Path(__file__).parent
    ap.add_argument("--s11", default=str(here / "11_train_inpaint_and_distill.py"))
    ap.add_argument("--ckpt", default="experiments/EXP_010_masked_inpaint_teacher_hardlatent/ckpt_inpaint_teacher.pt")
    ap.add_argument("--base_ckpt", default="experiments/EXP_003_latent_tiny_ldm/checkpoints/ckpt_step_015000.pt")
    ap.add_argument("--scales", nargs="+", type=float, default=[1.0, 1.5, 2.0, 3.0])
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--latent_mask_thr", type=float, default=0.5)
    ap.add_argument("--out", default="experiments/teacher_mask_guidance_hardlatent")
    args = ap.parse_args()
    if not args.scales or any(s < 1.0 for s in args.scales):
        raise ValueError("guidance scales must be >= 1")

    s11 = load_s11(args.s11)
    dev = s11.DEV
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    unet, _, vae, _, scaling = s11._HELP["04b"].build_latent_stack(args.base_ckpt, dev)
    teacher, _ = s11.add_lora(unet, conv_targets=("conv_shortcut",))
    teacher = s11.extend_conv_in(teacher)
    teacher = s11.TeacherAdapter(teacher).to(dev)
    ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
    if ck.get("cond") != "clean_bg_hardlatent_v2":
        raise RuntimeError(f"expected clean_bg_hardlatent_v2 checkpoint, got {ck.get('cond')!r}")
    teacher.load_state_dict(ck["unet_state"])
    teacher.x0_clip = float(ck["x0_clip"])
    teacher.eval()
    vae.requires_grad_(False)

    abar = s11.ab1000()
    ts = s11.ts_grid_teacher(args.steps, dev)
    bg_latents, bg_imgs = s11.build_eval_bg_latents(vae, scaling, args.n, dev)
    _, holes = s11.build_eval_holes(args.n)
    val = pd.read_csv("data/manifests/val_locked_1000_balanced.csv")
    real_pos = val[val["label"] == 1].reset_index(drop=True)
    real_pos_256 = s11._HELP["04b"].load_real_256(real_pos, "cpu")
    real_crack_128, _ = s11.build_real_crack_reference(real_pos, real_pos_256)
    real_pos_128 = (
        s11._HELP["04b"].downsample_128(real_pos_256.float() / 255.0) * 255
    ).round().to(torch.uint8)
    kid_src = s11._HELP["04"].kid_fid
    outputs = {float(g): [] for g in args.scales}

    for i in range(0, args.n, 16):
        k = min(16, args.n - i)
        zinp = bg_latents[i:i + k].to(dev).float()
        hs = holes[i:i + k]
        ml_cpu = torch.from_numpy(np.stack(hs).copy())[:, None].float()
        ml = ml_cpu.to(dev)
        ml32_soft = torch.nn.functional.interpolate(ml, size=(32, 32), mode="area")
        ml32_hard = (ml32_soft > args.latent_mask_thr).float()
        bg01 = bg_imgs[i:i + k].float() / 255.0
        for scale in args.scales:
            z0 = sample_guided(teacher, zinp, ml32_hard, abar, ts, float(scale),
                               s11.SEED + 999 + i, dev)
            raw = s11.decode_basis(vae, z0, scaling)
            img = (ml_cpu * raw + (1 - ml_cpu) * bg01).clamp(0, 1)
            outputs[float(scale)].append((img * 255).round().to(torch.uint8))
            del z0, raw, img
        del zinp, hs, ml_cpu, ml, ml32_soft, ml32_hard, bg01

    rows, summaries = [], {}
    for scale in args.scales:
        scale = float(scale)
        images = torch.cat(outputs[scale])
        result = summarize(s11, images, bg_imgs, holes)
        gen_128 = (
            s11._HELP["04b"].downsample_128(images.float() / 255.0) * 255
        ).round().to(torch.uint8)
        kid = kid_src(gen_128, real_pos_128, dev, min(100, args.n), min(50, max(1, args.n // 4)))
        gen_cracks = []
        for i, h in enumerate(holes):
            image_u8 = images[i].permute(1, 2, 0).contiguous().numpy()
            crop = s11.crop_masked_tile(image_u8, h).copy()
            gen_cracks.append(torch.from_numpy(crop).permute(2, 0, 1))
        crack_kid = kid_src(torch.stack(gen_cracks), real_crack_128, dev,
                            min(100, args.n), min(50, max(1, args.n // 4)))
        result.update(pos_KID_mean_128=float(kid["KID_mean"]),
                      pos_KID_std_128=float(kid["KID_std"]),
                      pos_FID_128=float(kid["FID"]),
                      crack_crop_KID_mean_128=float(crack_kid["KID_mean"]),
                      crack_crop_KID_std_128=float(crack_kid["KID_std"]))
        summaries[f"scale_{scale:g}"] = result
        rows.append(dict(guidance_scale=scale, **result))
        outputs[scale] = images
    metadata = dict(checkpoint=args.ckpt, checkpoint_cond=ck.get("cond"),
                    x0_clip=teacher.x0_clip, steps=args.steps, n=args.n,
                    latent_mask_thr=args.latent_mask_thr,
                    initial_noise_seed="SEED + 999 + batch_start; same across scales",
                    elapsed_seconds=round(time.perf_counter() - t0, 2))
    summaries["metadata"] = metadata
    json.dump(summaries, open(out / "metrics.json", "w"), indent=2)
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)

    n_grid = min(8, args.n)
    bg01 = bg_imgs[:n_grid].float() / 255.0
    mask_img = torch.from_numpy(np.stack(holes[:n_grid]).copy())[:, None].expand(-1, 3, -1, -1).float()
    grid = [bg01, mask_img]
    grid.extend(outputs[float(g)][:n_grid].float() / 255.0 for g in args.scales)
    s11.save_grid(grid, out / "guidance_grid.png")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()

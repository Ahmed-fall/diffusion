"""No-training ablation of VAE decode and final pixel compositing.

Uses the same teacher, eval backgrounds, masks, latent hard-mask threshold,
and per-batch seeds as script 11. Saves raw decoded, feathered, and hard-pixel
composites plus crack contrast/IoU and outside-background error summaries.
"""
import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch


def load_s11(path):
    spec = importlib.util.spec_from_file_location("s11", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def image_metrics(s11, images_u8, bg_u8, holes):
    rows = []
    for i, h in enumerate(holes):
        im = images_u8[i].permute(1, 2, 0).contiguous().numpy().copy()
        bg = bg_u8[i].permute(1, 2, 0).contiguous().numpy()
        outside = np.asarray(h) < 0.05
        mae = float(np.abs(im.astype(np.float32) - bg.astype(np.float32))[outside].mean())
        rows.append(dict(
            contrast=s11.crack_contrast(im, h),
            mask_iou=s11.otsu_mask_iou(im, h),
            outside_bg_mae_0_255=mae,
        ))
    return rows


def summarize(rows):
    result = {}
    for key in ("contrast", "mask_iou", "outside_bg_mae_0_255"):
        vals = np.asarray([r[key] for r in rows], np.float32)
        result[key + "_median"] = round(float(np.nanmedian(vals)), 4)
        result[key + "_p25"] = round(float(np.nanquantile(vals, 0.25)), 4)
        result[key + "_p75"] = round(float(np.nanquantile(vals, 0.75)), 4)
    return result


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    here = Path(__file__).parent
    ap.add_argument("--s11", default=str(here / "11_train_inpaint_and_distill.py"))
    ap.add_argument("--ckpt", default="experiments/EXP_010_masked_inpaint_teacher_hardlatent/ckpt_inpaint_teacher.pt")
    ap.add_argument("--base_ckpt", default="experiments/EXP_003_latent_tiny_ldm/checkpoints/ckpt_step_015000.pt")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--latent_mask_thr", type=float, default=0.5)
    ap.add_argument("--pixel_hard_thr", type=float, default=0.5)
    ap.add_argument("--out", default="experiments/pixel_blend_probe_hardlatent")
    args = ap.parse_args()

    s11 = load_s11(args.s11)
    dev = s11.DEV
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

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
    ts = s11.ts_grid_teacher(20, dev)
    bg_latents, bg_imgs = s11.build_eval_bg_latents(vae, scaling, args.n, dev)
    _, holes = s11.build_eval_holes(args.n)

    all_raw, all_soft, all_hard = [], [], []
    for i in range(0, args.n, 16):
        k = min(16, args.n - i)
        zinp = bg_latents[i:i + k].to(dev).float()
        masks_np = holes[i:i + k]
        ml_cpu = torch.from_numpy(np.stack(masks_np).copy())[:, None].float()
        ml = ml_cpu.to(dev)
        ml32_soft = torch.nn.functional.interpolate(ml, size=(32, 32), mode="area")
        ml32_hard = (ml32_soft > args.latent_mask_thr).float()
        z0 = s11.sample_inpaint(teacher, zinp, ml32_hard, abar, ts, seed=s11.SEED + 999 + i)
        raw = s11.decode_basis(vae, z0, scaling)
        bg01 = bg_imgs[i:i + k].float() / 255.0
        soft = (ml_cpu * raw + (1 - ml_cpu) * bg01).clamp(0, 1)
        hard_px = (ml_cpu > args.pixel_hard_thr).float()
        hard = (hard_px * raw + (1 - hard_px) * bg01).clamp(0, 1)
        all_raw.append((raw * 255).round().to(torch.uint8))
        all_soft.append((soft * 255).round().to(torch.uint8))
        all_hard.append((hard * 255).round().to(torch.uint8))
        del zinp, ml_cpu, ml, ml32_soft, ml32_hard, z0, raw, soft, hard, hard_px

    raw_u8, soft_u8, hard_u8 = map(torch.cat, (all_raw, all_soft, all_hard))
    metric_rows = {
        "raw_decoded": image_metrics(s11, raw_u8, bg_imgs, holes),
        "feathered_pixel_blend": image_metrics(s11, soft_u8, bg_imgs, holes),
        "hard_pixel_blend": image_metrics(s11, hard_u8, bg_imgs, holes),
    }
    summaries = {name: summarize(rows) for name, rows in metric_rows.items()}
    summaries["metadata"] = dict(
        checkpoint=args.ckpt,
        checkpoint_cond=ck.get("cond"),
        x0_clip=teacher.x0_clip,
        n=int(args.n),
        latent_mask_thr=float(args.latent_mask_thr),
        pixel_hard_thr=float(args.pixel_hard_thr),
        elapsed_seconds=round(time.perf_counter() - start, 2),
    )
    json.dump(summaries, open(out / "metrics.json", "w"), indent=2)

    k = min(8, args.n)
    bg01 = bg_imgs[:k].float() / 255.0
    mask_img = torch.from_numpy(np.stack(holes[:k]).copy())[:, None].expand(-1, 3, -1, -1).float()
    s11.save_grid([bg01, mask_img, raw_u8[:k].float() / 255.0,
                   soft_u8[:k].float() / 255.0, hard_u8[:k].float() / 255.0],
                  out / "blend_ablation_grid.png")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()

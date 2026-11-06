"""No-training teacher DDIM step-count ablation on fixed eval inputs."""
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


def summarize(s11, images, backgrounds, holes):
    per_image = []
    for i, h in enumerate(holes):
        im = images[i].permute(1, 2, 0).contiguous().numpy().copy()
        bg = backgrounds[i].permute(1, 2, 0).contiguous().numpy()
        outside = np.asarray(h) < 0.05
        mae = float(np.abs(im.astype(np.float32) - bg.astype(np.float32))[outside].mean())
        per_image.append(dict(
            contrast=s11.crack_contrast(im, h),
            mask_iou=s11.otsu_mask_iou(im, h),
            outside_bg_mae_0_255=mae,
        ))
    summary = {"n": len(per_image)}
    for key in ("contrast", "mask_iou", "outside_bg_mae_0_255"):
        vals = np.asarray([r[key] for r in per_image], np.float32)
        summary[key + "_median"] = round(float(np.nanmedian(vals)), 4)
        summary[key + "_p25"] = round(float(np.nanquantile(vals, 0.25)), 4)
        summary[key + "_p75"] = round(float(np.nanquantile(vals, 0.75)), 4)
    return summary


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    here = Path(__file__).parent
    ap.add_argument("--s11", default=str(here / "11_train_inpaint_and_distill.py"))
    ap.add_argument("--ckpt", default="experiments/EXP_010_masked_inpaint_teacher_hardlatent/ckpt_inpaint_teacher.pt")
    ap.add_argument("--base_ckpt", default="experiments/EXP_003_latent_tiny_ldm/checkpoints/ckpt_step_015000.pt")
    ap.add_argument("--steps", nargs="+", type=int, default=[20, 50, 100])
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--latent_mask_thr", type=float, default=0.5)
    ap.add_argument("--out", default="experiments/teacher_steps_ablation_hardlatent")
    args = ap.parse_args()
    if any(s <= 0 or s > 1000 for s in args.steps):
        raise ValueError("each --steps value must be in [1, 1000]")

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
    bg_latents, bg_imgs = s11.build_eval_bg_latents(vae, scaling, args.n, dev)
    _, holes = s11.build_eval_holes(args.n)
    samples = {int(s): {"raw": [], "feathered": []} for s in args.steps}

    for i in range(0, args.n, 16):
        k = min(16, args.n - i)
        zinp = bg_latents[i:i + k].to(dev).float()
        masks_np = holes[i:i + k]
        ml_cpu = torch.from_numpy(np.stack(masks_np).copy())[:, None].float()
        ml32_soft = torch.nn.functional.interpolate(ml_cpu.to(dev), size=(32, 32), mode="area")
        ml32_hard = (ml32_soft > args.latent_mask_thr).float()
        bg01 = bg_imgs[i:i + k].float() / 255.0
        for n_steps in args.steps:
            ts = s11.ts_grid_teacher(n_steps, dev)
            z0 = s11.sample_inpaint(teacher, zinp, ml32_hard, abar, ts,
                                    seed=s11.SEED + 999 + i)
            raw = s11.decode_basis(vae, z0, scaling)
            feathered = (ml_cpu * raw + (1.0 - ml_cpu) * bg01).clamp(0, 1)
            samples[int(n_steps)]["raw"].append((raw * 255).round().to(torch.uint8))
            samples[int(n_steps)]["feathered"].append((feathered * 255).round().to(torch.uint8))
            del z0, raw, feathered
        del zinp, ml_cpu, ml32_soft, ml32_hard, bg01

    summaries = {}
    rows = []
    for n_steps in args.steps:
        n_steps = int(n_steps)
        for mode in ("raw", "feathered"):
            images = torch.cat(samples[n_steps][mode])
            result = summarize(s11, images, bg_imgs, holes)
            summaries[f"{mode}_{n_steps}_steps"] = result
            rows.append(dict(mode=mode, steps=n_steps, **result))
            samples[n_steps][mode] = images

    meta = dict(
        checkpoint=args.ckpt,
        checkpoint_cond=ck.get("cond"),
        x0_clip=teacher.x0_clip,
        n=int(args.n),
        steps=[int(s) for s in args.steps],
        latent_mask_thr=float(args.latent_mask_thr),
        initial_noise_seed="SEED + 999 + batch_start; same across step counts",
        elapsed_seconds=round(time.perf_counter() - t0, 2),
    )
    summaries["metadata"] = meta
    json.dump(summaries, open(out / "metrics.json", "w"), indent=2)
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)

    k = min(8, args.n)
    bg01 = bg_imgs[:k].float() / 255.0
    mask_img = torch.from_numpy(np.stack(holes[:k]).copy())[:, None].expand(-1, 3, -1, -1).float()
    step_cols = [int(s) for s in args.steps]
    for mode in ("raw", "feathered"):
        grid = [bg01, mask_img]
        grid.extend(samples[s][mode][:k].float() / 255.0 for s in step_cols)
        s11.save_grid(grid, out / f"{mode}_steps_grid.png")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()

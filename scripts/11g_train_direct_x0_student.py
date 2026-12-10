"""Train/evaluate a direct one-step x0 student for the inpainting teacher.

Teacher targets are generated offline with the EXP-014 teacher's 20-step
projected DDIM sampler. Student inputs are [z_T, hard mask, clean background
latent], and its output is the final x0 latent directly; it does not invert an
epsilon prediction at t=999.
"""
import argparse
import os
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

AMP_DTYPE = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8) else torch.float16


def load_s11(path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("s11", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@torch.no_grad()
def teacher_sample_from_noise(model, z_inp, mask, eps_in, abar, ts, dev):
    """Same projected DDIM update as script 11, accepting explicit z_T noise."""
    z = eps_in
    lim = getattr(model, "x0_clip", None)
    for i, t in enumerate(ts):
        ab = abar[int(t)].view(1, 1, 1, 1)
        tb = torch.full((z.shape[0],), int(t), device=dev, dtype=torch.long)
        cond = torch.cat([z, mask, z_inp], dim=1)
        with torch.autocast("cuda", AMP_DTYPE):
            eps = model(cond, tb).float()
        z0 = (z - (1 - ab).sqrt() * eps) / ab.sqrt()
        if lim is not None:
            z0 = z0.clamp(-float(lim), float(lim))
        z0 = mask * z0 + (1 - mask) * z_inp
        abp = (abar[int(ts[i + 1])].view(1, 1, 1, 1)
               if i + 1 < len(ts) else torch.ones_like(ab))
        eps_projected = (z - ab.sqrt() * z0) / (1 - ab).sqrt()
        z = abp.sqrt() * z0 + (1 - abp).sqrt() * eps_projected
    return z0


def build_mask_bank(s11, mask_path):
    raw = np.load(mask_path).astype(np.float32)
    holes = [s11.make_hole(m, dilate_px=6, feather=4.0) for m in raw]
    soft = F.interpolate(torch.from_numpy(np.stack(holes))[:, None],
                         size=(32, 32), mode="area")
    hard = (soft > 0.5).to(torch.float16)
    return hard, holes


@torch.no_grad()
def generate_pairs(tag, n, mask_ids, bg_ids, masks, bg_latents, teacher,
                   abar, ts, dev, seed, batch=16):
    rng = np.random.default_rng(seed)
    mi = rng.choice(mask_ids, size=n, replace=True)
    bi = rng.choice(bg_ids, size=n, replace=True)
    g = torch.Generator(device=dev).manual_seed(seed + 1000)
    xs = {k: [] for k in ("noise", "mask", "bg", "target")}
    started = time.perf_counter()
    for start in range(0, n, batch):
        end = min(start + batch, n)
        sel_m = torch.as_tensor(mi[start:end], dtype=torch.long)
        sel_b = torch.as_tensor(bi[start:end], dtype=torch.long)
        mask = masks[sel_m].float().to(dev)
        z_inp = bg_latents[sel_b].float().to(dev)
        noise = torch.randn(z_inp.shape, generator=g, device=dev)
        target = teacher_sample_from_noise(teacher, z_inp, mask, noise, abar, ts, dev)
        for key, value in (("noise", noise), ("mask", mask), ("bg", z_inp), ("target", target)):
            xs[key].append(value.detach().to(device="cpu", dtype=torch.float16))
        if end % max(batch, 256) == 0 or end == n:
            print(f"[pairs {tag}] {end}/{n} in {time.perf_counter() - started:.1f}s", flush=True)
    out = {k: torch.cat(v, dim=0).contiguous() for k, v in xs.items()}
    out["mask_ids"] = torch.from_numpy(mi.astype(np.int64))
    out["bg_ids"] = torch.from_numpy(bi.astype(np.int64))
    return out


def pairs_loss(model, pairs, dev, batch=64, beta=0.05, hole_weight=10.0):
    losses = []
    for start in range(0, len(pairs["target"]), batch):
        end = min(start + batch, len(pairs["target"]))
        noise = pairs["noise"][start:end].float().to(dev)
        mask = pairs["mask"][start:end].float().to(dev)
        bg = pairs["bg"][start:end].float().to(dev)
        target = pairs["target"][start:end].float().to(dev)
        t = torch.full((end - start,), 999, device=dev, dtype=torch.long)
        with torch.autocast("cuda", AMP_DTYPE):
            pred = model(torch.cat([noise, mask, bg], dim=1), t).float()
        weight = 1.0 + hole_weight * mask
        loss = (F.smooth_l1_loss(pred, target, beta=beta, reduction="none") * weight).mean()
        losses.append(float(loss.item()))
    return float(np.mean(losses))


@torch.no_grad()
def sample_student(model, z_inp, mask, seed, dev):
    g = torch.Generator(device=dev).manual_seed(seed)
    noise = torch.randn(z_inp.shape, generator=g, device=dev)
    t = torch.full((z_inp.shape[0],), 999, device=dev, dtype=torch.long)
    with torch.autocast("cuda", AMP_DTYPE):
        z0 = model(torch.cat([noise, mask, z_inp], dim=1), t).float()
    return mask * z0 + (1 - mask) * z_inp


@torch.no_grad()
def evaluate_student(s11, student, vae, scaling, bg_latents, bg_imgs,
                     holes, masks_lat, real_pos_128, real_neg_128,
                     real_crack_128, real_crack_contrast, out_dir, n, dev,
                     seed):
    generated = []
    for start in range(0, n, 16):
        end = min(start + 16, n)
        z_inp = bg_latents[start:end].float().to(dev)
        m_lat = masks_lat[start:end].float().to(dev)
        z0 = sample_student(student, z_inp, m_lat, seed + 999 + start, dev)
        raw = s11.decode_basis(vae, z0, scaling)
        mpx = torch.from_numpy(np.stack(holes[start:end]).copy())[:, None].float()
        bg01 = bg_imgs[start:end].float() / 255.0
        im = (mpx * raw + (1 - mpx) * bg01).clamp(0, 1)
        generated.append((im * 255).round().to(torch.uint8))
    gen = torch.cat(generated)[:n]
    gen01 = gen.float() / 255.0
    gen128 = (s11._HELP["04b"].downsample_128(gen01) * 255).round().to(torch.uint8)
    subset, n_sub = min(100, n), min(50, max(1, n // 4))
    pos = s11._HELP["04"].kid_fid(gen128, real_pos_128, dev, subset, n_sub)
    neg = s11._HELP["04"].kid_fid(gen128, real_neg_128, dev, subset, n_sub)
    cracks, contrasts, ious = [], [], []
    for i, hole in enumerate(holes[:n]):
        im = gen[i].permute(1, 2, 0).contiguous().numpy()
        cracks.append(torch.from_numpy(s11.crop_masked_tile(im, hole).copy()).permute(2, 0, 1))
        contrasts.append(s11.crack_contrast(im, hole))
        ious.append(s11.otsu_mask_iou(im, hole))
    crack_metric = s11._HELP["04"].kid_fid(torch.stack(cracks), real_crack_128,
                                           dev, subset, n_sub)
    result = dict(
        n_generated=int(n), steps=1,
        pos_KID_mean_128=float(pos["KID_mean"]), pos_KID_std_128=float(pos["KID_std"]),
        pos_FID_128=float(pos["FID"]), bg_family_KID_128=float(neg["KID_mean"]),
        crack_crop_KID_mean_128=float(crack_metric["KID_mean"]),
        crack_crop_KID_std_128=float(crack_metric["KID_std"]),
        crack_contrast_real_median=float(np.nanmedian(real_crack_contrast)),
        crack_contrast_generated_median=float(np.nanmedian(contrasts)),
        crack_contrast_retention=float(np.nanmedian(contrasts) / np.nanmedian(real_crack_contrast)),
        mask_otsu_iou_median=float(np.nanmedian(ious)),
    )
    s11.save_grid([bg_imgs[:8].float() / 255.0,
                   torch.from_numpy(np.stack(holes[:8]).copy())[:, None].expand(-1, 3, -1, -1).float(),
                   gen[:8].float() / 255.0], out_dir / "student_direct_grid.png")
    return result


def main():
    ap = argparse.ArgumentParser()
    here = Path(__file__).parent
    ap.add_argument("--s11", default=str(here / "11_train_inpaint_and_distill.py"))
    ap.add_argument("--teacher_ckpt", default="experiments/EXP_014_masked_inpaint_teacher_geomaug/ckpt_inpaint_teacher.pt")
    ap.add_argument("--base_ckpt", default="experiments/EXP_003_latent_tiny_ldm/checkpoints/ckpt_step_015000.pt")
    ap.add_argument("--val_csv", default="data/manifests/val_locked_1000_balanced.csv")
    ap.add_argument("--mask_bank", default=os.environ.get("DIFFRES_MASK_BANK", "experiments/EXP_005_mask_synthesis/synthetic_masks_fp16.npy"))
    ap.add_argument("--bg_manifest", default=os.environ.get("DIFFRES_BG_MANIFEST", "data/manifests/background_manifest.csv"))
    ap.add_argument("--out_dir", default="experiments/EXP_015_student_direct_x0")
    ap.add_argument("--train_pairs", type=int, default=4096)
    ap.add_argument("--val_pairs", type=int, default=256)
    ap.add_argument("--eval_n", type=int, default=256)
    ap.add_argument("--student_iters", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--pair_batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--hole_weight", type=float, default=10.0)
    ap.add_argument("--huber_beta", type=float, default=0.05)
    ap.add_argument("--val_every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.train_pairs, args.val_pairs, args.eval_n = 64, 16, 16
        args.student_iters, args.batch, args.pair_batch, args.val_every = 20, 8, 8, 5
        args.out_dir += "_smoke"
    if min(args.train_pairs, args.val_pairs, args.eval_n, args.student_iters,
           args.batch, args.pair_batch) < 1:
        raise ValueError("pair counts, batch sizes, eval size, and iterations must be positive")

    s11 = load_s11(args.s11)
    dev = s11.DEV
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_out = out / "ckpt_student_direct_x0.pt"
    if ckpt_out.exists():
        raise FileExistsError(f"refusing to overwrite existing student checkpoint: {ckpt_out}")

    unet, _, vae, _, scaling = s11._HELP["04b"].build_latent_stack(args.base_ckpt, dev)
    unet, _ = s11.add_lora(unet, conv_targets=("conv_shortcut",))
    unet = s11.extend_conv_in(unet)
    teacher = s11.TeacherAdapter(unet).to(dev)
    ck = torch.load(args.teacher_ckpt, map_location=dev, weights_only=False)
    expected_cond = "clean_bg_hardlatent_geomaug_local_v1"
    if ck.get("cond") != expected_cond:
        raise RuntimeError(f"expected {expected_cond}, got {ck.get('cond')!r}")
    teacher.load_state_dict(ck["unet_state"])
    teacher.x0_clip = float(ck["x0_clip"])
    teacher.eval()
    vae.requires_grad_(False)
    abar = s11.ab1000()
    ts = s11.ts_grid_teacher(20, dev)

    # Keep student training masks separate from the fixed 256-mask evaluation set.
    hard_bank, all_holes = build_mask_bank(s11, args.mask_bank)
    n_masks = len(all_holes)
    eval_ids = np.random.RandomState(s11.SEED + 5).choice(
        n_masks, min(args.eval_n, n_masks), replace=False)
    remaining = np.setdiff1d(np.arange(n_masks), eval_ids, assume_unique=False)
    split_rng = np.random.default_rng(args.seed + 91)
    split_rng.shuffle(remaining)
    n_val_masks = min(max(1, len(remaining) // 4), max(1, args.val_pairs // 4))
    val_mask_ids, train_mask_ids = remaining[:n_val_masks], remaining[n_val_masks:]
    if not len(train_mask_ids):
        raise ValueError("mask bank has no masks left for student training")

    bg_manifest = pd.read_csv(args.bg_manifest)
    n_bg = len(bg_manifest)
    bg_latents_all, _ = s11.build_eval_bg_latents(vae, scaling, n_bg, dev)
    bg_rng = np.random.default_rng(args.seed + 92)
    bg_order = bg_rng.permutation(n_bg)
    n_val_bg = min(max(1, n_bg // 5), max(1, args.val_pairs // 8))
    val_bg_ids, train_bg_ids = bg_order[:n_val_bg], bg_order[n_val_bg:]

    train_pairs = generate_pairs("train", args.train_pairs, train_mask_ids, train_bg_ids,
                                 hard_bank, bg_latents_all, teacher, abar, ts, dev,
                                 args.seed + 10, args.pair_batch)
    val_pairs = generate_pairs("val", args.val_pairs, val_mask_ids, val_bg_ids,
                              hard_bank, bg_latents_all, teacher, abar, ts, dev,
                              args.seed + 20, args.pair_batch)
    torch.save(dict(train=train_pairs, val=val_pairs,
                    train_mask_ids=train_mask_ids, val_mask_ids=val_mask_ids,
                    eval_mask_ids=eval_ids, train_bg_ids=train_bg_ids,
                    val_bg_ids=val_bg_ids), out / "teacher_pairs.pt")

    student = s11.TinyUNet().to(dev)
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.student_iters, eta_min=2e-5)
    ema = s11.StudentEMA(student)
    scaler = (torch.amp.GradScaler("cuda", enabled=(AMP_DTYPE == torch.float16))
              if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler")
              else torch.cuda.amp.GradScaler(enabled=(AMP_DTYPE == torch.float16)))
    train_rng = torch.Generator().manual_seed(args.seed + 30)
    best_val = float("inf")
    best_ema_state = None
    started = time.perf_counter()

    def val_loss():
        losses = []
        for start in range(0, args.val_pairs, args.batch):
            end = min(start + args.batch, args.val_pairs)
            noise = val_pairs["noise"][start:end].float().to(dev)
            mask = val_pairs["mask"][start:end].float().to(dev)
            bg = val_pairs["bg"][start:end].float().to(dev)
            target = val_pairs["target"][start:end].float().to(dev)
            t = torch.full((end - start,), 999, device=dev, dtype=torch.long)
            with torch.autocast("cuda", AMP_DTYPE):
                pred = student(torch.cat([noise, mask, bg], dim=1), t).float()
            weight = 1.0 + args.hole_weight * mask
            losses.append(float((F.smooth_l1_loss(pred, target, beta=args.huber_beta,
                                                   reduction="none") * weight).mean().item()))
        return float(np.mean(losses))

    for it in range(1, args.student_iters + 1):
        ids = torch.randint(args.train_pairs, (args.batch,), generator=train_rng)
        noise = train_pairs["noise"][ids].float().to(dev)
        mask = train_pairs["mask"][ids].float().to(dev)
        bg = train_pairs["bg"][ids].float().to(dev)
        target = train_pairs["target"][ids].float().to(dev)
        t = torch.full((args.batch,), 999, device=dev, dtype=torch.long)
        student.train()
        with torch.autocast("cuda", AMP_DTYPE):
            pred = student(torch.cat([noise, mask, bg], dim=1), t).float()
        weight = 1.0 + args.hole_weight * mask
        loss = (F.smooth_l1_loss(pred, target, beta=args.huber_beta,
                                reduction="none") * weight).mean()
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        ema.update(student, it)

        if it == 1 or it % args.val_every == 0 or it == args.student_iters:
            ema.swap_in(student)
            student.eval()
            with torch.no_grad():
                vl = val_loss()
            if vl < best_val:
                best_val = vl
                best_ema_state = {k: v.detach().cpu().clone()
                                  for k, v in student.state_dict().items()}
            ema.swap_out(student)
            print(f"[student x0] {it}/{args.student_iters} train {loss.item():.5f} "
                  f"val {vl:.5f} best {best_val:.5f}", flush=True)

    raw_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
    torch.save(dict(student_state=raw_state, ema_state=best_ema_state,
                    best_val_loss=best_val, args=vars(args), kind="direct_x0_student",
                    teacher_ckpt=args.teacher_ckpt, teacher_cond=ck.get("cond"),
                    mask_split="train/val/eval masks are disjoint",
                    background_split="train and val backgrounds are disjoint"), ckpt_out)

    # Evaluate the EMA student on the fixed EXP-005 eval mask set and standard backgrounds.
    student.load_state_dict(best_ema_state)
    student.eval()
    eval_bg_latents, eval_bg_imgs = s11.build_eval_bg_latents(
        vae, scaling, args.eval_n, dev)
    eval_holes = [all_holes[i] for i in eval_ids]
    eval_masks = hard_bank[torch.as_tensor(eval_ids, dtype=torch.long)]
    val = pd.read_csv("data/manifests/val_locked_1000_balanced.csv")
    pos = val[val["label"] == 1].reset_index(drop=True)
    neg = val[val["label"] == 0].reset_index(drop=True)
    real_pos_256 = s11._HELP["04b"].load_real_256(pos, "cpu")
    real_neg_256 = s11._HELP["04b"].load_real_256(neg, "cpu")
    real_crack_128, real_crack_contrast = s11.build_real_crack_reference(pos, real_pos_256)
    real_pos_128 = (s11._HELP["04b"].downsample_128(real_pos_256.float() / 255) * 255).round().to(torch.uint8)
    real_neg_128 = (s11._HELP["04b"].downsample_128(real_neg_256.float() / 255) * 255).round().to(torch.uint8)
    metrics = evaluate_student(s11, student, vae, scaling, eval_bg_latents,
                               eval_bg_imgs, eval_holes, eval_masks,
                               real_pos_128, real_neg_128, real_crack_128,
                               real_crack_contrast, out, args.eval_n, dev,
                               s11.SEED)
    metrics.update(steps=1, student_kind="direct x0, EMA selected by held-out teacher-target loss",
                   teacher_ckpt=args.teacher_ckpt,
                   best_val_huber=best_val,
                   elapsed_train_and_pair_seconds=round(time.perf_counter() - started, 2))
    json.dump(metrics, open(out / "eval_student_direct_x0.json", "w"), indent=2)
    print("[11g] done", json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()

"""Teacher probe: where does the crack get lost? No training, ~minutes.

Uses real training composites (positives only) and the retrained teacher.
All numbers are in latent space inside the hole cells (W = m_lat > 0.05), per sample, median over samples:

  strength  = |W(x - z_inp)|^2 / |W(z_true - z_inp)|^2   1.0 = as strong as the real crack
  recovery  = 1 - |W(x - z_true)|^2 / |W(z_true - z_inp)|^2   1 = exact, 0 = no better than bg

Blocks:
  A. ceiling   strength of the training target z* = m*z_true + (1-m)*z_inp (soft-mask dilution alone)
  B. one-step  x0 predicted from a training-style input at t = 950..100 (+ mask ablation S:
               how much x0 changes when the mask is zeroed / swapped; at t>=800 the crack can only
               come from the mask, at t<=500 it is partly visible in the noisy input)
  C. sampling  full 20-step sample: as shipped (soft re-blend), hard re-blend, mask zeroed

Run from scripts/ next to 11_train_inpaint_and_distill.py:
    python 11b_teacher_probe.py --ckpt experiments/EXP_006_masked_inpaint_teacher/ckpt_inpaint_teacher.pt
"""
import argparse
import importlib.util
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def load_s11(path):
    spec = importlib.util.spec_from_file_location("s11", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sq(x):
    return (x ** 2).sum(dim=(1, 2, 3))


def med(x):
    return round(float(torch.median(x).item()), 3)


def strength(x, z_inp, z_true, W):
    return sq(W * (x - z_inp)) / sq(W * (z_true - z_inp)).clamp_min(1e-8)


def recovery(x, z_inp, z_true, W):
    return 1 - sq(W * (x - z_true)) / sq(W * (z_true - z_inp)).clamp_min(1e-8)


@torch.no_grad()
def one_step(model, abar, z_star, z_inp, m_in, t, dev):
    g = torch.Generator(device=dev).manual_seed(1000 + t)
    eps = torch.randn(z_star.shape, generator=g, device=dev)
    ab = abar[t].view(1, 1, 1, 1)
    z_t = ab.sqrt() * z_star + (1 - ab).sqrt() * eps
    tb = torch.full((z_star.shape[0],), t, device=dev, dtype=torch.long)
    with torch.autocast("cuda", torch.bfloat16):
        e = model(torch.cat([z_t, m_in, z_inp], 1), tb)
    return (z_t - (1 - ab).sqrt() * e.float()) / ab.sqrt()


@torch.no_grad()
def sample(model, abar, z_inp, m_in, m_blend, ts, lim, dev, seed=0):
    """Same loop as sample_inpaint in script 11 v2, with separate model-input and blend masks."""
    B = z_inp.shape[0]
    g = torch.Generator(device=dev).manual_seed(seed)
    z = torch.randn(z_inp.shape, generator=g, device=dev)
    z0 = z_inp
    for i, t in enumerate(ts):
        ab = abar[t].view(1, 1, 1, 1)
        tb = torch.full((B,), int(t), device=dev, dtype=torch.long)
        with torch.autocast("cuda", torch.bfloat16):
            e = model(torch.cat([z, m_in, z_inp], 1), tb)
        z0 = (z - (1 - ab).sqrt() * e.float()) / ab.sqrt()
        if lim is not None:
            z0 = z0.clamp(-lim, lim)
        z0 = m_blend * z0 + (1 - m_blend) * z_inp
        if i + 1 < len(ts):
            abp = abar[int(ts[i + 1])].view(1, 1, 1, 1)
            e = (z - ab.sqrt() * z0) / (1 - ab).sqrt()
            z = abp.sqrt() * z0 + (1 - abp).sqrt() * e
    return z0


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    here = Path(__file__).parent
    ap.add_argument("--s11", default=str(here / "11_train_inpaint_and_distill.py"))
    ap.add_argument("--base_ckpt", default="experiments/EXP_003_latent_tiny_ldm/checkpoints/ckpt_step_015000.pt")
    ap.add_argument("--ckpt", default="experiments/EXP_006_masked_inpaint_teacher/ckpt_inpaint_teacher.pt")
    ap.add_argument("--scarcity_ccic_csv", default="data/manifests/subset_scarcity_50_pos.csv")
    ap.add_argument("--scarcity_c5_csv", default="data/manifests/subset_crack500_scarcity_50.csv")
    ap.add_argument("--bg_manifest", default="data/manifests/background_manifest.csv")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--hard_thr", type=float, default=0.0,
                    help=">0: binarize latent holes (m>thr), for a teacher trained with a hard latent hole")
    ap.add_argument("--lim_mode", choices=["run", "mine"], default="run",
                    help="run: 99.9th pct of |z| over z_true+z_inp (as the completed run); mine: v2 patch")
    ap.add_argument("--out", default="experiments/probe_teacher")
    args = ap.parse_args()

    s11 = load_s11(args.s11)
    dev = s11.DEV
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print("[probe] sampler has z_lim (v2 patch):", "z_lim" in inspect.signature(s11.sample_inpaint).parameters)

    # ---- teacher
    unet, _, vae, _, scaling = s11._HELP["04b"].build_latent_stack(args.base_ckpt, dev)
    teacher, _ = s11.add_lora(unet, conv_targets=("conv_shortcut",))
    teacher = s11.extend_conv_in(teacher)
    teacher = s11.TeacherAdapter(teacher).to(dev)
    ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
    teacher.load_state_dict(ck["unet_state"])
    teacher.eval()
    vae.requires_grad_(False)
    a = ck.get("args", {})
    print(f"[probe] ckpt cond tag={ck.get('cond')!r} kind={ck.get('kind')!r} "
          f"hole_w={a.get('hole_w')} iters={a.get('teacher_iters')} lr={a.get('lr')} batch={a.get('batch')}")

    # ---- training composites (positives only)
    pos = pd.read_csv(args.scarcity_ccic_csv)
    pos = pos[pos["label"] == 1]
    c5 = pd.read_csv(args.scarcity_c5_csv)
    bg = pd.read_csv(args.bg_manifest)
    fac = s11.CompositeFactory(pos, c5, bg[bg["source"] == "ccic_negative"]["filepath"].tolist(),
                               bg[bg["source"] == "crack500_nocrack"]["filepath"].tolist(),
                               vae, scaling, dev, n_bg=1)
    T = fac.finalize()
    if args.lim_mode == "run":
        zs = torch.cat([T["z_true"].float().abs().flatten(), T["z_inp"].float().abs().flatten()])
        q, mult = 0.999, 1.0
    else:
        zs = T["z_true"].float().abs().flatten()
        q, mult = 0.9995, 1.1
    zs = zs[torch.randperm(zs.numel(), generator=torch.Generator().manual_seed(0))[:2_000_000]]
    lim = mult * float(torch.quantile(zs, q))
    # Match the exact clamp saved by the completed run when probing that run.
    # The alternate "mine" mode intentionally uses the attached patch's limit.
    if args.lim_mode == "run" and ck.get("x0_clip") is not None:
        lim = float(ck["x0_clip"])
    teacher.x0_clip = lim
    if hasattr(s11, "_CFG"):
        s11._CFG["z_lim"] = lim
    print(f"[probe] x0 clamp = +/-{lim:.2f} ({args.lim_mode})")

    pidx = [i for i, r in enumerate(fac.recs) if r["M"].max() > 0]
    idx = pidx[::max(1, len(pidx) // args.n)][:args.n]
    z_true = T["z_true"][idx].float().to(dev)
    z_inp = T["z_inp"][idx].float().to(dev)
    m = T["m_lat"][idx].float().to(dev)
    if args.hard_thr > 0:
        m = (m > args.hard_thr).float()
    W = (m > 0.05).float()
    hard = W.clone()
    z_star = m * z_true + (1 - m) * z_inp
    abar = s11.ab1000()
    rows = []

    # ---- A: ceiling from the soft-mask target
    Q = strength(z_star, z_inp, z_true, W)
    print(f"\n[A] soft-mask target keeps {med(Q)} of the real crack strength (median); "
          f"mean m_lat on hole cells = {float((m * W).sum() / W.sum()):.2f}")

    # ---- B: one-step x0 sweep + mask ablation
    zero, shuf = torch.zeros_like(m), m.roll(1, 0)
    for t in (950, 850, 700, 500, 300, 100):
        x = one_step(teacher, abar, z_star, z_inp, m, t, dev)
        x0 = one_step(teacher, abar, z_star, z_inp, zero, t, dev)
        xs = one_step(teacher, abar, z_star, z_inp, shuf, t, dev)
        den = sq(W * (z_true - z_inp)).clamp_min(1e-8)
        rows.append(dict(block="B one-step", what=f"t={t}",
                         strength=med(strength(x, z_inp, z_true, W)),
                         recovery=med(recovery(x, z_inp, z_true, W)),
                         S_mask_zeroed=med(sq(W * (x - x0)) / den),
                         S_mask_swapped=med(sq(W * (x - xs)) / den)))

    # ---- C: full sampling
    ts = s11.ts_grid_teacher(20, dev)
    outs = {
        "as shipped (soft re-blend)": sample(teacher, abar, z_inp, m, m, ts, lim, dev),
        "hard re-blend": sample(teacher, abar, z_inp, m, hard, ts, lim, dev),
        "mask zeroed (model input)": sample(teacher, abar, z_inp, zero, m, ts, lim, dev),
    }
    try:
        outs["script-11 sample_inpaint as-is"] = s11.sample_inpaint(teacher, z_inp, m, abar, ts)
    except Exception as e:  # local script may differ
        print("[probe] could not call script-11 sample_inpaint:", repr(e))
    rows.append(dict(block="A ceiling", what="target z* (soft mask)",
                     strength=med(Q), recovery=med(recovery(z_star, z_inp, z_true, W))))
    for k, z in outs.items():
        rows.append(dict(block="C 20-step", what=k, strength=med(strength(z, z_inp, z_true, W)),
                         recovery=med(recovery(z, z_inp, z_true, W))))
    df = pd.DataFrame(rows).sort_values("block", kind="stable")
    print("\n" + df.to_string(index=False))
    df.to_csv(out / "probe.csv", index=False)

    # ---- grid: GT | input | x0@850 | x0@500 | sample (shipped) | sample (hard re-blend)
    sel = np.linspace(0, len(idx) - 1, min(8, len(idx))).astype(int)
    sel_t = torch.as_tensor(sel)
    dec = lambda z: s11.decode_basis(vae, z[sel_t.to(z.device)], scaling)
    px = lambda k: torch.stack([torch.from_numpy((fac.recs[idx[i]][k] + 1) / 2).clamp(0, 1).permute(2, 0, 1)
                                for i in sel]).float()
    s11.save_grid([px("I_true"), px("I_inp"),
                   dec(one_step(teacher, abar, z_star, z_inp, m, 850, dev)),
                   dec(one_step(teacher, abar, z_star, z_inp, m, 500, dev)),
                   dec(outs["as shipped (soft re-blend)"]), dec(outs["hard re-blend"])], out / "probe_grid.png")

    # ---- D: same teacher on the EVAL inputs (pristine bg + EXP_005 synthetic holes), vs training composites
    dens_gap = None
    try:
        bg_lat, bg_imgs = s11.build_eval_bg_latents(vae, scaling, args.n, dev)
        ml_e, hs = s11.build_eval_holes(args.n)
        z_inp_e, m_e = bg_lat.float().to(dev), ml_e.float().to(dev)
        if args.hard_thr > 0:
            m_e = (m_e > args.hard_thr).float()
        W_e = (m_e > 0.05).float()
        dens = lambda x, zi, Wm: sq(Wm * (x - zi)) / Wm.sum(dim=(1, 2, 3)).clamp_min(1.0)   # painted energy per hole cell
        xe_soft = sample(teacher, abar, z_inp_e, m_e, m_e, ts, lim, dev)
        xe_hard = sample(teacher, abar, z_inp_e, m_e, W_e, ts, lim, dev)
        xt_hard = outs["hard re-blend"]
        d_rows = [
            ("real crack (train composites)", dens(z_true, z_inp, W), W, m),
            ("train composites, shipped", dens(outs["as shipped (soft re-blend)"], z_inp, W), W, m),
            ("train composites, hard re-blend", dens(xt_hard, z_inp, W), W, m),
            ("EVAL synthetic holes, shipped", dens(xe_soft, z_inp_e, W_e), W_e, m_e),
            ("EVAL synthetic holes, hard re-blend", dens(xe_hard, z_inp_e, W_e), W_e, m_e),
        ]
        d2 = pd.DataFrame([dict(what=k, painted_energy_per_hole_cell=med(v),
                                hole_cell_fraction=round(float(Wm.mean()), 3),
                                mean_m_on_hole_cells=round(float((mm * Wm).sum() / Wm.sum()), 3))
                           for k, v, Wm, mm in d_rows])
        print("\n[D] train composites vs eval inputs (same teacher, same sampler)\n" + d2.to_string(index=False))
        d2.to_csv(out / "probe_eval.csv", index=False)
        dens_gap = float(d2.iloc[3, 1]) / max(float(d2.iloc[1, 1]), 1e-8)
        # eval grid (pixel-blended like evaluate_model): bg | hole | sample shipped | sample hard
        k8 = torch.arange(min(8, args.n))
        bg01 = bg_imgs[k8].float() / 255.0
        ml_px = torch.stack([torch.from_numpy(hs[i]) for i in k8.tolist()])[:, None].float()
        pb = lambda x: ml_px * s11.decode_basis(vae, x[k8.to(x.device)], scaling) + (1 - ml_px) * bg01
        s11.save_grid([bg01, ml_px.expand(-1, 3, -1, -1), pb(xe_soft), pb(xe_hard)], out / "probe_eval_grid.png")

        # E: compare pixel-space crack signal under matched train/eval sampling.
        # Both paths use the same VAE decoder and feathered pixel composition.
        def pixel_summary(z_sample, masks_px, backgrounds_px, name):
            decoded = s11.decode_basis(vae, z_sample, scaling)
            composed = (masks_px * decoded + (1 - masks_px) * backgrounds_px).clamp(0, 1)
            u8 = (composed * 255).round().to(torch.uint8)
            contrasts, ious = [], []
            for ii in range(len(u8)):
                image_u8 = u8[ii].permute(1, 2, 0).contiguous().numpy()
                mask_np = masks_px[ii, 0].numpy()
                contrasts.append(s11.crack_contrast(image_u8, mask_np))
                ious.append(s11.otsu_mask_iou(image_u8, mask_np))
            return dict(what=name, contrast_median=round(float(np.nanmedian(contrasts)), 3),
                        contrast_p25=float(np.nanquantile(contrasts, .25)),
                        mask_iou_median=round(float(np.nanmedian(ious)), 3))

        train_px_masks = torch.from_numpy(np.stack([fac.recs[i]["M"] for i in idx]))[:, None].float()
        train_bg_px = torch.from_numpy(np.stack([fac.recs[i]["I_inp"] for i in idx]))
        train_bg_px = (train_bg_px.permute(0, 3, 1, 2).float() + 1) / 2
        train_pixels = pixel_summary(xt_hard, train_px_masks, train_bg_px, "train composites")
        eval_px_masks = torch.from_numpy(np.stack(hs).copy())[:, None].float()
        eval_bg_px = bg_imgs.float() / 255.0
        eval_pixels = pixel_summary(xe_hard, eval_px_masks, eval_bg_px, "eval synthetic masks")
        d3 = pd.DataFrame([train_pixels, eval_pixels])
        print("\n[E] decoded and feathered pixel outputs\n" + d3.to_string(index=False))
        d3.to_csv(out / "probe_pixel_eval.csv", index=False)

        # F: isolate mask shape from background variation. Reuse eval backgrounds
        # and initial noise, while pairing each eval mask with the closest-area
        # training mask. Both outputs use the same pixel compositor.
        train_area = m.mean(dim=(1, 2, 3))
        eval_area = m_e.mean(dim=(1, 2, 3))
        pair_idx = (eval_area[:, None] - train_area[None, :]).abs().argmin(dim=1)
        m_train_paired = m[pair_idx]
        m_px_train_paired = train_px_masks[pair_idx.cpu()]
        z_trainmask = sample(teacher, abar, z_inp_e, m_train_paired,
                             m_train_paired, ts, lim, dev, seed=0)
        z_evalmask = sample(teacher, abar, z_inp_e, m_e, m_e, ts, lim, dev, seed=0)
        paired_train_pixels = pixel_summary(z_trainmask, m_px_train_paired,
                                            eval_bg_px, "train-like mask on eval bg")
        paired_eval_pixels = pixel_summary(z_evalmask, eval_px_masks,
                                           eval_bg_px, "eval mask on eval bg")
        paired_train_pixels["matched_latent_area_median"] = round(
            float(torch.median((train_area[pair_idx] - eval_area).abs())), 4)
        paired_eval_pixels["matched_latent_area_median"] = paired_train_pixels["matched_latent_area_median"]
        d4 = pd.DataFrame([paired_train_pixels, paired_eval_pixels])
        print("\n[F] area-matched masks, same eval backgrounds and noise\n" + d4.to_string(index=False))
        d4.to_csv(out / "probe_paired_masks.csv", index=False)
        raw_train = s11.decode_basis(vae, z_trainmask[:8], scaling)
        raw_eval = s11.decode_basis(vae, z_evalmask[:8], scaling)
        paired_train_img = (m_px_train_paired[:8] * raw_train
                            + (1 - m_px_train_paired[:8]) * eval_bg_px[:8]).clamp(0, 1)
        paired_eval_img = (eval_px_masks[:8] * raw_eval
                           + (1 - eval_px_masks[:8]) * eval_bg_px[:8]).clamp(0, 1)
        s11.save_grid([eval_bg_px[:8],
                       m_px_train_paired[:8].expand(-1, 3, -1, -1), paired_train_img,
                       eval_px_masks[:8].expand(-1, 3, -1, -1), paired_eval_img],
                      out / "probe_paired_masks_grid.png")
    except Exception as e:  # keep A-C results even if the local script's eval helpers differ
        print("[probe] block D skipped:", repr(e))

    # ---- rough hints (thresholds are judgment, not standards)
    g = lambda blk, what, col: float(df[(df.block == blk) & (df.what == what)][col].iloc[0])
    print("\n[hints]")
    q = med(Q)
    if q < 0.75:
        print(f" - soft-mask dilution: even a perfect model reaches only {q} of real strength; "
              "sampler re-blend squares it. Fix: hard latent hole for target + sampler blend, feather in pixels only.")
    if g("B one-step", "t=850", "S_mask_zeroed") < 0.05:
        print(" - mask barely changes x0 at t=850: the model is not using the mask for generation "
              "(conditioning/training-signal problem: undertrained conv_in/LoRA, weak hole signal).")
    if g("B one-step", "t=500", "recovery") < 0.4:
        print(" - weak even at t=500: denoiser itself is weak in the hole -> training signal / data / capacity.")
    s_ship = g("C 20-step", "as shipped (soft re-blend)", "strength")
    if g("C 20-step", "hard re-blend", "strength") > s_ship + 0.1:
        print(" - hard re-blend is clearly stronger: re-blend dilution is hurting sampling.")
    if s_ship < 0.5 * max(g("B one-step", "t=500", "strength"), 1e-3):
        print(" - contrast is lost between the t=500 one-step x0 and the 20-step sample -> sampling path.")
    if dens_gap is not None:
        print(f" - eval/train painted-energy ratio (shipped sampler) = {dens_gap:.2f}: "
              + ("generalization gap -> the teacher paints much less on synthetic holes + pristine bg than on training composites."
                 if dens_gap < 0.6 else "no big gap -> latent generation holds on eval inputs; look after the sampler (decode, pixel blend, metric)."))
    json.dump(dict(ckpt_meta=dict(cond=ck.get("cond"), args=a), n=len(idx)), open(out / "meta.json", "w"),
              indent=2, default=str)


if __name__ == "__main__":
    main()

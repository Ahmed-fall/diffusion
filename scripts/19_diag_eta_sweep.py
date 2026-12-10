"""Weeks-4 Stage 2, script 19 (diag): DDIM eta sweep for latent texture.

diag 16-18 established: the taesd domain carries the real texture band, but
EXP-014 (and the texture-aware fine-tune EXP-014b) output FORCED smooth x0s
because the model's posterior mean is intrinsically low-frequency at every
timestep (t=100 reconstruction fails too). A deterministic eta=0 DDIM drawn
from a single z_T then follows the mean; eta>0 injects posterior noise at each
step, restoring per-sample high-frequency variance the mean trajectory loses.

Sweep eta in {0, 0.5, 1.0} on the same 32 masks / bgs / seeds used by the
smoke gate and diag 17 and print lapvar / contrast / IoU vs those references.
Writes records/diag_eta_sweep.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


def main():
    here = Path(__file__).parent.resolve()
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher_ckpt", default="experiments/EXP_014_masked_inpaint_teacher_geomaug/ckpt_inpaint_teacher.pt")
    ap.add_argument("--base_ckpt", default="experiments/EXP_003_latent_tiny_ldm/checkpoints/ckpt_step_015000.pt")
    ap.add_argument("--mask_bank", default="experiments/EXP_005_mask_synthesis/synthetic_masks_fp16.npy")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--etas", default="0,0.5,1.0")
    ap.add_argument("--out_json", default="records/diag_eta_sweep.json")
    args = ap.parse_args()

    import importlib.util
    spec = importlib.util.spec_from_file_location("s11", here / "11_train_inpaint_and_distill.py")
    s11 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s11)
    spec12 = importlib.util.spec_from_file_location("s12", here / "12_rejection_gate_and_dsyn.py")
    s12 = importlib.util.module_from_spec(spec12)
    spec12.loader.exec_module(s12)
    dev = s11.DEV
    torch.set_grad_enabled(False)

    unet, _, vae, _, scaling = s11._HELP["04b"].build_latent_stack(args.base_ckpt, dev)
    unet, _ = s11.add_lora(unet, conv_targets=("conv_shortcut",))
    unet = s11.extend_conv_in(unet)
    ck = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=False)
    unet.load_state_dict({k.removeprefix("unet."): v for k, v in ck["unet_state"].items()}, strict=True)
    model = s11.TeacherAdapter(unet, x0_clip=float(ck["x0_clip"])).to(dev).eval()
    vae.requires_grad_(False)
    abar = s11.ab1000()
    ts = s11.ts_grid_teacher(20, dev)

    raw = np.load(args.mask_bank).astype(np.float32)
    rng = np.random.RandomState(s11.SEED + 5)
    idx = rng.choice(len(raw), args.n, replace=False)
    holes = np.stack([s11.make_hole(raw[k], dilate_px=6, feather=4.0) for k in idx])
    ml32 = ((torch.nn.functional.interpolate(torch.from_numpy(holes)[:, None],
                                             size=(32, 32), mode="area")) > 0.5).float()
    if int((ml32 > 0).float().sum()) == 0:
        raise RuntimeError("hard latent masks collapsed to empty")
    bg_latents, bg_imgs = s11.build_eval_bg_latents(vae, scaling, args.n, dev)

    def gen_batch(eta):
        outs = []
        for i0 in range(0, args.n, 16):
            i1 = min(i0 + 16, args.n)
            zinp = bg_latents[i0:i1].float().to(dev)
            ml = ml32[i0:i1].float().to(dev)
            z0 = eta_inpaint(model, zinp, ml, abar, ts, seed=s11.SEED + 999 + i0, eta=eta)
            raw_img = s11.decode_basis(vae, z0, scaling)
            mpx = torch.from_numpy(holes[i0:i1].copy())[:, None].float()
            outs.append((mpx * raw_img + (1 - mpx) * (bg_imgs[i0:i1].float() / 255.0)).clamp(0, 1))
        return torch.cat(outs)

    out = {}
    for eta_str in args.etas.split(","):
        eta = float(eta_str)
        g01 = gen_batch(eta)
        lv, cs, ios = [], [], []
        for i in range(args.n):
            im01 = g01[i].permute(1, 2, 0).contiguous().numpy()
            im_u8 = (im01 * 255).round().astype(np.uint8)
            lv.append(s12.lapvar_128(s12.crop_square(im01, holes[i])))
            cs.append(s11.crack_contrast(im_u8, holes[i]))
            ios.append(s11.otsu_mask_iou(im_u8, holes[i]))
        lv, cs, ios = map(np.array, (lv, cs, ios))
        out[f"eta_{eta_str}"] = dict(
            lapvar_median=float(np.median(lv)), lapvar_mean=float(lv.mean()),
            lapvar_p90=float(np.percentile(lv, 90)),
            contrast_median=float(np.nanmedian(cs)),
            otsu_iou_median=float(np.nanmedian(ios)),
            seed_note="per-chunk seeds SEED+999+i0; baseline references in records/diag_thin_mask_lapvar.json",
        )
        print(f"[19] eta={eta_str:>4s}: lapvar med {out[f'eta_{eta_str}']['lapvar_median']:.4f} "
              f"mean {out[f'eta_{eta_str}']['lapvar_mean']:.4f} p90 {out[f'eta_{eta_str}']['lapvar_p90']:.4f} "
              f"| contrast {out[f'eta_{eta_str}']['contrast_median']:.4f} "
              f"| IoU {out[f'eta_{eta_str}']['otsu_iou_median']:.4f}", flush=True)
        s11.gc_cuda()
    model.cpu()
    vae.cpu()
    s11.gc_cuda()
    json.dump(out, open(args.out_json, "w"), indent=2)
    print("[19] done ->", args.out_json)


@torch.no_grad()
def eta_inpaint(model, z_inp0, m_lat, abar, ts, seed, eta):
    """Projected DDIM with eta-controllable posterior noise injection."""
    g = torch.Generator(device=z_inp0.device).manual_seed(seed)
    B = z_inp0.shape[0]
    z = torch.randn((B, 4, 32, 32), generator=g, device=z_inp0.device)
    lim = getattr(model, "x0_clip", None)
    for i, t in enumerate(ts):
        tb = torch.full((B,), int(t), device=z.device, dtype=torch.long)
        ab = abar[int(t)].view(1, 1, 1, 1)
        with torch.autocast("cuda", torch.bfloat16):
            eps = model(torch.cat([z, m_lat, z_inp0], dim=1), tb)
        z0 = (z - (1 - ab).sqrt() * eps.float()) / ab.sqrt()
        if lim is not None:
            z0 = z0.clamp(-float(lim), float(lim))
        z0 = m_lat * z0 + (1 - m_lat) * z_inp0
        abp = (abar[int(ts[i + 1])].view(1, 1, 1, 1)
               if i + 1 < len(ts) else torch.ones_like(ab))
        eps_projected = (z - ab.sqrt() * z0) / (1 - ab).sqrt()
        if eta > 0:
            # Standard DDIM stochastic form: sigma covers posterior noise,
            # remaining variance goes to the deterministic eps-scaled step.
            sigma = float(eta) * torch.sqrt(
                (1 - abp) / (1 - ab).clamp_min(1e-12)) * torch.sqrt(
                (1 - ab / abp.clamp_min(1e-12)).clamp_min(0))
            coeff = torch.sqrt((1 - abp - sigma * sigma).clamp_min(0))
            z = abp.sqrt() * z0 + coeff * eps_projected + sigma * torch.randn(
                z.shape, generator=g, device=z.device)
        else:
            z = abp.sqrt() * z0 + (1 - abp).sqrt() * eps_projected
    return z0


if __name__ == "__main__":
    main()

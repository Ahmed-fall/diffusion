"""Weeks-4 Stage 2, script 17 (diag): thin-mask lapvar sweep at inference.

Follow-up to records/diag_vae_ceiling.json: the VAE domain can carry ~5.9
median lapvar, but EXP-014 teacher generation on the EXP-005 mask domain
yields ~0.70. Evidence so far says the blobby EXP-005 mask domain is a prime
suspect (earlier mask-shape probe: train-like masks scored 52.7 contrast /
0.552 IoU vs EXP-005 domain 28.3 / 0.405).

This script resamples the SAME 32 eval-seed masks of EXP-005 (same bg latents,
same seeds as the smoke gate) into thin mask domains — skeletonize + disk
dilate to widths 2/4/6 px — and samples the unchanged EXP-014 teacher on each
variant. Output: per-variant lapvar / contrast / IoU on the crop tiles, so the
cheapest sharpening lever can be picked before any retraining.

Writes records/diag_thin_mask_lapvar.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.morphology import binary_dilation, disk, skeletonize


def main():
    here = Path(__file__).parent.resolve()
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher_ckpt", default="experiments/EXP_014_masked_inpaint_teacher_geomaug/ckpt_inpaint_teacher.pt")
    ap.add_argument("--base_ckpt", default="experiments/EXP_003_latent_tiny_ldm/checkpoints/ckpt_step_015000.pt")
    ap.add_argument("--mask_bank", default="experiments/EXP_005_mask_synthesis/synthetic_masks_fp16.npy")
    ap.add_argument("--widths", default="2,4,6,raw")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--out_json", default="records/diag_thin_mask_lapvar.json")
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
    bg_latents, bg_imgs = s11.build_eval_bg_latents(vae, scaling, args.n, dev)

    out = {}
    for wstr in args.widths.split(","):
        holes = []
        if wstr == "raw":
            for k in idx:
                holes.append((raw[k] > 0.5).astype(np.float32))
            tag = "raw"
        else:
            r = int(wstr)
            tag = f"thin{r * 2 + 1}px"
            for k in idx:
                b = raw[k] > 0.5
                sk = skeletonize(b)
                holes.append(binary_dilation(sk, disk(r)).astype(np.float32))
        holes = np.stack(holes)
        ml32 = (torch.nn.functional.interpolate(
            torch.from_numpy(holes)[:, None], size=(32, 32), mode="area") > 0.5).float()
        n_cells = int((ml32 == 1).float().sum(dim=(2, 3)).mean().item())
        if n_cells == 0:
            out[tag] = dict(n_latent_cells=0, error="mask vanishes at 32x32")
            continue
        cps, lps, cks, ios = [], [], [], []
        for i0 in range(0, args.n, 16):
            i1 = min(i0 + 16, args.n)
            zinp = bg_latents[i0:i1].float().to(dev)
            ml = ml32[i0:i1].to(dev)
            z0 = s11.sample_inpaint(model, zinp, ml, abar, ts, seed=s11.SEED + 999 + i0)
            im_hat = s11.decode_basis(vae, z0, scaling)
            mpx = torch.from_numpy(holes[i0:i1].copy())[:, None].float()
            imgs = (mpx * im_hat + (1 - mpx) * (bg_imgs[i0:i1].float() / 255.0)).clamp(0, 1)
            for j in range(i0, i1):
                im01 = imgs[j - i0].permute(1, 2, 0).contiguous().numpy()
                im_u8 = (im01 * 255).round().astype(np.uint8)
                cps.append(s12.lapvar_128(s12.crop_square(im01, holes[j])))
                cks.append(s11.crack_contrast(im_u8, holes[j]))
                ios.append(s11.otsu_mask_iou(im_u8, holes[j]))
        cps, cks, ios = map(np.array, (cps, cks, ios))
        out[tag] = dict(
            n_latent_cells=n_cells,
            lapvar_median=round(float(np.median(cps)), 4),
            lapvar_mean=round(float(cps.mean()), 4),
            contrast_median=round(float(np.nanmedian(cks)), 4),
            otsu_iou_median=round(float(np.nanmedian(ios)), 4),
        )
        print(f"[17] {tag:>9s}: cells {n_cells:3d} | lapvar med {out[tag]['lapvar_median']:.4f} "
              f"| contrast {out[tag]['contrast_median']:.4f} | IoU {out[tag]['otsu_iou_median']:.4f}", flush=True)

    band = json.load(open("records/diag_vae_ceiling.json"))
    rtp20 = band["roundtrip_real"]["p20"]
    for tag, d in out.items():
        d["roundtrip_p20_ref"] = rtp20
    model.cpu()
    vae.cpu()
    s11.gc_cuda()
    json.dump(out, open(args.out_json, "w"), indent=2)
    print("[17] done ->", args.out_json)


if __name__ == "__main__":
    main()

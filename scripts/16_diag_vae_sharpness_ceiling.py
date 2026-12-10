"""Weeks-4 Stage 2, script 16 (diag): VAE round-trip sharpness ceiling.

Answers one question before any teacher-side sharpening work: is the
generated-vs-real lapvar gap (gen median ~0.70 vs real band p20 4.97) a
property the teacher generation pathway can fix, or an intrinsic ceiling of
the taesd latent round-trip the whole device shares?

Procedure (uses the exact same 50 CRACK500 rows, crops, and lapvar code as
the gate calibration in scripts/12):
1. raw band: crop_square(lapscale) on native 256 real images (baseline).
2. round-trip: encode(real 256) -> z*scaling (latent units) -> decode -> the
   same crops -> lapvar. If round-trip lapvar collapses to the generated
   level, every latent-inpaint device inherits that ceiling and the band must
   be recalibrated to a fair domain instead.
3. amplitude probe: fraction of |z|>0.9*x0_clip (0.0-1. clip headroom) inside
   crack-hole latent cells for the real encoded latents.

Writes records/diag_vae_ceiling.json and prints a verdict.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image


def load_s12(path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("s12", Path(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    here = Path(__file__).parent.resolve()
    ap = argparse.ArgumentParser()
    ap.add_argument("--s12", default=str(here / "12_rejection_gate_and_dsyn.py"))
    ap.add_argument("--s04b", default=str(here / "04b_evaluate_latent.py"))
    ap.add_argument("--scarcity_c5_csv", default="data/manifests/subset_crack500_scarcity_50.csv")
    ap.add_argument("--base_ckpt", default="experiments/EXP_003_latent_tiny_ldm/checkpoints/ckpt_step_015000.pt")
    ap.add_argument("--x0_clip", type=float, default=2.625)
    ap.add_argument("--out_json", default="records/diag_vae_ceiling.json")
    args = ap.parse_args()

    s12 = load_s12(args.s12)
    import importlib.util
    spec = importlib.util.spec_from_file_location("s04b", args.s04b)
    s04b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s04b)
    dev = s12.DEV

    crops_real, lv_real = s12.real_defect_data(args.scarcity_c5_csv, n=50)
    print(f"[16] raw real band: p05={np.percentile(lv_real, 5):.3f} p20={np.percentile(lv_real, 20):.3f} "
          f"med={np.median(lv_real):.3f} p99={np.percentile(lv_real, 99):.3f}", flush=True)

    _, _, vae, _, scaling = s04b.build_latent_stack(args.base_ckpt, dev)
    vae.requires_grad_(False)
    df = pd.read_csv(args.scarcity_c5_csv)
    imgs256, masks256 = [], []
    for _, row in df.head(50).iterrows():
        img = np.asarray(Image.open(row["filepath"]).convert("RGB").resize((256, 256), Image.BILINEAR), np.float32) / 255.0
        msk = np.asarray(Image.open(row["mask_filepath"]).convert("L").resize((256, 256), Image.BILINEAR), np.float32) / 255.0
        imgs256.append(img)
        masks256.append(msk)
    imgs256 = np.stack(imgs256)

    x = torch.from_numpy(imgs256).permute(0, 3, 1, 2).float().to(dev) * 2.0 - 1.0
    lat_raw, amp_over = [], []
    for i in range(0, x.shape[0], 16):
        z = vae.encode(x[i:i + 16], return_dict=False)[0].float() * scaling
        hi = 0.9 * args.x0_clip
        mstack = torch.from_numpy(np.stack(masks256[i:i + 16]).copy()).to(dev)
        m32 = torch.nn.functional.interpolate(mstack[:, None], size=(32, 32), mode="area")
        hm32 = (m32 > 0.05).float()
        zn = z.permute(0, 2, 3, 1)
        inside = zn[hm32.squeeze(1) > 0]
        if inside.numel():
            amp_over.append(float((inside.abs() > hi).float().mean().item()))
        lat_raw.append((z / scaling).cpu())
    z_all = torch.cat(lat_raw)
    frac_clip = float(np.mean(amp_over)) if amp_over else float("nan")

    lv_rt = []
    zc = (z_all * scaling).to(dev)
    outs = []
    for i in range(0, zc.shape[0], 16):
        with torch.autocast("cuda", torch.bfloat16):
            im = (vae.decode(zc[i:i + 16]).sample + 1) / 2
        outs.append(im.clamp(0, 1).float().cpu())
    rt01 = torch.cat(outs).permute(0, 2, 3, 1).numpy()
    for i in range(50):
        lv_rt.append(s12.lapvar_128(s12.crop_square(rt01[i], masks256[i])))
    lv_rt = np.array(lv_rt)
    print(f"[16] round-trip band: p05={np.percentile(lv_rt, 5):.3f} p20={np.percentile(lv_rt, 20):.3f} "
          f"med={np.median(lv_rt):.3f} p99={np.percentile(lv_rt, 99):.3f} "
          f"mean={lv_rt.mean():.3f}", flush=True)

    ratio_med = float(np.median(lv_rt) / max(1e-9, np.median(lv_real)))
    ratio_p20 = float(np.percentile(lv_rt, 20) / max(1e-9, np.percentile(lv_real, 20)))
    verdict = ("VAE_IS_NOT_THE_CEILING: latent pathway carries most of the real texture "
               "(median ratio %.2f); teacher-side sharpening is viable" % ratio_med if ratio_med >= 0.6 else
               "VAE_IS_THE_CEILING: round-trip collapses to generated level; no latent-"
               "inpaint device can hit the native real band; recalibrate the gate band "
               "to a same-domain (round-tripped) scale")
    res = dict(
        raw_real=dict(p05=float(np.percentile(lv_real, 5)), p20=float(np.percentile(lv_real, 20)),
                      median=float(np.median(lv_real)), p99=float(np.percentile(lv_real, 99))),
        roundtrip_real=dict(p05=float(np.percentile(lv_rt, 5)), p20=float(np.percentile(lv_rt, 20)),
                            median=float(np.median(lv_rt)), p99=float(np.percentile(lv_rt, 99)),
                            mean=float(lv_rt.mean())),
        gen_reference=dict(median=0.697, mean=0.7535, source="experiments/_smoke/EXP_016_smoke/gate_table.csv"),
        roundtrip_median_over_raw_median=ratio_med,
        roundtrip_p20_over_raw_p20=ratio_p20,
        x0_clip=args.x0_clip, frac_latent_over_0p9clip=frac_clip,
        verdict=verdict,
    )
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(args.out_json, "w"), indent=2)
    print("[16]", json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()

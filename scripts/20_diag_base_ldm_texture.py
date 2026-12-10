"""Weeks-4 Stage 2, script 20 (diag): base-EXP-003 texture capacity check.

Questions the family-level smoothness hypothesis: can the EXP-003 latent LDM
(the tiny UNet the teachers LoRA-adapt, trained in the same standardized
taesd latent space) sample class-1 cracks with RT-band lapvar itself? If its
20-step DDIM samples are ALSO smooth (~0.7) the smoothing is a property of the
whole eps-MSE latent family, so any teacher-side retrain of this class without
a texture objective will stay smooth, and the honest fix is the RT-calibrated
gate band plus an explicit texture-preserving device. Writes
records/diag_base_ldm_texture.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


def main():
    here = Path(__file__).parent.resolve()
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_ckpt", default="experiments/EXP_003_latent_tiny_ldm/checkpoints/ckpt_step_015000.pt")
    ap.add_argument("--mask_bank", default="experiments/EXP_005_mask_synthesis/synthetic_masks_fp16.npy")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--out_json", default="records/diag_base_ldm_texture.json")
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
    vae.requires_grad_(False)
    abar = s11.ab1000()
    ts = s11.ts_grid_teacher(args.steps, dev)

    raw = np.load(args.mask_bank).astype(np.float32)
    rng = np.random.RandomState(s11.SEED + 5)
    idx = rng.choice(len(raw), args.n, replace=False)
    holes = np.stack([s11.make_hole(raw[k], dilate_px=6, feather=4.0) for k in idx])

    g = torch.Generator(device=dev).manual_seed(s11.SEED)
    z = torch.randn((args.n, 4, 32, 32), generator=g, device=dev)
    lb = torch.full((args.n,), 1, device=dev, dtype=torch.long)
    for i, t in enumerate(ts):
        tb = torch.full((args.n,), int(t), device=dev, dtype=torch.long)
        ab = abar[int(t)].view(1, 1, 1, 1)
        with torch.autocast("cuda", torch.bfloat16):
            eps = unet(z, tb, class_labels=lb).sample.float()
        z0 = (z - (1 - ab).sqrt() * eps) / ab.sqrt()
        abp = (abar[int(ts[i + 1])].view(1, 1, 1, 1)
               if i + 1 < len(ts) else torch.ones_like(ab))
        eps_projected = (z - ab.sqrt() * z0) / (1 - ab).sqrt()
        z = abp.sqrt() * z0 + (1 - abp).sqrt() * eps_projected
    imgs = s11.decode_basis(vae, z0.clamp(-2.7, 2.7), scaling)
    lv = np.array([s12.lapvar_128((imgs[i] * 255).round().to(torch.uint8)
                                  .permute(1, 2, 0).contiguous().numpy())
                   for i in range(args.n)])
    gt_mask01 = holes
    lv_gen = float(np.median(lv))
    ref = json.load(open("records/diag_vae_ceiling.json"))
    res = dict(
        steps=args.steps, n=args.n,
        base_ldm_lapvar_median=lv_gen, base_ldm_lapvar_mean=float(lv.mean()),
        base_ldm_lapvar_p90=float(np.percentile(lv, 90)),
        roundtrip_real_median=ref["roundtrip_real"]["median"],
        generated_teacher_reference=ref["gen_reference"]["median"],
        ratio_base_over_gen=lv_gen / max(1e-9, ref["gen_reference"]["median"]),
    )
    unet.cpu()
    vae.cpu()
    s11.gc_cuda()
    json.dump(res, open(args.out_json, "w"), indent=2)
    print("[20]", json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()

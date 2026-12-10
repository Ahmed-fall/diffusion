"""Weeks-4 Stage 2, script 18 (diag): teacher capacity for sharp latents.

diag 16 proved the taesd round-trip can carry the real band's lapvar
(median 5.92 on the same crops where EXP-014 generation yields 0.70). diag 17
proved mask shape does not restore texture. This script pins the failure:
starting the projected inpaint trajectory FROM PARTIAL NOISE of the real
composite, z_init = sqrt(ab_t)*z_true + sqrt(1-ab_t)*eps, and finishing to t=0
— at several start timesteps. If reconstruction from low noise (t<=300) stays
sharp (~RT band), the model REPRESENTS sharp latents and the smoothness in free
mode is a posterior-mean/trajectory effect (fixable by loss/sampler changes on
the existing ckpt). If even t=100 reconstruction is smooth, the tiny UNet+loss
as-is cannot carry texture and a retrain rethink is needed.

Also records eta>0 DDIM variants at the best start-t (stochastic x0 draw) to
see whether samples alone already break the smoothness.

Writes records/diag_recon_sharpness.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image


NO_IDX = None


def main():
    here = Path(__file__).parent.resolve()
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher_ckpt", default="experiments/EXP_014_masked_inpaint_teacher_geomaug/ckpt_inpaint_teacher.pt")
    ap.add_argument("--base_ckpt", default="experiments/EXP_003_latent_tiny_ldm/checkpoints/ckpt_step_015000.pt")
    ap.add_argument("--scarcity_c5_csv", default="data/manifests/subset_crack500_scarcity_50.csv")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--start_ts", default="900,700,500,300,200,100")
    ap.add_argument("--out_json", default="records/diag_recon_sharpness.json")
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
    ts_full = s11.ts_grid_teacher(20, dev)

    df = pd.read_csv(args.scarcity_c5_csv).head(args.n)
    bg_fps = pd.read_csv("data/manifests/background_manifest.csv")["filepath"].tolist()
    recs = []
    for i, (_, row) in enumerate(df.iterrows()):
        img = Image.open(row["filepath"]).convert("RGB").resize((256, 256), Image.BILINEAR)
        msk = np.asarray(Image.open(row["mask_filepath"]).convert("L").resize((256, 256), Image.BILINEAR),
                         np.float32) / 255.0
        bg = Image.open(bg_fps[i % len(bg_fps)]).convert("RGB")
        s = min(bg.size)
        bg = bg.crop(((bg.width - s) // 2, (bg.height - s) // 2, (bg.width + s) // 2, (bg.height + s) // 2)).resize((256, 256), Image.BILINEAR)
        recs.append((img, bg, msk))

    x_true = torch.stack([torch.from_numpy(np.asarray(r[0], np.float32)) for r in recs]).permute(0, 3, 1, 2).to(dev) / 127.5 - 1.0
    x_inp = torch.stack([torch.from_numpy(np.asarray(r[1], np.float32)) for r in recs]).permute(0, 3, 1, 2).to(dev) / 127.5 - 1.0
    z_true = torch.cat([vae.encode(x_true[i:i + 8], return_dict=False)[0] for i in range(0, x_true.shape[0], 8)]).float() * scaling
    z_inp = torch.cat([vae.encode(x_inp[i:i + 8], return_dict=False)[0] for i in range(0, x_inp.shape[0], 8)]).float() * scaling

    holes = np.stack([s11.make_hole(r[2], dilate_px=6, feather=4.0) for r in recs])
    m32_soft = torch.nn.functional.interpolate(torch.from_numpy(holes)[:, None], size=(32, 32), mode="area")
    ml32 = (m32_soft > 0.5).float().to(dev)
    if int((ml32 > 0).float().sum()) == 0:
        raise RuntimeError("all latent masks collapsed to empty")

    def decode(im):
        return s11.decode_basis(vae, im, scaling)

    lv_codec = []
    dec_true = decode(z_true)
    for i in range(args.n):
        t = holes[i]
        lv_codec.append(s12.lapvar_128(s12.crop_square(dec_true[i].permute(1, 2, 0).contiguous().numpy(), t)))
    lv_codec = np.array(lv_codec)
    ref = json.load(open("records/diag_vae_ceiling.json"))
    print(f"[18] codec ref: same-domain RT median lapvar {ref['roundtrip_real']['median']:.3f} "
          f"| this diag decoded z_true median {np.median(lv_codec):.3f}", flush=True)

    results = dict(codec_reference=dict(roundtrip_median=ref["roundtrip_real"]["median"],
                                        decoded_z_true_median=float(np.median(lv_codec))))
    g = torch.Generator(device=dev).manual_seed(s11.SEED)
    for start_t in [int(v) for v in args.start_ts.split(",")]:
        ab = abar[start_t].view(1, 1, 1, 1)
        eps0 = torch.randn(z_true.shape, generator=g, device=dev)
        z_init = (ab.sqrt() * z_true + (1 - ab).sqrt() * eps0)
        ts_sub = [t for t in ts_full if t <= start_t] or ts_full[:1]
        z0 = partial_inpaint(model, z_init, ml32, z_inp, abar, ts_sub)
        dec = decode(z0)
        lv, cs, io = [], [], []
        for i in range(args.n):
            im = dec[i].permute(1, 2, 0).contiguous().numpy()
            lv.append(s12.lapvar_128(s12.crop_square(im, holes[i])))
        lv = np.array(lv)
        results[f"recon_t{start_t}"] = dict(
            n_steps=len(ts_sub), eva_list=[int(t) for t in ts_sub],
            lapvar_median=float(np.median(lv)), lapvar_mean=float(lv.mean()),
            lapvar_p90=float(np.percentile(lv, 90)),
        )
        print(f"[18] recon from t={start_t:4d} ({len(ts_sub):2d} steps): "
              f"lapvar med {np.median(lv):.3f} mean {lv.mean():.3f} p90 {np.percentile(lv, 90):.3f}", flush=True)
        del eps0, z_init, z0, dec
        s11.gc_cuda()

    model.cpu()
    vae.cpu()
    s11.gc_cuda()
    json.dump(results, open(args.out_json, "w"), indent=2)
    print("[18] done ->", args.out_json)


@torch.no_grad()
def partial_inpaint(model, z_init, m_lat, z_inp, abar, ts):
    """Projection DDIM starting from z_init with bg replacement each step."""
    z = z_init.clone()
    lim = getattr(model, "x0_clip", None)
    for i, t in enumerate(ts):
        ab = abar[int(t)].view(1, 1, 1, 1)
        tb = torch.full((z.shape[0],), int(t), device=z.device, dtype=torch.long)
        with torch.autocast("cuda", torch.bfloat16):
            eps = model(torch.cat([z, m_lat, z_inp], dim=1), tb)
        z0 = (z - (1 - ab).sqrt() * eps.float()) / ab.sqrt()
        if lim is not None:
            z0 = z0.clamp(-float(lim), float(lim))
        z0 = m_lat * z0 + (1 - m_lat) * z_inp
        abp = (abar[int(ts[i + 1])].view(1, 1, 1, 1)
               if i + 1 < len(ts) else torch.ones_like(ab))
        eps_projected = (z - ab.sqrt() * z0) / (1 - ab).sqrt()
        z = abp.sqrt() * z0 + (1 - abp).sqrt() * eps_projected
    return z0


if __name__ == "__main__":
    main()

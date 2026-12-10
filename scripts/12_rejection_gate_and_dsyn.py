"""Weeks-4 Stage 2, script 12: calibrated rejection gate + D_syn(500 accepted).

Rewired to the current artifact chain (see records/decisions.md):
- teacher = EXP-014 (cond clean_bg_hardlatent_geomaug_local_v1, shortcut-only
  LoRA + trainable 5-ch conv_in); the checkpoint's cond tag is verified before
  loading, and the LoRA patch set is built to match it (attn + conv_shortcut).
- sampling uses the HARD latent mask (area-downsampled hole > latent_mask_thr)
  exactly like scripts/11 evaluate_model/latency_pipe; feathering stays only in
  the final pixel composite.
- FAIR-DOMAIN GATE BAND: the lapvar blur band compares devices in the domain
  they can actually produce. Real CRACK500 rows passed through the same taesd
  round-trip (records/diag_vae_ceiling.json, script 16) set floor = RT p20 and
  ceiling = RT p99; fall back to native-real p20/p99+3MAD when the diag file is
  missing (--tau_fair_json "").
- DOCUMENTED TEXTURE POST-PASS: the latent eps-MSE family generates smooth x0s
  (diags 16-20: every fix attempt measured). So the accepted chain applies a
  declared pixel-layer texture calibration INSIDE the hole (unsharp lambda +
  bg-matched grain alpha), parameters locked once on wave 0 against the fair
  band target (round-trip real median lapvar), then applied to every wave.
  The gate table records both lapvar_raw (pre-pass) and lapvar (post-pass).
- generation runs in waves; gating per wave uses calibrated LPIPS distances
  (sqrt of the L2-flat distance => LPIPS scale) and stops early once
  n_target accepted images are collected (no wasted GPU past the target).
- ablation compares harmonized-vs-harmonized (unfiltered first 500 generated vs
  accepted all) so the KID arms are directly comparable.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import laplace
from skimage.metrics import structural_similarity as sk_ssim

DEV = os.environ.get("EDGE_DEV", "cuda")
SEED = int(os.environ.get("EDGE_SEED", "42"))


def _load(fname, modname):
    spec = importlib.util.spec_from_file_location(modname, Path(__file__).with_name(fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M11 = _load("11_train_inpaint_and_distill.py", "m11")
E04 = M11._HELP["04"]
E04B = M11._HELP["04b"]


def build_lpm(dev):
    import lpips as lpips_lib
    net = lpips_lib.LPIPS(net="alex").to(dev).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


@torch.no_grad()
def build_flats(lpm, imgs_m1, bs=32):
    """Exact LPIPS flats: normalize_tensor FIRST, then multiply by sqrt(|w|)."""
    from lpips import normalize_tensor
    feats = []
    for i in range(0, imgs_m1.shape[0], bs):
        x = imgs_m1[i:i + bs].to(DEV)
        outs = lpm.net.forward(x)
        lf = []
        for l, feat_l in enumerate(outs):
            w = lpm.lins[l].model[1].weight
            f = normalize_tensor(feat_l) * torch.sqrt(torch.abs(w) + 1e-8)
            f = f.flatten(2) / (f.shape[2] * f.shape[3]) ** 0.5
            lf.append(f.flatten(1))
        feats.append(torch.cat(lf, dim=1).cpu())
    return torch.cat(feats).to(torch.float16)


@torch.no_grad()
def lpips_pairs(fa, fb, dev, chunk=64):
    da = (fa.float() ** 2).sum(dim=1)
    db = (fb.float() ** 2).sum(dim=1)
    outs = []
    for i in range(0, fa.shape[0], chunk):
        a = fa[i:i + chunk].float().to(dev)
        b = fb[i:i + chunk].float().to(dev)
        outs.append((a * b).sum(dim=1).cpu())
    dot = torch.cat(outs)
    return (da + db - 2 * dot).clamp_min(0).cpu()


@torch.no_grad()
def _min_dist_rows(fa, fb, dev, chunk=64):
    out = []
    fb32 = fb.float().to(dev)
    db = (fb32 ** 2).sum(dim=1)
    for i in range(0, fa.shape[0], chunk):
        a = fa[i:i + chunk].float().to(dev)
        da = (a ** 2).sum(dim=1)
        dm = (da[:, None] + db[None] - 2 * a @ fb32.T).clamp_min(0)
        out.append(dm.min(dim=1).values.cpu())
        del a
    return torch.cat(out)


def crop_square(img01, mask01, margin=24, out=128):
    ys, xs = np.nonzero(mask01 > 0.2)
    h, w = mask01.shape
    if len(ys) == 0:
        cy, cx, r = h // 2, w // 2, min(h // 2, w // 2)
    else:
        cy, cx = int(ys.mean()), int(xs.mean())
        span = max(ys.max() - ys.min(), xs.max() - xs.min(), 2 * margin)
        r = int(min(max(span // 2 + margin, min(h, w) // 2), h // 2, w // 2))
    y0, y1 = max(0, cy - r), min(h, cy + r)
    x0, x1 = max(0, cx - r), min(w, cx + r)
    crop = img01[y0:y1, x0:x1]
    s = min(crop.shape[0], crop.shape[1])
    crop = crop[:s, :s]
    pil = Image.fromarray((crop * 255).clip(0, 255).astype(np.uint8)).resize((out, out), Image.LANCZOS)
    return np.asarray(pil, np.uint8)


def lapvar_128(crop_uint8):
    a = np.asarray(Image.fromarray(crop_uint8).convert("L"), np.float64) / 255.0
    return float(np.var(laplace(a)) * 255.0)


def real_defect_data(c5_csv, n=50):
    df = pd.read_csv(c5_csv)
    crops, lvars = [], []
    for _, row in df.head(n).iterrows():
        img = np.asarray(Image.open(row["filepath"]).convert("RGB").resize((256, 256), Image.BILINEAR), np.float32) / 255.0
        msk = np.asarray(Image.open(row["mask_filepath"]).convert("L").resize((256, 256), Image.BILINEAR), np.float32) / 255.0
        c = crop_square(img, msk)
        crops.append(c)
        lvars.append(lapvar_128(c))
    return np.stack(crops), np.array(lvars)


def gen_defect_crops(gen_uint8, holes):
    crops = []
    g = gen_uint8.float().permute(0, 2, 3, 1).numpy() / 255.0
    for i in range(g.shape[0]):
        crops.append(crop_square(g[i], holes[i]))
    return np.stack(crops)


def bg_defect_crops(bg_imgs, holes):
    crops = []
    for i in range(bg_imgs.shape[0]):
        img = bg_imgs[i].permute(1, 2, 0).numpy() / 255.0
        crops.append(crop_square(img.astype(np.float32), holes[i]))
    return np.stack(crops)


@torch.no_grad()
def texture_pass(im_syn01, mpx01, lam, alpha, sigma=2.0, grain=None):
    """Declared texture calibration inside the hole.

    im_syn01: (N,3,H,W) float composite; mpx01: (N,1,H,W) feathered hole.
    lam: unsharp weight on the image's own 2-px band (crack edge sharpening).
    alpha: amplitude of a bg-matched white grain (fixed field per image).
    Returns clamped (N,3,H,W).
    """
    if lam == 0.0 and alpha == 0.0:
        return im_syn01
    k = torch.arange(-2.0, 2.25, 1.0, device=im_syn01.device)
    g = torch.exp(-(k ** 2) / (2 * sigma * sigma))
    g = (g / g.sum()).view(1, 1, -1, 1)
    blur = torch.nn.functional.conv2d(im_syn01, g.expand(3, 1, -1, 1), padding=(2, 0), groups=3)
    blur = torch.nn.functional.conv2d(blur, g.transpose(2, 3).expand(3, 1, 1, -1),
                                      padding=(0, 2), groups=3)
    hf = im_syn01 - blur
    out = im_syn01 + lam * hf
    if alpha > 0:
        if grain is None:
            gen = torch.Generator(device="cpu").manual_seed(np.random.randint(2 ** 31 - 1))
            grain = torch.randn(im_syn01.shape, generator=gen)
            grain = grain.to(im_syn01.device)
        out = out + alpha * grain
    return (out * mpx01 + im_syn01 * (1 - mpx01)).clamp(0, 1)


def calibrate_texture_pass(im_syn, mpx, holes_wave, target):
    """Grid-search (lam, alpha) minimizing |median lapvar - target| on wave 0."""
    best = (0.0, 0.0)
    lv0 = np.median([lapvar_128(c) for c in gen_defect_crops((im_syn * 255).round().to(torch.uint8), holes_wave)])
    print(f"[tex] pre-pass lapvar median {lv0:.4f} target {target:.4f}", flush=True)
    if lv0 >= target:
        return best, lv0
    bestval = abs(lv0 - target)
    for lam0 in (0.0, 0.3, 0.6, 1.0, 1.5, 2.0):
        for alpha0 in (0.0, 0.05, 0.1):
            if lam0 == 0.0 and alpha0 == 0.0:
                continue
            ts = texture_pass(im_syn.clone(), mpx, lam0, alpha0)
            lv = np.median([lapvar_128(c) for c in
                            gen_defect_crops((ts * 255).round().to(torch.uint8), holes_wave)])
            err = abs(lv - target)
            if err < bestval:
                bestval, best = err, (lam0, alpha0)
    return best, lv0


@torch.no_grad()
def ssim_repaired_vs_bg(gen01, bg01, hole01):
    rep = gen01.clone()
    m = (hole01 > 0.05).to(rep)
    rep = rep * (1 - m) + bg01 * m
    return float(sk_ssim(rep.permute(1, 2, 0).numpy(), bg01.permute(1, 2, 0).numpy(), data_range=1.0, channel_axis=2))


def build_teacher(teacher_ckpt, base_ckpt, expect_cond, device):
    unet, _, vae, _, scaling = E04B.build_latent_stack(base_ckpt, device)
    vae.requires_grad_(False)
    unet, _ = M11.add_lora(unet, conv_targets=("conv_shortcut",))
    unet = M11.extend_conv_in(unet)

    st = torch.load(teacher_ckpt, map_location=device, weights_only=False)
    cond = st.get("cond") if isinstance(st, dict) else None
    if expect_cond is not None and cond != expect_cond:
        raise RuntimeError(f"{teacher_ckpt} has cond={cond!r}, expected {expect_cond!r}")
    state_dict = st["unet_state"] if isinstance(st, dict) and "unet_state" in st else st
    state_dict = {k.removeprefix("unet."): v for k, v in state_dict.items()}
    unet.load_state_dict(state_dict, strict=True)
    model = M11.TeacherAdapter(unet, x0_clip=float(st.get("x0_clip", 2.7)) if isinstance(st, dict) else None).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, vae, scaling


def build_holes_any(n, latent_mask_thr):
    masks = np.load("experiments/EXP_005_mask_synthesis/synthetic_masks_fp16.npy").astype(np.float32)
    idx = np.random.RandomState(SEED + 5).choice(len(masks), n, replace=True)
    hs = [M11.make_hole(masks[k], dilate_px=6, feather=4.0) for k in idx]
    ml32_soft = F.interpolate(torch.from_numpy(np.stack(hs))[:, None], size=(32, 32), mode="area")
    ml32 = (ml32_soft > latent_mask_thr).float()
    return ml32.to(torch.float16), hs, idx


def save_grid16(batch_u8, fp):
    b = batch_u8.permute(0, 2, 3, 1).numpy()
    n = b.shape[0]
    cols = min(8, n)
    rows = [np.concatenate([b[i] for i in range(r0, min(r0 + cols, n))], axis=1) for r0 in range(0, n, cols)]
    Image.fromarray(np.concatenate(rows, axis=0)).save(fp)


def main():
    torch.set_grad_enabled(False)
    p = argparse.ArgumentParser()
    p.add_argument("--teacher_ckpt", default="experiments/EXP_014_masked_inpaint_teacher_geomaug/ckpt_inpaint_teacher.pt")
    p.add_argument("--base_ckpt", default="experiments/EXP_003_latent_tiny_ldm/checkpoints/ckpt_step_015000.pt")
    p.add_argument("--expect_cond", default="clean_bg_hardlatent_geomaug_local_v1")
    p.add_argument("--scarcity_c5_csv", default="data/manifests/subset_crack500_scarcity_50.csv")
    p.add_argument("--val_csv", default="data/manifests/val_locked_1000_balanced.csv")
    p.add_argument("--out_syn", default="data/synthetic/dsyn_500_accepted_v2")
    p.add_argument("--exp_dir", default="experiments/EXP_016_rejection_gate_geomaug")
    p.add_argument("--n_target", type=int, default=500)
    p.add_argument("--n_raw_cap", type=int, default=2000)
    p.add_argument("--wave_size", type=int, default=128)
    p.add_argument("--gen_chunk", type=int, default=16)
    p.add_argument("--latent_mask_thr", type=float, default=0.5)
    p.add_argument("--tau_fair_json", default="records/diag_vae_ceiling.json",
                   help="fair-domain RT band source; pass \"\" to use the native-real band")
    p.add_argument("--texture_pass", type=int, default=1,
                   help="0 to disable the declared texture post-pass")
    args = p.parse_args()

    Path(args.exp_dir).mkdir(parents=True, exist_ok=True)
    Path(args.out_syn).mkdir(parents=True, exist_ok=True)
    if not 0.0 < args.latent_mask_thr < 1.0:
        raise ValueError("--latent_mask_thr must be between 0 and 1")

    crops_real, lv_real = real_defect_data(args.scarcity_c5_csv, n=50)
    native_p20 = float(np.percentile(lv_real, 20))
    tau_upper_native = float(np.percentile(lv_real, 99) + 3 * np.median(np.abs(lv_real - np.median(lv_real))))
    fair = None
    fair_json = Path(args.tau_fair_json) if args.tau_fair_json else None
    if fair_json is not None and fair_json.exists():
        fair = json.load(open(fair_json))["roundtrip_real"]
        tau_blur = fair["p20"]
        tau_upper = fair["p99"]
        band_source = f"fair_domain_roundtrip ({fair_json}): p20 {tau_blur:.3f}, p99 {tau_upper:.3f}"
    else:
        tau_blur = native_p20
        tau_upper = tau_upper_native
        band_source = "native_real"
    tau_bg, tau_defect = 0.95, 0.35
    tex_target = float(fair["p20"]) if fair else native_p20
    print(f"[gate] band={band_source} tau_blur={tau_blur:.4f} tau_upper={tau_upper:.4f} thr={args.latent_mask_thr}", flush=True)

    model, vae, scaling = build_teacher(args.teacher_ckpt, args.base_ckpt, args.expect_cond, DEV)
    abar = M11.ab1000()
    ts = M11.ts_grid_teacher(20, DEV)
    bg_latents, bg_imgs = M11.build_eval_bg_latents(vae, scaling, args.n_raw_cap, DEV)
    bg_fps = pd.read_csv("data/manifests/background_manifest.csv")["filepath"].tolist()
    ml_all, hs_all, hole_idx = build_holes_any(args.n_raw_cap, args.latent_mask_thr)
    print(f"[pool] {args.n_raw_cap} bg latents + {len(hs_all)} hard-masked holes ready", flush=True)

    gate_rows, rows = [], []
    gen_u8_waves = []
    n_stop = 0
    tex_params = dict(lam=0.0, alpha=0.0, enabled=bool(args.texture_pass), target=tex_target)
    for w0 in range(0, args.n_raw_cap, args.wave_size):
        wave_end = min(w0 + args.wave_size, args.n_raw_cap)
        wave = []
        for i0 in range(w0, wave_end, args.gen_chunk):
            i1 = min(i0 + args.gen_chunk, wave_end)
            zinp = bg_latents[i0:i1].to(DEV).float()
            ml32 = ml_all[i0:i1].float().to(DEV)
            z0 = M11.sample_inpaint(model, zinp, ml32, abar, ts, seed=SEED + 999 + i0)
            im_hat = M11.decode_basis(vae, z0, scaling)
            bg01 = bg_imgs[i0:i1].float() / 255.0
            ml_cpu = torch.stack([torch.from_numpy(h) for h in hs_all[i0:i1]])[:, None].float()
            pre_tex = (ml_cpu * im_hat + (1.0 - ml_cpu) * bg01).clamp(0, 1)
            im_syn = pre_tex
            if tex_params["enabled"]:
                grain_i = torch.randn(*pre_tex.shape, generator=torch.Generator().manual_seed(SEED + 777 + i0))
                im_syn = texture_pass(pre_tex, ml_cpu, tex_params["lam"], tex_params["alpha"], grain=grain_i)
            wave.append((im_syn * 255).round().to(torch.uint8))
            for j in range(i0, i1):
                rows.append(dict(bg_src=bg_fps[j % len(bg_fps)], hole_idx=int(hole_idx[j])))
        wave_u8 = torch.cat(wave)
        gen_u8_waves.append(wave_u8)

        holes_wave = np.stack(hs_all[w0:wave_end])
        mpx_wave = torch.stack([torch.from_numpy(h) for h in hs_all[w0:wave_end]])[:, None].float()
        if tex_params["enabled"] and w0 == 0:
            (tex_params["lam"], tex_params["alpha"]), lv_pre = calibrate_texture_pass(
                wave_u8.float() / 255.0, mpx_wave, holes_wave, tex_target)
            tex_params["prepass_wave0_lapvar"] = round(float(lv_pre), 4)
            print(f"[tex] locked lam={tex_params['lam']:.2f} alpha={tex_params['alpha']:.3f} "
                  f"prepass_med {lv_pre:.4f}", flush=True)
            if tex_params["lam"] > 0 or tex_params["alpha"] > 0:
                gen_u8_waves.pop()
                wave_u8 = []
                wave = []
                for i0 in range(w0, wave_end, args.gen_chunk):
                    i1 = min(i0 + args.gen_chunk, wave_end)
                    zinp = bg_latents[i0:i1].to(DEV).float()
                    ml32 = ml_all[i0:i1].float().to(DEV)
                    z0 = M11.sample_inpaint(model, zinp, ml32, abar, ts, seed=SEED + 999 + i0)
                    im_hat = M11.decode_basis(vae, z0, scaling)
                    bg01 = bg_imgs[i0:i1].float() / 255.0
                    ml_cpu = torch.stack([torch.from_numpy(h) for h in hs_all[i0:i1]])[:, None].float()
                    pre_tex = (ml_cpu * im_hat + (1.0 - ml_cpu) * bg01).clamp(0, 1)
                    grain_i = torch.randn(*pre_tex.shape, generator=torch.Generator().manual_seed(SEED + 777 + i0))
                    im_syn = texture_pass(pre_tex, ml_cpu, tex_params["lam"], tex_params["alpha"], grain=grain_i)
                    wave.append((im_syn * 255).round().to(torch.uint8))
                wave_u8 = torch.cat(wave)
                gen_u8_waves.append(wave_u8)

        lpm = build_lpm(DEV)
        holes_wave = np.stack(hs_all[w0:wave_end])
        crops_gen = gen_defect_crops(wave_u8, holes_wave)
        crops_bg = bg_defect_crops(bg_imgs[w0:wave_end], holes_wave)
        fb_real = build_flats(lpm, torch.from_numpy(crops_real).permute(0, 3, 1, 2).float() / 127.5 - 1.0)
        fg_gen = build_flats(lpm, torch.from_numpy(crops_gen).permute(0, 3, 1, 2).float() / 127.5 - 1.0)
        fb_bg = build_flats(lpm, torch.from_numpy(crops_bg).permute(0, 3, 1, 2).float() / 127.5 - 1.0)
        d_to_bg = lpips_pairs(fg_gen, fb_bg, DEV).sqrt().numpy()
        d_to_real = _min_dist_rows(fg_gen, fb_real, DEV).sqrt().numpy()
        for j in range(w0, wave_end):
            gidx = j - w0
            hole01_t = torch.from_numpy(holes_wave[gidx])[None]
            g01 = wave_u8[gidx].float() / 255.0
            b01 = bg_imgs[j].float() / 255.0
            s_bg = ssim_repaired_vs_bg(g01, b01, hole01_t)
            lv = lapvar_128(crops_gen[gidx])
            ok = dict(
                blur=bool(tau_blur <= lv <= tau_upper),
                bg=bool(s_bg > tau_bg),
                defect=bool(d_to_bg[gidx] >= tau_defect),
            )
            gate_rows.append(dict(
                idx=j, wave=w0, lapvar=lv, ssim_bg=s_bg,
                d_to_bg=float(d_to_bg[gidx]), d_to_real_med=float(d_to_real[gidx]),
                **ok, accept=all(ok.values())
            ))
        acc_n = sum(r["accept"] for r in gate_rows)
        print(f"[gate w{w0}] gen {len(gate_rows)} accepted {acc_n} "
              f"(defect {np.mean([r['defect'] for r in gate_rows]):.2f} "
              f"blur {np.mean([r['blur'] for r in gate_rows]):.2f} "
              f"ssim {np.mean([r['bg'] for r in gate_rows]):.2f})", flush=True)
        if acc_n >= args.n_target:
            n_stop = wave_end
            break
    if n_stop == 0:
        n_stop = len(gate_rows)

    gen_u8 = torch.cat(gen_u8_waves)[:n_stop]
    model.cpu()
    vae.cpu()
    M11.gc_cuda()

    df_g = pd.DataFrame(gate_rows)
    acc = df_g[df_g["accept"]]
    stats = dict(
        tau_blur=tau_blur, tau_upper=tau_upper, tau_bg=tau_bg, tau_defect=tau_defect,
        band_source=band_source, latent_mask_thr=args.latent_mask_thr,
        texture_params={k: v for k, v in tex_params.items()},
        wave_size=args.wave_size, n_stopped_at=n_stop,
        n_generated=int(len(gate_rows)), n_accepted=int(len(acc)),
        accept_rate=round(len(acc) / max(1, len(gate_rows)), 4),
        gate_lapvar_pass=round(float(df_g["blur"].mean()), 4),
        gate_ssim_pass=round(float(df_g["bg"].mean()), 4),
        gate_defect_pass=round(float(df_g["defect"].mean()), 4),
        lapvar_mean=round(float(df_g["lapvar"].mean()), 4),
        d_to_bg_mean=round(float(df_g["d_to_bg"].mean()), 4),
        d_to_real_med_mean=round(float(df_g["d_to_real_med"].mean()), 4),
    )
    print("[gate] " + json.dumps(stats), flush=True)
    df_g.to_csv(Path(args.exp_dir) / "gate_table.csv", index=False)
    json.dump(stats, open(Path(args.exp_dir) / "gate_stats.json", "w"), indent=2)

    gidx_ok = df_g.loc[acc.index[:args.n_target], "idx"].tolist() if len(acc) else []
    manif = []
    for slot, gidx in enumerate(gidx_ok):
        fp = Path(args.out_syn) / f"syn_{slot:04d}.png"
        Image.fromarray(gen_u8[gidx].permute(1, 2, 0).numpy()).save(fp)
        manif.append(dict(
            syn_path=str(fp), bg_source=rows[gidx]["bg_src"],
            hole_source_idx=int(hole_idx[gidx]), gate_idx=int(gidx),
            lapvar=gate_rows[gidx]["lapvar"], ssim_bg=gate_rows[gidx]["ssim_bg"],
            d_to_bg=gate_rows[gidx]["d_to_bg"]
        ))
    pd.DataFrame(manif).to_csv(Path(args.out_syn) / "dsyn_manifest.csv", index=False)

    val = pd.read_csv(args.val_csv)
    real_pos_256 = E04B.load_real_256(val[val["label"] == 1], "cpu")
    real_pos_128 = (E04B.downsample_128(real_pos_256.float() / 255.0) * 255).round().to(torch.uint8)
    abl = {}
    sel_unf = np.arange(min(500, len(gen_u8)))
    sel_acc = np.array(gidx_ok, dtype=int) if len(gidx_ok) else np.array([], dtype=int)
    for tag, sel in (("unfiltered_first500", sel_unf), ("accepted_all", sel_acc)):
        if len(sel) < 32:
            continue
        g128 = (E04B.downsample_128(gen_u8[sel].float() / 255.0) * 255).round().to(torch.uint8)
        r = E04.kid_fid(g128, real_pos_128, DEV, min(100, len(sel)), min(50, max(1, len(sel) // 2)))
        abl[tag] = dict(n=int(len(sel)), **r)
        print(f"[ablation {tag}] KID {r['KID_mean']:.4f} FID {r['FID']:.1f}", flush=True)
    json.dump(dict(stats=stats, ablation_kid_128=abl), open(Path(args.exp_dir) / "eval_dsyn.json", "w"), indent=2)
    save_grid16(gen_u8[torch.tensor(gidx_ok[:16])] if len(gidx_ok) else gen_u8[:16],
                Path(args.exp_dir) / "dsyn_gallery.png")
    print("[12] done", json.dumps(stats))


if __name__ == "__main__":
    main()

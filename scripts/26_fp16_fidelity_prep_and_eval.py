#!/usr/bin/env python3
"""Prep and evaluate the Jetson Nano FP16 student+TAESD fidelity check.

The prep path recreates the exact EXP-015 evaluation conditioning: 20 masks from
the fixed 256-mask eval split, the standard background pool order, and the
EXP-016 post-processing (TAESD decode, (x+1)/2, feathered composite, locked
unsharp+grain texture pass).  It saves raw FP32 ONNX inputs/outputs plus the
reference decoded images and blur-gate labels for the Nano round trip.

The eval path reads a jetson_fp16_outputs.npz produced on the Nano, applies the
same post-processing, and reports latent L1, decoded PSNR/L1, and gate
agreement.  The expected NPZ keys are printed by --prep and are also accepted
under a few aliases; both raw TAESD output and already-normalised [0,1] output
are supported via keys decoded_raw / decoded_01.
"""
import argparse
import gc
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

DEV = os.environ.get("EDGE_DEV", "cuda")
SEED = int(os.environ.get("EDGE_SEED", "42"))
STUDENT_T = 999
FALLBACK_TAU_BLUR = 2.5468677236519603
FALLBACK_TAU_UPPER = 25.491836401845898
TEX_LAM = 1.0
TEX_ALPHA = 0.1
DEFAULT_CKPT = "experiments/EXP_015_student_direct_x0/ckpt_student_direct_x0.pt"
DEFAULT_BASE_CKPT = "experiments/EXP_003_latent_tiny_ldm/checkpoints/ckpt_step_015000.pt"
DEFAULT_OUT = "experiments/fp16_fidelity"
DEFAULT_NPZ = "experiments/fp16_fidelity/jetson_fp16_outputs.npz"


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


M11 = load_module("scripts/11_train_inpaint_and_distill.py", "m11_fp16_fidelity")
E04B = M11._HELP["04b"]


def gate_band():
    fp = Path("records/diag_vae_ceiling.json")
    if fp.exists():
        fair = json.load(open(fp))["roundtrip_real"]
        return float(fair["p20"]), float(fair["p99"]), str(fp)
    return FALLBACK_TAU_BLUR, FALLBACK_TAU_UPPER, "fallback_constants"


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
    from scipy.ndimage import laplace
    a = np.asarray(Image.fromarray(crop_uint8).convert("L"), np.float64) / 255.0
    return float(np.var(laplace(a)) * 255.0)


@torch.no_grad()
def texture_pass(im_syn01, mpx01, lam, alpha, sigma=2.0, grain=None):
    if lam == 0.0 and alpha == 0.0:
        return im_syn01
    k = torch.arange(-2.0, 2.25, 1.0, device=im_syn01.device)
    g = torch.exp(-(k ** 2) / (2 * sigma * sigma))
    g = (g / g.sum()).view(1, 1, -1, 1)
    blur = F.conv2d(im_syn01, g.expand(3, 1, -1, 1), padding=(2, 0), groups=3)
    blur = F.conv2d(blur, g.transpose(2, 3).expand(3, 1, 1, -1),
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


def build_student(ckpt_path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ck.get("kind") != "direct_x0_student":
        raise RuntimeError(f"{ckpt_path}: kind={ck.get('kind')!r}, expected direct_x0_student")
    for key in ("ema_state", "student_state"):
        state = ck.get(key)
        if isinstance(state, dict) and state:
            break
    else:
        raise KeyError(f"{ckpt_path}: no ema_state/student_state")
    student = M11.TinyUNet(w=(32, 64, 96), tem=128)
    student.load_state_dict(state, strict=True)
    student.eval()
    base_ckpt = ck.get("args", {}).get("base_ckpt", DEFAULT_BASE_CKPT)
    return student, key, base_ckpt


def build_taesd(base_ckpt):
    unet, ckpt, vae, latent_size, scaling = E04B.build_latent_stack(str(base_ckpt), DEV)
    del unet
    gc.collect()
    torch.cuda.empty_cache()
    vae.eval()
    return vae, float(scaling), int(latent_size), ckpt


def load_bg_images(n):
    import pandas as pd
    df = pd.read_csv("data/manifests/background_manifest.csv")
    fps = df["filepath"].tolist()
    out, paths = [], []
    for i in range(n):
        fp = fps[i % len(fps)]
        img = Image.open(fp).convert("RGB")
        s = min(img.size)
        img = img.crop(((img.width - s) // 2, (img.height - s) // 2,
                        (img.width + s) // 2, (img.height + s) // 2)).resize(
            (256, 256), Image.BILINEAR)
        out.append(np.asarray(img, np.uint8))
        paths.append(fp)
    return np.stack(out), paths


def load_eval_masks(n):
    raw = np.load("experiments/EXP_005_mask_synthesis/synthetic_masks_fp16.npy").astype(np.float32)
    eval_ids = np.random.RandomState(SEED + 5).choice(len(raw), min(256, len(raw)), replace=False)
    ids = eval_ids[:n]
    holes = [M11.make_hole(raw[k], dilate_px=6, feather=4.0) for k in ids]
    m_soft = F.interpolate(torch.from_numpy(np.stack(holes))[:, None], size=(32, 32), mode="area")
    m_lat = (m_soft > 0.5).float()
    return m_lat, holes, ids, eval_ids


@torch.no_grad()
def encode_bg(vae, scaling, bg_u8):
    x = torch.from_numpy(bg_u8).permute(0, 3, 1, 2).float() / 127.5 - 1.0
    out = []
    for i in range(0, x.shape[0], 8):
        z = vae.encode(x[i:i + 8].to(DEV)).latents
        out.append((z.float() * scaling).cpu())
    return torch.cat(out)


@torch.no_grad()
def decode_fp32(vae, scaling, z):
    return vae.decode(z.to(DEV) / scaling).sample.float().cpu()


def final_image(decoded01, hole, bg01, grain_seed):
    mpx = torch.from_numpy(hole)[None, None].float()
    pre = (mpx * decoded01 + (1 - mpx) * bg01).clamp(0, 1)
    grain = torch.randn(*pre.shape, generator=torch.Generator().manual_seed(int(grain_seed)))
    return texture_pass(pre, mpx, TEX_LAM, TEX_ALPHA, grain=grain)


@torch.no_grad()
def prep(args):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    out = Path(args.out_dir)
    (out / "cases").mkdir(parents=True, exist_ok=True)
    student, state_key, base_ckpt = build_student(args.student_ckpt)
    if args.base_ckpt:
        base_ckpt = args.base_ckpt
    vae, scaling, latent_size, base_ck = build_taesd(base_ckpt)
    student = student.to(DEV)
    tau_blur, tau_upper, band_src = gate_band()

    bg_imgs, bg_paths = load_bg_images(args.n)
    m_lat, holes, mask_ids, eval_ids = load_eval_masks(args.n)
    z_bg = encode_bg(vae, scaling, bg_imgs)
    bg01 = torch.from_numpy(bg_imgs).permute(0, 3, 1, 2).float() / 255.0

    conds, z0_raws, z0_blends, decoded_refs, final_refs = [], [], [], [], []
    ref_lv, ref_blur, ref_lv_raw, ref_blur_raw = [], [], [], []
    grain_seeds, noise_seeds = [], []
    cases = []
    print(f"[prep] n={args.n} student={args.student_ckpt} base={base_ckpt} "
          f"state={state_key} scaling={scaling} band={tau_blur:.4f}..{tau_upper:.4f}", flush=True)

    for i in range(args.n):
        seed = SEED + 999 + i
        g = torch.Generator(device=DEV).manual_seed(seed)
        noise = torch.randn((1, 4, latent_size, latent_size), generator=g, device=DEV)
        m = m_lat[i:i + 1].float().to(DEV)
        z_inp = z_bg[i:i + 1].float().to(DEV)
        cond = torch.cat([noise, m, z_inp], dim=1)
        t = torch.full((1,), STUDENT_T, device=DEV, dtype=torch.long)
        z0_raw = student(cond, t).float()
        z0_blend = m * z0_raw + (1 - m) * z_inp
        dec = decode_fp32(vae, scaling, z0_blend)
        decoded01 = ((dec + 1) / 2).clamp(0, 1)
        gseed = SEED + 777 + i

        fin = final_image(decoded01, holes[i], bg01[i:i + 1], gseed)
        fin_np = fin[0].permute(1, 2, 0).numpy()
        dec_np = decoded01[0].permute(1, 2, 0).numpy()
        lv = lapvar_128(crop_square(fin_np, holes[i]))
        raw_lv = lapvar_128(crop_square(dec_np, holes[i]))

        conds.append(cond.cpu().numpy()[0])
        z0_raws.append(z0_raw.cpu().numpy()[0])
        z0_blends.append(z0_blend.cpu().numpy()[0])
        decoded_refs.append(dec_np)
        final_refs.append(fin_np)
        ref_lv.append(lv)
        ref_blur.append(bool(tau_blur <= lv <= tau_upper))
        ref_lv_raw.append(raw_lv)
        ref_blur_raw.append(bool(tau_blur <= raw_lv <= tau_upper))
        grain_seeds.append(gseed)
        noise_seeds.append(seed)

        stem = f"case_{i:03d}"
        np.ascontiguousarray(cond.cpu().numpy(), dtype="<f4").tofile(out / "cases" / f"cond_{i:03d}.bin")
        np.ascontiguousarray(z0_raw.cpu().numpy(), dtype="<f4").tofile(out / "cases" / f"z0_hat_raw_{i:03d}.bin")
        np.ascontiguousarray(decoded01.cpu().numpy(), dtype="<f4").tofile(out / "cases" / f"decoded_01_{i:03d}.bin")
        np.ascontiguousarray(fin.cpu().numpy(), dtype="<f4").tofile(out / "cases" / f"final_01_{i:03d}.bin")
        Image.fromarray((dec_np * 255).round().clip(0, 255).astype(np.uint8)).save(out / "cases" / f"decoded_{i:03d}.png")
        Image.fromarray((fin_np * 255).round().clip(0, 255).astype(np.uint8)).save(out / "cases" / f"final_{i:03d}.png")

        cases.append(dict(case=i, cond_bin=f"cases/cond_{i:03d}.bin",
                          z0_hat_raw_bin=f"cases/z0_hat_raw_{i:03d}.bin",
                          decoded_01_bin=f"cases/decoded_01_{i:03d}.bin",
                          final_01_bin=f"cases/final_01_{i:03d}.bin",
                          bg_source=bg_paths[i], mask_id=int(mask_ids[i]),
                          noise_seed=int(seed), grain_seed=int(gseed),
                          ref_lapvar=round(lv, 6), ref_blur=bool(ref_blur[-1]),
                          ref_lapvar_raw_decode=round(raw_lv, 6),
                          ref_blur_raw_decode=bool(ref_blur_raw[-1])))

    np.savez_compressed(
        out / "refs.npz",
        conds=np.stack(conds).astype(np.float32),
        z0_hat_raw=np.stack(z0_raws).astype(np.float32),
        z0_blend=np.stack(z0_blends).astype(np.float32),
        decoded_ref=np.stack(decoded_refs).astype(np.float32),
        final_ref=np.stack(final_refs).astype(np.float32),
        holes=np.stack(holes).astype(np.float32),
        bg_imgs=bg_imgs,
        bg_paths=np.asarray(bg_paths),
        mask_ids=np.asarray(mask_ids, np.int64),
        noise_seeds=np.asarray(noise_seeds, np.int64),
        grain_seeds=np.asarray(grain_seeds, np.int64),
        ref_lapvar=np.asarray(ref_lv, np.float64),
        ref_blur=np.asarray(ref_blur, bool),
        ref_lapvar_raw_decode=np.asarray(ref_lv_raw, np.float64),
        ref_blur_raw_decode=np.asarray(ref_blur_raw, bool),
        tau_blur=np.float64(tau_blur),
        tau_upper=np.float64(tau_upper),
        eval_mask_ids=np.asarray(eval_ids, np.int64),
    )
    meta = dict(
        n=args.n, student_ckpt=args.student_ckpt, base_ckpt=base_ckpt,
        state_key=state_key, latent_size=latent_size, scaling_factor=scaling,
        tau_blur=tau_blur, tau_upper=tau_upper, band_source=band_src,
        texture=dict(lam=TEX_LAM, alpha=TEX_ALPHA),
        decode_input="mask*z0_hat+(1-mask)*z_inp",
        expected_npz=dict(
            z0_hat_raw="[N,4,32,32] float32, raw ONNX student output",
            decoded_raw="[N,3,256,256] float32, raw TAESD output in [-1,1] before (x+1)/2",
            optional_keys=["z0_blend", "decoded_01 (already in [0,1])"],
        ),
        cases=cases,
    )
    json.dump(meta, open(out / "prep_meta.json", "w"), indent=2)
    print(f"[prep] wrote {out}/refs.npz and {args.n} cases; "
          f"ref blur pass {sum(ref_blur)}/{args.n} (raw-decode {sum(ref_blur_raw)}/{args.n})", flush=True)
    print("[prep] expected Nano NPZ keys: z0_hat_raw [N,4,32,32] float32 and "
          "decoded_raw [N,3,256,256] float32 (TAESD raw, before (x+1)/2); "
          "decoded_01 and z0_blend are optional aliases.", flush=True)


def _first_present(npz, names):
    for name in names:
        if name in npz.files:
            return name
    return None


def eval_roundtrip(args):
    refs = np.load(Path(args.out_dir) / "refs.npz", allow_pickle=False)
    n = int(refs["z0_hat_raw"].shape[0])
    tau_blur = float(refs["tau_blur"])
    tau_upper = float(refs["tau_upper"])
    npz_path = Path(args.npz)
    if not npz_path.exists():
        raise FileNotFoundError(
            f"{npz_path} not found. Pull the Nano output NPZ there or pass --npz.")
    z = np.load(npz_path, allow_pickle=False)
    print(f"[eval] {npz_path} keys={z.files}", flush=True)

    lat_key = _first_present(z, ["z0_hat_raw", "z0_hat", "z0_blend", "z0", "latent_fp16", "student_out"])
    if lat_key is None:
        raise KeyError(f"no latent key in {npz_path}; expected z0_hat_raw/z0_hat")
    lat_ref_key = "z0_hat_raw" if lat_key == "z0_hat_raw" else (
        "z0_blend" if lat_key == "z0_blend" else "z0_hat_raw")
    lat = np.asarray(z[lat_key], np.float32)
    lat_ref = np.asarray(refs[lat_ref_key], np.float32)
    if lat.shape != lat_ref.shape:
        raise ValueError(f"latent shape {lat.shape} != reference {lat_ref.shape}")
    if not np.isfinite(lat).all():
        raise ValueError("latent output contains non-finite values")

    dec_raw_key = _first_present(z, ["decoded_raw", "taesd_raw", "image_raw"])
    dec_01_key = _first_present(z, ["decoded_01", "decoded", "image", "taesd_out"])
    if dec_raw_key is not None:
        raw = np.asarray(z[dec_raw_key], np.float32)
        if raw.dtype == np.uint8:
            raw = raw.astype(np.float32) / 255.0
            decoded01 = raw
            dec_domain = "uint8/255"
        else:
            if raw.min() < -0.01 or raw.max() > 1.01:
                decoded01 = (raw + 1) / 2
                dec_domain = "raw_(x+1)/2"
            elif dec_raw_key.endswith("_raw"):
                decoded01 = (raw + 1) / 2
                dec_domain = "raw_(x+1)/2"
            else:
                decoded01 = raw
                dec_domain = "already_0_1"
    elif dec_01_key is not None:
        decoded01 = np.asarray(z[dec_01_key], np.float32)
        if decoded01.dtype == np.uint8:
            decoded01 = decoded01.astype(np.float32) / 255.0
        dec_domain = "already_0_1"
    else:
        raise KeyError(f"no decoded key in {npz_path}; expected decoded_raw or decoded_01")
    decoded01 = np.clip(decoded01, 0, 1)
    if decoded01.shape != refs["decoded_ref"].shape:
        raise ValueError(f"decoded shape {decoded01.shape} != reference {refs['decoded_ref'].shape}")

    lat_l1 = np.abs(lat - lat_ref).reshape(n, -1).mean(axis=1)
    lat_max = np.abs(lat - lat_ref).max()
    ref_dec = np.asarray(refs["decoded_ref"], np.float32)
    dec_l1 = np.abs(decoded01 - ref_dec).reshape(n, -1).mean(axis=1)
    mse = ((decoded01 - ref_dec) ** 2).reshape(n, -1).mean(axis=1)
    psnr = 10.0 * np.log10(1.0 / np.maximum(mse, 1e-20))

    from scipy.stats import spearmanr
    deps = np.sqrt(((decoded01 - ref_dec) ** 2).reshape(n, -1).mean(axis=1))
    sp = spearmanr(lat_l1, deps)

    holes = refs["holes"]
    bg = refs["bg_imgs"]
    gseeds = refs["grain_seeds"]
    gate_pred, gate_raw_pred, lapv, lapv_raw = [], [], [], []
    for i in range(n):
        dec_t = torch.from_numpy(decoded01[i:i + 1]).permute(0, 3, 1, 2).float()
        bg_t = torch.from_numpy(bg[i:i + 1]).permute(0, 3, 1, 2).float() / 255.0
        fin = final_image(dec_t, holes[i], bg_t, gseeds[i])
        fin_np = fin[0].permute(1, 2, 0).numpy()
        lv = lapvar_128(crop_square(fin_np, holes[i]))
        rlv = lapvar_128(crop_square(decoded01[i], holes[i]))
        lapv.append(lv)
        lapv_raw.append(rlv)
        gate_pred.append(bool(tau_blur <= lv <= tau_upper))
        gate_raw_pred.append(bool(tau_blur <= rlv <= tau_upper))
    gate_pred = np.asarray(gate_pred, bool)
    gate_raw_pred = np.asarray(gate_raw_pred, bool)
    ref_gate = np.asarray(refs["ref_blur"], bool)
    ref_gate_raw = np.asarray(refs["ref_blur_raw_decode"], bool)
    agree = int((gate_pred == ref_gate).sum())
    agree_raw = int((gate_raw_pred == ref_gate_raw).sum())

    out = dict(
        npz=str(npz_path), n=n, latent_key=lat_key, latent_ref=lat_ref_key,
        decoded_domain=dec_domain,
        tau_blur=tau_blur, tau_upper=tau_upper,
        latent_l1_mean=float(lat_l1.mean()),
        latent_l1_worst=float(lat_l1.max()),
        latent_l1_p50=float(np.median(lat_l1)),
        latent_max_abs=float(lat_max),
        decoded_l1_mean=float(dec_l1.mean()),
        decoded_l1_worst=float(dec_l1.max()),
        decoded_psnr_mean_db=float(psnr.mean()),
        decoded_psnr_worst_db=float(psnr.min()),
        decoded_psnr_p50_db=float(np.median(psnr)),
        latent_l1_vs_decoded_l1_spearman=float(sp.statistic),
        gate_agreement=f"{agree}/{n}",
        gate_agreement_frac=float(agree / n),
        gate_agreement_raw_decode=f"{agree_raw}/{n}",
        gate_agreement_raw_decode_frac=float(agree_raw / n),
        gate_false_pos=int(((gate_pred == True) & (ref_gate == False)).sum()),
        gate_false_neg=int(((gate_pred == False) & (ref_gate == True)).sum()),
        ref_pass=int(ref_gate.sum()), pred_pass=int(gate_pred.sum()),
        jetson_lapvar=[round(float(v), 6) for v in lapv],
        ref_lapvar=[round(float(v), 6) for v in refs["ref_lapvar"]],
        latent_l1_per_case=[round(float(v), 8) for v in lat_l1],
        decoded_psnr_per_case_db=[round(float(v), 5) for v in psnr],
        decoded_l1_per_case=[round(float(v), 8) for v in dec_l1],
    )
    json.dump(out, open(Path(args.out_dir) / "eval_jetson_fp16.json", "w"), indent=2)
    print(json.dumps(out, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prep", action="store_true", help="build FP32 reference cases")
    p.add_argument("--eval", action="store_true", help="evaluate the Nano NPZ")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--student_ckpt", default=DEFAULT_CKPT)
    p.add_argument("--base_ckpt", default="")
    p.add_argument("--out_dir", default=DEFAULT_OUT)
    p.add_argument("--npz", default=DEFAULT_NPZ)
    args = p.parse_args()
    if args.n < 1:
        raise ValueError("--n must be positive")
    if not args.prep and not args.eval:
        args.prep = args.eval = True
    if args.prep:
        prep(args)
    if args.eval:
        eval_roundtrip(args)


if __name__ == "__main__":
    main()

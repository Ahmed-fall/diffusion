#!/usr/bin/env python3
"""EXP-020 (Option B): Distill resolution-tapered TAESD-Lite, verify fidelity/ONNX, and check 10-seed downstream utility."""
import gc
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.stats import ttest_rel, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

DEV = os.environ.get("EDGE_DEV", "cuda")
SEED = int(os.environ.get("EDGE_SEED", "42"))
OUT_DIR = Path("experiments/EXP_020_taesd_lite")
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEG_DIR = Path("experiments/EXP_018_seg_shootout")
ONNX_PATH = Path("exports/onnx_trt82/taesd_lite_decoder.onnx")
TAU_BLUR = 2.5468677236519603
TAU_UPPER = 25.491836401845898
TEX_LAM, TEX_ALPHA = 1.0, 0.1


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class ResBlockLite(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1)
        nn.init.kaiming_normal_(self.c1.weight, nonlinearity="relu")
        nn.init.zeros_(self.c1.bias)
        nn.init.normal_(self.c2.weight, std=0.02)
        nn.init.zeros_(self.c2.bias)

    def forward(self, x):
        return F.relu(x + self.c2(F.relu(self.c1(x))))


class TAESDLiteDecoder(nn.Module):
    """Drop-in TRT 8.2.1 replacement for TAESD decoder: [B,4,32,32] -> [B,3,256,256] in [-1,1]."""
    def __init__(self, chs=(64, 48, 32, 16)):
        super().__init__()
        c0, c1, c2, c3 = chs
        self.in_conv = nn.Conv2d(4, c0, 3, padding=1)
        self.s32 = nn.Sequential(ResBlockLite(c0), ResBlockLite(c0))
        self.up64 = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                                  nn.Conv2d(c0, c1, 3, padding=1), nn.ReLU(),
                                  ResBlockLite(c1), ResBlockLite(c1))
        self.up128 = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                                   nn.Conv2d(c1, c2, 3, padding=1), nn.ReLU(),
                                   ResBlockLite(c2), ResBlockLite(c2))
        self.up256 = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                                   nn.Conv2d(c2, c3, 3, padding=1), nn.ReLU(),
                                   ResBlockLite(c3))
        self.out_conv = nn.Conv2d(c3, 3, 3, padding=1)

    def forward(self, z):
        x = F.relu(self.in_conv(z))
        x = self.s32(x)
        x = self.up64(x)
        x = self.up128(x)
        x = self.up256(x)
        return self.out_conv(x)


@torch.no_grad()
def count_conv_macs(model, inp):
    macs = [0]
    hooks = []
    def hook(m, i, o):
        oh, ow = o.shape[2], o.shape[3]
        kh, kw = m.kernel_size
        macs[0] += (m.in_channels // m.groups) * m.out_channels * kh * kw * oh * ow
    for mod in model.modules():
        if isinstance(mod, nn.Conv2d):
            hooks.append(mod.register_forward_hook(hook))
    model(inp)
    for h in hooks:
        h.remove()
    return int(macs[0])


def edge_losses(pred, target, weight):
    # Sobel + Laplacian high-frequency L1 losses to prevent crack blur
    kx = pred.new_tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3).expand(3, 1, 3, 3) / 4.0
    ky = kx.transpose(2, 3).contiguous()
    kl = pred.new_tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]]).view(1, 1, 3, 3).expand(3, 1, 3, 3)

    l_pix = ((pred - target).abs() * weight).mean()
    gx_p, gx_t = F.conv2d(pred, kx, padding=1, groups=3), F.conv2d(target, kx, padding=1, groups=3)
    gy_p, gy_t = F.conv2d(pred, ky, padding=1, groups=3), F.conv2d(target, ky, padding=1, groups=3)
    l_grad = (((gx_p - gx_t).abs() + (gy_p - gy_t).abs()) * weight).mean()
    lp_p, lp_t = F.conv2d(pred, kl, padding=1, groups=3), F.conv2d(target, kl, padding=1, groups=3)
    l_lap = ((lp_p - lp_t).abs() * weight).mean()
    return l_pix + 0.5 * l_grad + 0.25 * l_lap


def train_taesd_lite(S12, S11G, M11, E04B, steps=3000, batch=32):
    ckpt_fp = OUT_DIR / "taesd_lite_decoder.pt"
    ck = torch.load("experiments/EXP_015_student_direct_x0/ckpt_student_direct_x0.pt",
                    map_location="cpu", weights_only=False)
    student = M11.TinyUNet(w=(32, 64, 96), tem=128)
    student.load_state_dict(ck["ema_state"], strict=True)
    student = student.to(DEV).eval()

    unet, _, vae, _, scaling = E04B.build_latent_stack(str(ck["args"]["base_ckpt"]), DEV)
    del unet
    torch.cuda.empty_cache()
    vae.eval()
    scaling = float(scaling)

    lite = TAESDLiteDecoder(chs=(64, 48, 32, 16)).to(DEV)
    if ckpt_fp.exists():
        lite.load_state_dict(torch.load(ckpt_fp, map_location=DEV, weights_only=False)["state_dict"])
        print(f"[train] Loaded cached {ckpt_fp}", flush=True)
        return lite.eval(), student, vae, scaling

    # Strictly train-only masks (192), train-only backgrounds (66), and train-only real images (100)
    pairs = torch.load("experiments/EXP_015_student_direct_x0/teacher_pairs.pt",
                       map_location="cpu", weights_only=False)
    train_masks = np.asarray(pairs["train_mask_ids"])
    train_bgs = np.asarray(pairs["train_bg_ids"])
    del pairs

    bank_path = "experiments/EXP_005_mask_synthesis/synthetic_masks_fp16.npy"
    hard_bank, holes_all = S11G.build_mask_bank(M11, bank_path)
    holes_t = torch.from_numpy(np.stack(holes_all)).float()  # [512,256,256]

    bg_df = pd.read_csv("data/manifests/background_manifest.csv")
    bg_latents, _ = M11.build_eval_bg_latents(vae, scaling, len(bg_df), DEV)

    # Encode 100 real training images (50 CRACK500 scarcity + 50 CCIC scarcity pos) for texture anchoring
    c50 = pd.read_csv("data/manifests/subset_crack500_scarcity_50.csv")["filepath"].tolist()
    cc50 = pd.read_csv("data/manifests/subset_scarcity_50_pos.csv")
    cc50 = cc50[cc50["label"] == 1]["filepath"].tolist()
    real_latents = []
    with torch.no_grad():
        imgs = [np.asarray(Image.open(p).convert("RGB").resize((256, 256), Image.BILINEAR), np.float32) for p in (c50 + cc50)]
        rx = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2) / 127.5 - 1.0
        for i in range(0, len(rx), 16):
            with torch.autocast("cuda", torch.bfloat16):
                real_latents.append((vae.encode(rx[i:i + 16].to(DEV)).latents.float() * scaling).cpu())
    real_latents = torch.cat(real_latents)  # [100,4,32,32]

    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED + 20)
    opt = torch.optim.AdamW(lite.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-5)

    n_syn_b = batch - 4
    t0 = time.perf_counter()
    lite.train()
    ema_loss = None
    for step in range(1, steps + 1):
        mi = rng.choice(train_masks, size=n_syn_b, replace=True)
        bi = rng.choice(train_bgs, size=n_syn_b, replace=True)
        ri = rng.integers(len(real_latents), size=4)

        sel_m = torch.as_tensor(mi, dtype=torch.long)
        sel_b = torch.as_tensor(bi, dtype=torch.long)
        m_lat = hard_bank[sel_m].float().to(DEV)
        z_inp = bg_latents[sel_b].float().to(DEV)

        with torch.no_grad():
            z_syn = S11G.sample_student(student, z_inp, m_lat, SEED + 300000 + step, DEV).float()
            z_real = real_latents[ri].to(DEV)
            z_all = torch.cat([z_syn, z_real], dim=0)
            # Random H/V flip in latent+pixel space for extra diversity
            fliph = bool(rng.random() < 0.5)
            flipv = bool(rng.random() < 0.5)
            if fliph:
                z_all = z_all.flip(3)
            if flipv:
                z_all = z_all.flip(2)
            with torch.autocast("cuda", torch.bfloat16):
                y_teacher = vae.decode(z_all / scaling).sample.float()

            w_syn = 1.0 + 3.0 * holes_t[sel_m][:, None].to(DEV)
            if fliph:
                w_syn = w_syn.flip(3)
            if flipv:
                w_syn = w_syn.flip(2)
            w_all = torch.cat([w_syn, torch.ones((4, 1, 256, 256), device=DEV)], dim=0)

        with torch.autocast("cuda", torch.bfloat16):
            y_pred = lite(z_all)
            loss = edge_losses(y_pred.float(), y_teacher, w_all)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lite.parameters(), 2.0)
        opt.step()
        sched.step()

        lv = float(loss.detach())
        ema_loss = lv if ema_loss is None else 0.95 * ema_loss + 0.05 * lv
        if step % 500 == 0 or step == steps:
            print(f"[taesd_lite] step {step:4d}/{steps} | ema_loss={ema_loss:.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

    lite.eval()
    torch.save(dict(state_dict=lite.state_dict(), chs=(64, 48, 32, 16), steps=steps), ckpt_fp)
    print(f"[taesd_lite] Saved {ckpt_fp}", flush=True)
    return lite, student, vae, scaling


@torch.no_grad()
def evaluate_and_export(lite, vae, scaling, S12):
    # 1. Exact MACs, params, and RTX 5060 latency comparison
    dummy = torch.randn((1, 4, 32, 32), device=DEV)
    macs_taesd = count_conv_macs(vae.decoder, dummy)
    macs_lite = count_conv_macs(lite, dummy)
    params_taesd = sum(p.numel() for p in vae.decoder.parameters())
    params_lite = sum(p.numel() for p in lite.parameters())

    def bench_host(fn):
        for _ in range(30):
            with torch.autocast("cuda", torch.bfloat16):
                _ = fn(dummy)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(200):
            with torch.autocast("cuda", torch.bfloat16):
                _ = fn(dummy)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / 200.0

    ms_taesd = bench_host(lambda z: vae.decode(z).sample)
    ms_lite = bench_host(lite)

    # 2. Held-out fidelity check on the exact n=20 fp16_fidelity cases (unseen eval masks)
    refs = np.load("experiments/fp16_fidelity/refs.npz", allow_pickle=False)
    z0_blend = torch.from_numpy(refs["z0_blend"]).float().to(DEV)
    ref_dec = refs["decoded_ref"]          # [20, 256, 256, 3] in [0,1]
    holes = refs["holes"]                  # [20, 256, 256]
    bg_imgs = refs["bg_imgs"]              # [20, 256, 256, 3] uint8
    gseeds = refs["grain_seeds"]
    ref_blur = refs["ref_blur"].astype(bool)
    ref_lv = refs["ref_lapvar"]

    raw_lite = lite(z0_blend).float().cpu()
    dec_lite01 = ((raw_lite + 1.0) / 2.0).clamp(0, 1)  # [20,3,256,256]
    dec_lite_hwc = dec_lite01.permute(0, 2, 3, 1).numpy()

    psnrs, hole_psnrs, lv_errs, agrees = [], [], [], []
    for i in range(len(z0_blend)):
        diff = dec_lite_hwc[i] - ref_dec[i]
        psnrs.append(10.0 * np.log10(1.0 / max(float((diff ** 2).mean()), 1e-12)))
        m_bool = holes[i] > 0.2
        hole_psnrs.append(10.0 * np.log10(1.0 / max(float((diff[m_bool] ** 2).mean()), 1e-12)))

        mpx = torch.from_numpy(holes[i])[None, None].float()
        bg01 = torch.from_numpy(bg_imgs[i]).permute(2, 0, 1)[None].float() / 255.0
        pre = (mpx * dec_lite01[i:i + 1] + (1.0 - mpx) * bg01).clamp(0, 1)
        grain = torch.randn(*pre.shape, generator=torch.Generator().manual_seed(int(gseeds[i])))
        tex = S12.texture_pass(pre, mpx, TEX_LAM, TEX_ALPHA, grain=grain)
        lv = S12.lapvar_128(S12.crop_square(tex[0].permute(1, 2, 0).numpy(), holes[i]))
        lv_errs.append(abs(lv - ref_lv[i]) / max(ref_lv[i], 1e-9) * 100.0)
        agrees.append((TAU_BLUR <= lv <= TAU_UPPER) == ref_blur[i])

    # 3. Export TRT 8.2.1 ONNX (opset 13, IR v7) + ORT parity check
    lite_cpu = lite.cpu().eval()
    dummy_cpu = torch.randn((1, 4, 32, 32), dtype=torch.float32)
    ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs = dict(opset_version=13, input_names=["latent"], output_names=["image"], do_constant_folding=True)
    try:
        torch.onnx.export(lite_cpu, dummy_cpu, str(ONNX_PATH), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(lite_cpu, dummy_cpu, str(ONNX_PATH), **export_kwargs)
    m_onnx = onnx.load(str(ONNX_PATH))
    m_onnx.ir_version = 7
    onnx.checker.check_model(m_onnx)
    onnx.save(m_onnx, str(ONNX_PATH))

    pt_out = lite_cpu(dummy_cpu).numpy()
    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["image"], {"latent": dummy_cpu.numpy()})[0]
    ort_max_err = float(np.abs(pt_out - ort_out).max())
    onnx_mb = ONNX_PATH.stat().st_size / (1024 * 1024)
    lite.to(DEV)

    report = dict(
        params_taesd=params_taesd, params_lite=params_lite, param_ratio=round(params_taesd / params_lite, 2),
        gmacs_taesd=round(macs_taesd / 1e9, 3), gmacs_lite=round(macs_lite / 1e9, 3),
        mac_reduction=round(macs_taesd / macs_lite, 2),
        host_ms_taesd=round(ms_taesd, 3), host_ms_lite=round(ms_lite, 3),
        host_speedup=round(ms_taesd / ms_lite, 2),
        eval20_full_psnr_db=round(float(np.mean(psnrs)), 2),
        eval20_hole_psnr_db=round(float(np.mean(hole_psnrs)), 2),
        eval20_lapvar_rel_err_pct=round(float(np.mean(lv_errs)), 2),
        eval20_gate_agree=f"{int(sum(agrees))}/{len(agrees)}",
        onnx_path=str(ONNX_PATH), onnx_mb=round(onnx_mb, 3),
        onnx_ir=m_onnx.ir_version, onnx_opset=13, ort_max_abs_err=ort_max_err,
    )
    json.dump(report, open(OUT_DIR / "taesd_lite_report.json", "w"), indent=2)
    print("\n=== EXP-020 TAESD-LITE BENCHMARK & FIDELITY ===")
    print(json.dumps(report, indent=2), flush=True)
    return report


def build_lite_pool_and_eval_downstream(lite, student, vae, scaling, S12, S11G, M11):
    pool_fp = SEG_DIR / "pools" / "student_taesd_lite.npz"
    if not pool_fp.exists():
        print("\n[pools] Generating 500 EXP-015 student samples decoded with TAESD-Lite...", flush=True)
        bank_path = "experiments/EXP_005_mask_synthesis/synthetic_masks_fp16.npy"
        raw_masks = np.load(bank_path).astype(np.float32)
        hard_bank, holes_all = S11G.build_mask_bank(M11, bank_path)
        bg_df = pd.read_csv("data/manifests/background_manifest.csv")
        bg_latents, bg_imgs = M11.build_eval_bg_latents(vae, scaling, len(bg_df), DEV)

        # Match exact seed & sampling of student_ungated in scripts/28_seg_shootout.py
        rng = np.random.default_rng(2026 + 15)
        xs, ys = [], []
        n_total, chunk = 0, 16
        while len(xs) < 500:
            mi = rng.integers(len(raw_masks), size=chunk)
            bi = rng.integers(len(bg_df), size=chunk)
            sel_m = torch.as_tensor(mi, dtype=torch.long)
            sel_b = torch.as_tensor(bi, dtype=torch.long)
            m = hard_bank[sel_m].float().to(DEV)
            z_inp = bg_latents[sel_b].float().to(DEV)
            z0 = S11G.sample_student(student, z_inp, m, SEED + 80000 + n_total, DEV)
            with torch.autocast("cuda", torch.bfloat16):
                dec = ((lite(z0.float()) + 1.0) / 2.0).clamp(0, 1).float().cpu()
            bg01 = bg_imgs[sel_b].float() / 255.0
            mpx = torch.stack([torch.from_numpy(holes_all[int(k)]) for k in sel_m])[:, None].float()
            pre = (mpx * dec + (1.0 - mpx) * bg01).clamp(0, 1)
            grain = torch.randn(*pre.shape, generator=torch.Generator().manual_seed(SEED + 90000 + n_total))
            tex = S12.texture_pass(pre, mpx, TEX_LAM, TEX_ALPHA, grain=grain)
            tex_u8 = (tex * 255.0).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
            for j in range(chunk):
                if len(xs) < 500:
                    xs.append(tex_u8[j])
                    ys.append((raw_masks[int(mi[j])] > 0.5).astype(np.uint8))
            n_total += chunk
        np.savez_compressed(pool_fp, imgs=np.stack(xs), masks=np.stack(ys))
        print(f"[pools] Saved {pool_fp}", flush=True)

    del student, vae, lite
    gc.collect()
    torch.cuda.empty_cache()

    # 10-seed downstream verification vs real_strong_aug and full-TAESD student_ungated_strong_aug
    s28 = load_module("scripts/28_seg_shootout.py", "m28_optB")
    tr_real, va, te = s28.load_real_splits()
    arm = "student_taesd_lite_strong_aug"
    syn_pair = s28.load_syn_pool(SEG_DIR, arm)
    seeds = list(range(10))

    summary = {}
    for m in s28.MODELS:
        for s in seeds:
            s28.train_one(m, arm, s, tr_real, va, te, syn_pair, SEG_DIR, epochs=25, force=False)

        d_lite = np.array([json.load(open(SEG_DIR / "runs" / m / arm / f"seed{s}.json"))["test"]["dice"] for s in seeds])
        d_full = np.array([json.load(open(SEG_DIR / "runs" / m / "student_ungated_strong_aug" / f"seed{s}.json"))["test"]["dice"] for s in seeds])
        d_saug = np.array([json.load(open(SEG_DIR / "runs" / m / "real_strong_aug" / f"seed{s}.json"))["test"]["dice"] for s in seeds])
        summary[m] = dict(
            taesd_lite_dice=f"{d_lite.mean():.4f}+-{d_lite.std(ddof=1):.4f}",
            taesd_full_dice=f"{d_full.mean():.4f}+-{d_full.std(ddof=1):.4f}",
            real_strong_aug_dice=f"{d_saug.mean():.4f}+-{d_saug.std(ddof=1):.4f}",
            vs_strong_aug_delta=round(float((d_lite - d_saug).mean()), 4),
            vs_strong_aug_t_p=round(float(ttest_rel(d_lite, d_saug).pvalue), 4),
            vs_strong_aug_w_p=round(float(wilcoxon(d_lite, d_saug).pvalue), 4),
            vs_strong_aug_wins=f"{int((d_lite > d_saug).sum())}/10",
            vs_full_taesd_delta=round(float((d_lite - d_full).mean()), 4),
            vs_full_taesd_t_p=round(float(ttest_rel(d_lite, d_full).pvalue), 4),
        )
    json.dump(summary, open(OUT_DIR / "downstream_10seed_comparison.json", "w"), indent=2)
    print("\n=== EXP-020 DOWNSTREAM PRESERVATION (10 SEEDS) ===")
    print(json.dumps(summary, indent=2), flush=True)


def main():
    S12 = load_module("scripts/12_rejection_gate_and_dsyn.py", "m12_optB")
    S11G = load_module("scripts/11g_train_direct_x0_student.py", "m11g_optB")
    M11, E04B = S12.M11, S12.E04B

    lite, student, vae, scaling = train_taesd_lite(S12, S11G, M11, E04B, steps=3000, batch=32)
    evaluate_and_export(lite, vae, scaling, S12)
    build_lite_pool_and_eval_downstream(lite, student, vae, scaling, S12, S11G, M11)


if __name__ == "__main__":
    main()

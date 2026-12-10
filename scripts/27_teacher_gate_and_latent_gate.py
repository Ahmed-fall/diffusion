#!/usr/bin/env python3
"""EXP-014 blur-gate yield and pre-decode latent-gate feasibility.

Part A measures the EXP-014 teacher acceptance yield under the exact EXP-016
blur band, both before and after the locked unsharp+grain texture pass.

Part B generates fresh EXP-015 student samples on the fixed 256 held-out
EXP-005 masks and the 82-background pool, then splits mask and background
sources 70/30 (zero source leakage) to fit Ridge/Logistic probes on 20 latent
high-frequency features.  It reports Spearman rho, ROC-AUC, precision/recall
operating points, and Jetson Nano MAXN/5W decoder latency/energy savings from
rejecting predicted blur failures before TAESD decode.
"""
import argparse
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

DEV = os.environ.get("EDGE_DEV", "cuda")
SEED = int(os.environ.get("EDGE_SEED", "42"))
DEFAULT_OUT = "experiments/EXP_017_latent_gate_feasibility"
DEFAULT_STUDENT = "experiments/EXP_015_student_direct_x0/ckpt_student_direct_x0.pt"
DEFAULT_BASE = "experiments/EXP_003_latent_tiny_ldm/checkpoints/ckpt_step_015000.pt"
DEFAULT_TEACHER = "experiments/EXP_014_masked_inpaint_teacher_geomaug/ckpt_inpaint_teacher.pt"
DEFAULT_EXPECT_COND = "clean_bg_hardlatent_geomaug_local_v1"
DEFAULT_BLUR_JSON = "records/diag_vae_ceiling.json"
TEX_LAM = 1.0
TEX_ALPHA = 0.1


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


S12 = load_module("scripts/12_rejection_gate_and_dsyn.py", "m12_latent_gate")
S11G = load_module("scripts/11g_train_direct_x0_student.py", "m11g_latent_gate")
M11 = S12.M11
E04B = S12.E04B


def gate_band(path):
    if path and Path(path).exists():
        fair = json.load(open(path))["roundtrip_real"]
        return float(fair["p20"]), float(fair["p99"]), str(path)
    return 2.5468677236519603, 25.491836401845898, "fallback_constants"


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, c - h), min(1.0, c + h)]


def parse_perf(path):
    import re
    txt = Path(path).read_text()
    qps = float(re.search(r"Throughput:\s+([0-9.]+)\s+qps", txt).group(1))
    e2e = re.search(
        r"End-to-End Host Latency:.*mean = ([0-9.]+) ms, median = ([0-9.]+) ms, percentile\(95%\) = ([0-9.]+) ms",
        txt)
    gpu = re.search(
        r"GPU Compute Time:.*mean = ([0-9.]+) ms, median = ([0-9.]+) ms, percentile\(95%\) = ([0-9.]+) ms",
        txt)
    return dict(qps=qps, mean_ms=float(e2e.group(1)), med_ms=float(e2e.group(2)),
                p95_ms=float(e2e.group(3)), gpu_med_ms=float(gpu.group(2)))


def parse_tegra(path, active_only=True):
    import re
    import statistics
    ram, gr3d, p_in, p_gpu, p_cpu = [], [], [], [], []
    for line in Path(path).read_text().splitlines():
        m_ram = re.search(r"RAM\s+(\d+)/(\d+)MB", line)
        m_gr3d = re.search(r"GR3D_FREQ\s+(\d+)%", line)
        m_pin = re.search(r"POM_5V_IN\s+(\d+)/(\d+)", line)
        m_pgpu = re.search(r"POM_5V_GPU\s+(\d+)/(\d+)", line)
        m_pcpu = re.search(r"POM_5V_CPU\s+(\d+)/(\d+)", line)
        if not (m_ram and m_gr3d and m_pin):
            continue
        if active_only and int(m_gr3d.group(1)) == 0:
            continue
        ram.append(int(m_ram.group(1)))
        gr3d.append(int(m_gr3d.group(1)))
        p_in.append(int(m_pin.group(1)))
        if m_pgpu:
            p_gpu.append(int(m_pgpu.group(1)))
        if m_pcpu:
            p_cpu.append(int(m_pcpu.group(1)))
    if not p_in and active_only:
        return parse_tegra(path, active_only=False)
    return dict(n_samples=len(p_in), ram_peak_mb=max(ram) if ram else None,
                gr3d_mean_pct=statistics.mean(gr3d) if gr3d else None,
                power_in_mw=statistics.mean(p_in) if p_in else None,
                power_gpu_mw=statistics.mean(p_gpu) if p_gpu else None,
                power_cpu_mw=statistics.mean(p_cpu) if p_cpu else None)


def jetson_costs():
    out = {}
    log_dir = Path("experiments/jetson_nano_logs")
    for mode in ("MAXN", "5W"):
        try:
            st = parse_perf(log_dir / f"exp015_student_fp16_{mode}_perf.log")
            dec = parse_perf(log_dir / f"taesd_decoder_fp16_{mode}_perf.log")
            tegra = parse_tegra(log_dir / f"taesd_decoder_fp16_{mode}_tegrastats.log", True)
            out[mode] = dict(
                student_ms=st["med_ms"], decode_ms=dec["med_ms"],
                decode_energy_mj=tegra["power_in_mw"] * dec["med_ms"] / 1000.0,
                decode_power_w=tegra["power_in_mw"] / 1000.0,
            )
        except Exception as exc:
            out[mode] = dict(error=f"{type(exc).__name__}: {exc}")
    return out


def load_student(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("ema_state", "student_state"):
        state = ck.get(key)
        if isinstance(state, dict) and state:
            break
    else:
        raise KeyError(f"{path}: no student state")
    model = M11.TinyUNet(w=(32, 64, 96), tem=128)
    model.load_state_dict(state, strict=True)
    model.eval()
    base = ck.get("args", {}).get("base_ckpt", DEFAULT_BASE)
    return model, base


def load_taesd(base_ckpt):
    unet, ckpt, vae, latent_size, scaling = E04B.build_latent_stack(str(base_ckpt), DEV)
    del unet
    torch.cuda.empty_cache()
    vae.eval()
    return vae, float(scaling), int(latent_size)


def teacher_yield(args, out, tau_blur, tau_upper):
    n = args.yield_n
    teacher, vae, scaling = S12.build_teacher(args.teacher_ckpt, args.base_ckpt,
                                              args.expect_cond, DEV)
    abar = M11.ab1000()
    ts = M11.ts_grid_teacher(20, DEV)
    bg_latents, bg_imgs = M11.build_eval_bg_latents(vae, scaling, n, DEV)
    ml_all, holes, hole_idx = S12.build_holes_any(n, 0.5)
    bg_fps = pd.read_csv("data/manifests/background_manifest.csv")["filepath"].tolist()

    rows = []
    started = time.perf_counter()
    for i0 in range(0, n, args.gen_chunk):
        i1 = min(i0 + args.gen_chunk, n)
        z_inp = bg_latents[i0:i1].float().to(DEV)
        ml = ml_all[i0:i1].float().to(DEV)
        z0 = M11.sample_inpaint(teacher, z_inp, ml, abar, ts, seed=SEED + 999 + i0)
        dec = M11.decode_basis(vae, z0, scaling)
        bg01 = bg_imgs[i0:i1].float() / 255.0
        mpx = torch.stack([torch.from_numpy(h) for h in holes[i0:i1]])[:, None].float()
        pre = (mpx * dec + (1 - mpx) * bg01).clamp(0, 1)
        grain = torch.randn(*pre.shape, generator=torch.Generator().manual_seed(SEED + 777 + i0))
        tex = S12.texture_pass(pre, mpx, TEX_LAM, TEX_ALPHA, grain=grain)
        for j in range(i0, i1):
            lv_raw = S12.lapvar_128(S12.crop_square(
                pre[j - i0].permute(1, 2, 0).float().cpu().numpy(), holes[j]))
            lv = S12.lapvar_128(S12.crop_square(
                tex[j - i0].permute(1, 2, 0).float().cpu().numpy(), holes[j]))
            rows.append(dict(idx=j, bg_source=bg_fps[j % len(bg_fps)],
                             hole_source_idx=int(hole_idx[j]),
                             lapvar_raw=round(float(lv_raw), 6),
                             lapvar=round(float(lv), 6),
                             blur_raw=bool(tau_blur <= lv_raw <= tau_upper),
                             blur=bool(tau_blur <= lv <= tau_upper),
                             below_floor=bool(lv < tau_blur),
                             above_ceil=bool(lv > tau_upper)))
        if i1 % max(args.gen_chunk, 128) == 0 or i1 == n:
            print(f"[yield] {i1}/{n} {time.perf_counter() - started:.1f}s", flush=True)

    df = pd.DataFrame(rows)
    k_raw = int(df["blur_raw"].sum())
    k_post = int(df["blur"].sum())
    summary = dict(
        n=n, tau_blur=tau_blur, tau_upper=tau_upper,
        texture=dict(lam=TEX_LAM, alpha=TEX_ALPHA),
        raw_pass=k_raw, raw_pass_rate=k_raw / n, raw_wilson95=wilson(k_raw, n),
        post_pass=k_post, post_pass_rate=k_post / n, post_wilson95=wilson(k_post, n),
        below_floor=int(df["below_floor"].sum()),
        above_ceil=int(df["above_ceil"].sum()),
        lapvar_raw_mean=float(df["lapvar_raw"].mean()),
        lapvar_raw_median=float(df["lapvar_raw"].median()),
        lapvar_raw_p20=float(df["lapvar_raw"].quantile(0.20)),
        lapvar_post_mean=float(df["lapvar"].mean()),
        lapvar_post_median=float(df["lapvar"].median()),
        lapvar_post_p20=float(df["lapvar"].quantile(0.20)),
        elapsed_s=round(time.perf_counter() - started, 2),
    )
    json.dump(summary, open(out / "teacher_yield.json", "w"), indent=2)
    df.to_csv(out / "teacher_yield.csv", index=False)
    print(f"[yield] raw {k_raw}/{n} ({k_raw/n:.3f}) post {k_post}/{n} ({k_post/n:.3f}) "
          f"floor_fail {summary['below_floor']} ceil_fail {summary['above_ceil']}", flush=True)
    del teacher, vae
    torch.cuda.empty_cache()
    return summary


def latent_features(z, m):
    z = z.float()
    m = (m.float() > 0.5).float()
    lap_k = z.new_tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
    lap = F.conv2d(z, lap_k.view(1, 1, 3, 3).expand(4, 1, 3, 3), padding=1, groups=4)
    area = m.sum(dim=(2, 3)).clamp_min(1.0)
    lap_in = (lap.square() * m).sum(dim=(2, 3)) / area
    abs_in = (lap.abs() * m).sum(dim=(2, 3)) / area

    kx = z.new_tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
    ky = kx.transpose(0, 1)
    gx = F.conv2d(z, kx.view(1, 1, 3, 3).expand(4, 1, 3, 3), padding=1, groups=4)
    gy = F.conv2d(z, ky.view(1, 1, 3, 3).expand(4, 1, 3, 3), padding=1, groups=4)
    grad_in = ((gx.square() + gy.square()) * m).sum(dim=(2, 3)) / area

    k = torch.arange(-2.0, 2.25, 1.0, device=z.device, dtype=z.dtype)
    g = torch.exp(-(k.square()) / (2 * 1.5 * 1.5))
    g = (g / g.sum()).view(1, 1, -1, 1)
    blur = F.conv2d(z, g.expand(4, 1, -1, 1), padding=(2, 0), groups=4)
    blur = F.conv2d(blur, g.transpose(2, 3).expand(4, 1, 1, -1), padding=(0, 2), groups=4)
    hf_in = ((z - blur).square() * m).sum(dim=(2, 3)) / area

    m_out = 1.0 - m
    area_out = m_out.sum(dim=(2, 3)).clamp_min(1.0)
    lap_out = (lap.square() * m_out).sum(dim=(2, 3)) / area_out

    denom = area[:, 0] * z.shape[1]
    inside = (z * m).sum(dim=(1, 2, 3)) / denom
    inside_var = ((z.square() * m).sum(dim=(1, 2, 3)) / denom - inside.square()).clamp_min(0)
    denom_out = area_out[:, 0] * z.shape[1]
    outside = (z * m_out).sum(dim=(1, 2, 3)) / denom_out
    outside_var = ((z.square() * m_out).sum(dim=(1, 2, 3)) / denom_out - outside.square()).clamp_min(0)

    ratio = lap_in.mean(dim=1) / lap_out.mean(dim=1).clamp_min(1e-6)
    dil = F.max_pool2d(m, 3, 1, 1)
    ero = -F.max_pool2d(-m, 3, 1, 1)
    perimeter = (dil - ero).sum(dim=(2, 3))[:, 0]
    compact = perimeter / area[:, 0].sqrt().clamp_min(1e-6)

    fill = []
    for j in range(z.shape[0]):
        ys, xs = torch.nonzero(m[j, 0] > 0.5, as_tuple=True)
        if ys.numel() < 2:
            fill.append(0.0)
            continue
        bw = float(ys.max() - ys.min() + 1)
        bh = float(xs.max() - xs.min() + 1)
        fill.append(float(m[j, 0].sum().item()) / max(bw * bh, 1.0))
    fill = z.new_tensor(fill)

    feats = torch.cat([
        lap_in, abs_in, grad_in, hf_in,
        (area[:, 0] / (z.shape[2] * z.shape[3])).unsqueeze(1),
        inside.unsqueeze(1), inside_var.sqrt().unsqueeze(1),
        outside.unsqueeze(1), outside_var.sqrt().unsqueeze(1),
        ratio.unsqueeze(1), compact.unsqueeze(1), fill.unsqueeze(1),
    ], dim=1)
    names = (
        [f"lapvar_c{c}" for c in range(4)]
        + [f"abs_lap_c{c}" for c in range(4)]
        + [f"grad_c{c}" for c in range(4)]
        + [f"hf_c{c}" for c in range(4)]
        + ["mask_area_frac", "z_mean_in", "z_std_in", "z_mean_out", "z_std_out",
           "lap_ratio_in_out", "mask_compactness", "mask_bbox_fill"]
    )
    return feats, names


def build_gate_pool(args, out, vae, scaling, student, tau_blur, tau_upper):
    bank_path = "experiments/EXP_005_mask_synthesis/synthetic_masks_fp16.npy"
    raw_masks = np.load(bank_path).astype(np.float32)
    eval_ids = np.random.RandomState(SEED + 5).choice(len(raw_masks), 256, replace=False)
    hard_bank, holes_all = S11G.build_mask_bank(M11, bank_path)
    bg_df = pd.read_csv("data/manifests/background_manifest.csv")
    bg_paths = bg_df["filepath"].tolist()
    bg_latents, bg_imgs = M11.build_eval_bg_latents(vae, scaling, len(bg_paths), DEV)
    n_bg = len(bg_paths)

    rng = np.random.default_rng(args.seed + 200)
    mask_perm = rng.permutation(eval_ids)
    n_mask_train = int(round(0.7 * len(mask_perm)))
    train_masks, test_masks = mask_perm[:n_mask_train], mask_perm[n_mask_train:]
    bg_perm = rng.permutation(n_bg)
    n_bg_train = int(round(0.7 * n_bg))
    train_bgs, test_bgs = bg_perm[:n_bg_train], bg_perm[n_bg_train:]

    cfg = {
        "train": dict(n=args.gate_train_n, masks=train_masks, bgs=train_bgs),
        "test": dict(n=args.gate_test_n, masks=test_masks, bgs=test_bgs),
    }
    print(f"[gate] masks train/test {len(train_masks)}/{len(test_masks)}; "
          f"bgs {len(train_bgs)}/{len(test_bgs)}; samples "
          f"{args.gate_train_n}/{args.gate_test_n}", flush=True)

    rows, feats_all, names = [], [], None
    feature_seconds = 0.0
    global_idx = 0
    for split, c in cfg.items():
        n = c["n"]
        mi = rng.choice(c["masks"], size=n, replace=True)
        bi = rng.choice(c["bgs"], size=n, replace=True)
        for i0 in range(0, n, args.gen_chunk):
            i1 = min(i0 + args.gen_chunk, n)
            sel_m = torch.as_tensor(mi[i0:i1], dtype=torch.long)
            sel_b = torch.as_tensor(bi[i0:i1], dtype=torch.long)
            m = hard_bank[sel_m].float().to(DEV)
            z_inp = bg_latents[sel_b].float().to(DEV)
            chunk_seed = SEED + 50000 + global_idx
            z0 = S11G.sample_student(student, z_inp, m, chunk_seed, DEV)
            dec = M11.decode_basis(vae, z0, scaling)
            bg01 = bg_imgs[sel_b].float() / 255.0
            mpx = torch.stack([torch.from_numpy(holes_all[int(k)]) for k in sel_m])[:, None].float()
            pre = (mpx * dec + (1 - mpx) * bg01).clamp(0, 1)
            grain = torch.randn(*pre.shape, generator=torch.Generator().manual_seed(
                SEED + 777 + global_idx))
            tex = S12.texture_pass(pre, mpx, TEX_LAM, TEX_ALPHA, grain=grain)

            if z0.is_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            feats, fnames = latent_features(z0, m)
            if z0.is_cuda:
                torch.cuda.synchronize()
            feature_seconds += time.perf_counter() - t0
            if names is None:
                names = fnames
            feats_all.append(feats.cpu())

            for j in range(i1 - i0):
                lv_raw = S12.lapvar_128(S12.crop_square(
                    pre[j].permute(1, 2, 0).float().cpu().numpy(), holes_all[int(sel_m[j])]))
                lv = S12.lapvar_128(S12.crop_square(
                    tex[j].permute(1, 2, 0).float().cpu().numpy(), holes_all[int(sel_m[j])]))
                rows.append(dict(
                    split=split, sample=global_idx, mask_id=int(sel_m[j]),
                    bg_id=int(sel_b[j]), bg_source=bg_paths[int(sel_b[j])],
                    noise_seed=int(chunk_seed), noise_slot=int(j),
                    lapvar_raw=round(float(lv_raw), 6), lapvar=round(float(lv), 6),
                    blur_raw=bool(tau_blur <= lv_raw <= tau_upper),
                    blur=bool(tau_blur <= lv <= tau_upper)))
                global_idx += 1
        print(f"[gate] generated {split} {n}", flush=True)

    X = torch.cat(feats_all).numpy().astype(np.float32)
    meta = pd.DataFrame(rows)
    y_pass = meta["blur"].to_numpy(bool)
    is_train = (meta["split"] == "train").to_numpy()
    Xtr, Xte = X[is_train], X[~is_train]
    ytr, yte = y_pass[is_train], y_pass[~is_train]
    lap = meta["lapvar"].to_numpy(np.float32)
    lap_tr, lap_te = lap[is_train], lap[~is_train]
    if ytr.sum() in (0, len(ytr)) or yte.sum() in (0, len(yte)):
        raise RuntimeError("latent-gate split has a degenerate blur-pass class")

    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import (average_precision_score, precision_recall_curve,
                                 roc_auc_score)
    from sklearn.preprocessing import StandardScaler
    from scipy.stats import spearmanr

    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)
    logit = LogisticRegression(C=1.0, max_iter=4000, class_weight="balanced")
    logit.fit(Xtr_s, ytr)
    ridge = Ridge(alpha=1.0)
    ridge.fit(Xtr_s, lap_tr)

    p_tr = logit.predict_proba(Xtr_s)[:, 1]
    p_te = logit.predict_proba(Xte_s)[:, 1]
    r_tr = ridge.predict(Xtr_s)
    r_te = ridge.predict(Xte_s)
    zero_tr = Xtr[:, 0:4].mean(axis=1)
    zero_te = Xte[:, 0:4].mean(axis=1)

    def sp(a, b):
        v = spearmanr(a, b).statistic
        return None if not np.isfinite(v) else float(v)

    def point(name, score_tr, score_te, thr):
        pred_tr = score_tr >= thr
        pred_te = score_te >= thr
        fail_tr = ~ytr
        fail_te = ~yte
        tp = int((pred_te & fail_te).sum())
        fp = int((pred_te & yte).sum())
        fn = int(((~pred_te) & fail_te).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        reject_rate = float(pred_te.mean())
        true_fail_rate = float(fail_te.mean())
        caught_fraction = float((pred_te & fail_te).mean())
        false_reject_rate = float((pred_te & yte).sum() / max(int(yte.sum()), 1))
        out = dict(
            name=name, threshold=float(thr),
            train_precision=float((pred_tr & fail_tr).sum() / max(int(pred_tr.sum()), 1)),
            train_recall=float((pred_tr & fail_tr).sum() / max(int(fail_tr.sum()), 1)),
            test_precision=prec, test_recall=rec, test_f1=f1,
            test_reject_rate=reject_rate, test_true_fail_rate=true_fail_rate,
            test_caught_fail_fraction=caught_fraction,
            test_false_reject_rate=false_reject_rate,
            test_retained_pass_rate=1.0 - false_reject_rate,
        )
        costs = args.costs
        out["savings"] = {}
        for mode, c in costs.items():
            if "decode_ms" not in c:
                out["savings"][mode] = c
                continue
            dec_ms, dec_mj = c["decode_ms"], c["decode_energy_mj"]
            pipe = c["student_ms"] + dec_ms
            out["savings"][mode] = dict(
                decode_ms=dec_ms, decode_energy_mj=dec_mj,
                student_ms=c["student_ms"], pipeline_ms=pipe,
                decoder_saved_pct=100.0 * reject_rate,
                ms_saved_per_img=reject_rate * dec_ms,
                mj_saved_per_img=reject_rate * dec_mj,
                ms_saved_useful_per_img=caught_fraction * dec_ms,
                mj_saved_useful_per_img=caught_fraction * dec_mj,
                pipeline_saved_pct=100.0 * reject_rate * dec_ms / pipe,
                oracle_ms_saved_per_img=true_fail_rate * dec_ms,
                oracle_mj_saved_per_img=true_fail_rate * dec_mj,
            )
        return out

    def f1_threshold(score, y):
        p, r, t = precision_recall_curve(~y, score)
        f1 = 2 * p * r / np.maximum(p + r, 1e-12)
        if len(t) == 0:
            return float(score.max())
        i = int(np.nanargmax(f1[:-1]))
        return float(t[i])

    def prec95_threshold(score, y):
        p, r, t = precision_recall_curve(~y, score)
        valid = p[:-1] >= 0.95
        if not valid.any() or len(t) == 0:
            return None
        idx = np.where(valid)[0]
        i = int(idx[np.argmax(r[:-1][idx])])
        return float(t[i])

    points = []
    for name, tr, te in (("logistic_fail", 1.0 - p_tr, 1.0 - p_te),
                         ("ridge_neg_lapvar", -r_tr, -r_te),
                         ("zero_param_neg_lapvar", -zero_tr, -zero_te)):
        points.append(point(name + "_f1", tr, te, f1_threshold(tr, ytr)))
        t95 = prec95_threshold(tr, ytr)
        if t95 is not None:
            points.append(point(name + "_prec95", tr, te, t95))

    metrics = dict(
        n_train=int(is_train.sum()), n_test=int((~is_train).sum()),
        pass_rate_train=float(ytr.mean()), pass_rate_test=float(yte.mean()),
        tau_blur=tau_blur, tau_upper=tau_upper,
        groups=dict(
            n_masks_train=len(train_masks), n_masks_test=len(test_masks),
            n_bgs_train=len(train_bgs), n_bgs_test=len(test_bgs),
            mask_overlap=int(len(set(train_masks.tolist()) & set(test_masks.tolist()))),
            bg_overlap=int(len(set(train_bgs.tolist()) & set(test_bgs.tolist()))),
        ),
        auc=dict(
            logistic_pass=float(roc_auc_score(yte, p_te)),
            logistic_pr_auc_pass=float(average_precision_score(yte, p_te)),
            ridge_pass=float(roc_auc_score(yte, r_te)),
            ridge_pr_auc_pass=float(average_precision_score(yte, r_te)),
            zero_param_pass=float(roc_auc_score(yte, zero_te)),
            zero_param_pr_auc_pass=float(average_precision_score(yte, zero_te)),
        ),
        spearman=dict(
            ridge_vs_lapvar=sp(r_te, lap_te),
            zero_param_vs_lapvar=sp(zero_te, lap_te),
            logistic_fail_vs_lapvar=sp(1.0 - p_te, lap_te),
        ),
        feature_ms_per_sample_host=float(1000.0 * feature_seconds / len(X)),
        points=points,
        features=names,
        jetson_costs=args.costs,
        elapsed_s=None,
    )
    np.savez_compressed(
        out / "latent_gate_samples.npz",
        features=X, feature_names=np.asarray(names), split=meta["split"].to_numpy(),
        mask_id=meta["mask_id"].to_numpy(np.int64), bg_id=meta["bg_id"].to_numpy(np.int64),
        bg_source=meta["bg_source"].to_numpy(), noise_seed=meta["noise_seed"].to_numpy(np.int64),
        lapvar=lap, lapvar_raw=meta["lapvar_raw"].to_numpy(np.float32),
        blur=y_pass, blur_raw=meta["blur_raw"].to_numpy(bool),
        train_masks=train_masks, test_masks=test_masks,
        train_bgs=train_bgs, test_bgs=test_bgs,
    )
    pd.concat([meta.reset_index(drop=True),
               pd.DataFrame(X, columns=names)], axis=1).to_csv(
        out / "latent_gate_rows.csv", index=False)
    json.dump(metrics, open(out / "latent_gate_metrics.json", "w"), indent=2)
    print(f"[gate] AUC logistic {metrics['auc']['logistic_pass']:.4f} "
          f"ridge {metrics['auc']['ridge_pass']:.4f} "
          f"zero-param {metrics['auc']['zero_param_pass']:.4f}", flush=True)
    for pt in points:
        print(f"[gate] {pt['name']}: test P {pt['test_precision']:.3f} "
              f"R {pt['test_recall']:.3f} reject {pt['test_reject_rate']:.3f} "
              f"false-reject {pt['test_false_reject_rate']:.3f}", flush=True)
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["all", "yield", "gate"], default="all")
    p.add_argument("--out_dir", default=DEFAULT_OUT)
    p.add_argument("--teacher_ckpt", default=DEFAULT_TEACHER)
    p.add_argument("--base_ckpt", default=DEFAULT_BASE)
    p.add_argument("--expect_cond", default=DEFAULT_EXPECT_COND)
    p.add_argument("--student_ckpt", default=DEFAULT_STUDENT)
    p.add_argument("--blur_json", default=DEFAULT_BLUR_JSON)
    p.add_argument("--yield_n", type=int, default=512)
    p.add_argument("--gate_train_n", type=int, default=420)
    p.add_argument("--gate_test_n", type=int, default=180)
    p.add_argument("--gen_chunk", type=int, default=16)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.yield_n, args.gate_train_n, args.gate_test_n = 16, 24, 16
        args.out_dir += "_smoke"
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tau_blur, tau_upper, band_src = gate_band(args.blur_json)
    args.costs = jetson_costs()
    print(f"[band] {tau_blur:.4f}..{tau_upper:.4f} ({band_src})", flush=True)

    if args.mode in ("all", "yield"):
        teacher_yield(args, out, tau_blur, tau_upper)
    if args.mode in ("all", "gate"):
        student, base = load_student(args.student_ckpt)
        vae, scaling, _ = load_taesd(base)
        student = student.to(DEV)
        started = time.perf_counter()
        m = build_gate_pool(args, out, vae, scaling, student, tau_blur, tau_upper)
        m["elapsed_s"] = round(time.perf_counter() - started, 2)
        json.dump(m, open(out / "latent_gate_metrics.json", "w"), indent=2)


if __name__ == "__main__":
    main()

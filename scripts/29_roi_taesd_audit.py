#!/usr/bin/env python3
"""EXP-019: ROI-only TAESD decoding geometry, halo fidelity, and static TRT bucket audit."""
import gc
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

DEV = os.environ.get("EDGE_DEV", "cuda")
SEED = int(os.environ.get("EDGE_SEED", "42"))
TAU_BLUR = 2.5468677236519603
TAU_UPPER = 25.491836401845898
TEX_LAM, TEX_ALPHA = 1.0, 0.1
OUT_DIR = Path("experiments/EXP_019_roi_taesd_audit")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def hole_latent_bbox(hole_256: np.ndarray, thr: float = 0.01):
    ys, xs = np.nonzero(hole_256 >= thr)
    if len(ys) == 0:
        return 0, 32, 0, 32
    y0 = int(ys.min()) // 8
    y1 = min(32, int(ys.max()) // 8 + 1)
    x0 = int(xs.min()) // 8
    x1 = min(32, int(xs.max()) // 8 + 1)
    return y0, y1, x0, x1


@torch.no_grad()
def main():
    S12 = load_module("scripts/12_rejection_gate_and_dsyn.py", "m12_roi")
    S11G = load_module("scripts/11g_train_direct_x0_student.py", "m11g_roi")
    M11, E04B = S12.M11, S12.E04B

    bank_path = "experiments/EXP_005_mask_synthesis/synthetic_masks_fp16.npy"
    hard_bank, holes_all = S11G.build_mask_bank(M11, bank_path)

    # 1. Exact ROI geometry across all 512 EXP-005 masks
    bboxes = [hole_latent_bbox(h, thr=0.01) for h in holes_all]
    hs = np.array([b[1] - b[0] for b in bboxes])
    ws = np.array([b[3] - b[2] for b in bboxes])
    print("=== 1. EXP-005 MASK SUPPORT GEOMETRY (n=512, m_px >= 0.01 on 32x32 latent grid) ===")
    print(f"  Latent height: med={np.median(hs):.1f}, p75={np.percentile(hs,75):.1f}, max={hs.max()}")
    print(f"  Latent width : med={np.median(ws):.1f}, p75={np.percentile(ws,75):.1f}, max={ws.max()}")
    print(f"  Raw tight area (h=0): mean={(hs*ws/1024).mean()*100:.1f}%, med={np.median(hs*ws/1024)*100:.1f}%\n")

    # 2. Load student & TAESD for n=100 real fidelity check across halo h in {0,1,2,3,4}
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

    bg_df = pd.read_csv("data/manifests/background_manifest.csv")
    bg_latents, bg_imgs = M11.build_eval_bg_latents(vae, scaling, len(bg_df), DEV)

    n = 100
    eval_ids = np.random.RandomState(SEED + 5).choice(len(holes_all), 256, replace=False)[:n]
    bg_ids = np.arange(n) % len(bg_df)

    # Generate 100 real student latents + full-frame TAESD reference
    z0_list, full_pre_list, full_lv_list, full_pass_list, gseeds = [], [], [], [], []
    for i0 in range(0, n, 16):
        i1 = min(i0 + 16, n)
        sel_m = torch.as_tensor(eval_ids[i0:i1], dtype=torch.long)
        sel_b = torch.as_tensor(bg_ids[i0:i1], dtype=torch.long)
        m = hard_bank[sel_m].float().to(DEV)
        z_inp = bg_latents[sel_b].float().to(DEV)
        z0 = S11G.sample_student(student, z_inp, m, SEED + 60000 + i0, DEV)
        dec_full = M11.decode_basis(vae, z0, scaling)  # CPU [B,3,256,256] in [0,1]
        bg01 = bg_imgs[sel_b].float() / 255.0
        mpx = torch.stack([torch.from_numpy(holes_all[int(k)]) for k in sel_m])[:, None].float()
        pre_full = (mpx * dec_full + (1.0 - mpx) * bg01).clamp(0, 1)

        for j in range(i1 - i0):
            idx = i0 + j
            gseed = SEED + 777 + idx
            gseeds.append(gseed)
            grain = torch.randn((1, 3, 256, 256), generator=torch.Generator().manual_seed(gseed))
            tex = S12.texture_pass(pre_full[j:j+1], mpx[j:j+1], TEX_LAM, TEX_ALPHA, grain=grain)
            lv = S12.lapvar_128(S12.crop_square(tex[0].permute(1, 2, 0).numpy(), holes_all[int(eval_ids[idx])]))
            z0_list.append(z0[j:j+1].cpu())
            full_pre_list.append(pre_full[j:j+1])
            full_lv_list.append(lv)
            full_pass_list.append(TAU_BLUR <= lv <= TAU_UPPER)

    del student
    gc.collect()
    torch.cuda.empty_cache()

    print("=== 2. ROI-DECODE FIDELITY vs FULL 32x32 DECODE (n=100 real EXP-015 latents) ===")
    print(f"{'Halo (lat)':>10s} | {'Mean Area%':>10s} | {'Comp PSNR (min)':>16s} | {'Hole L1':>9s} | {'LapVar Err%':>11s} | {'Gate Agree':>10s}")
    print("-" * 82)
    halo_results = []
    for h in [0, 1, 2, 3, 4]:
        psnrs, hole_l1s, lv_rel_errs, agrees, areas = [], [], [], [], []
        for idx in range(n):
            mid = int(eval_ids[idx])
            bid = int(bg_ids[idx])
            hole = holes_all[mid]
            y0, y1, x0, x1 = hole_latent_bbox(hole, thr=0.01)
            cy0, cy1 = max(0, y0 - h), min(32, y1 + h)
            cx0, cx1 = max(0, x0 - h), min(32, x1 + h)
            areas.append(((cy1 - cy0) * (cx1 - cx0)) / 1024.0)

            z_crop = z0_list[idx][:, :, cy0:cy1, cx0:cx1].to(DEV)
            with torch.autocast("cuda", torch.bfloat16):
                raw_crop = vae.decode(z_crop / scaling).sample.float().cpu()
            dec_crop = ((raw_crop + 1.0) / 2.0).clamp(0, 1)

            # Discard halo margins and paste only inner [y0:y1, x0:x1] onto bg canvas
            iy0, iy1 = (y0 - cy0) * 8, (y1 - cy0) * 8
            ix0, ix1 = (x0 - cx0) * 8, (x1 - cx0) * 8
            bg01 = bg_imgs[bid:bid+1].float() / 255.0
            canvas = bg01.clone()
            canvas[:, :, y0*8:y1*8, x0*8:x1*8] = dec_crop[:, :, iy0:iy1, ix0:ix1]

            mpx = torch.from_numpy(hole)[None, None].float()
            pre_roi = (mpx * canvas + (1.0 - mpx) * bg01).clamp(0, 1)

            diff = (pre_roi - full_pre_list[idx]).abs()
            mse = float((diff ** 2).mean().item())
            psnr = 10.0 * np.log10(1.0 / max(mse, 1e-12))
            mask_bool = (mpx >= 0.01).expand_as(diff)
            hl1 = float(diff[mask_bool].mean().item())

            grain = torch.randn((1, 3, 256, 256), generator=torch.Generator().manual_seed(gseeds[idx]))
            tex_roi = S12.texture_pass(pre_roi, mpx, TEX_LAM, TEX_ALPHA, grain=grain)
            lv_roi = S12.lapvar_128(S12.crop_square(tex_roi[0].permute(1, 2, 0).numpy(), hole))
            rel_err = abs(lv_roi - full_lv_list[idx]) / max(full_lv_list[idx], 1e-9) * 100.0
            agree = (TAU_BLUR <= lv_roi <= TAU_UPPER) == full_pass_list[idx]

            psnrs.append(psnr); hole_l1s.append(hl1); lv_rel_errs.append(rel_err); agrees.append(agree)

        rec = dict(
            halo=h,
            mean_area_pct=round(float(np.mean(areas) * 100), 2),
            psnr_mean_db=round(float(np.mean(psnrs)), 2),
            psnr_min_db=round(float(np.min(psnrs)), 2),
            hole_l1_mean=float(np.mean(hole_l1s)),
            lapvar_rel_err_pct=round(float(np.mean(lv_rel_errs)), 3),
            gate_agree=f"{int(sum(agrees))}/{n}",
        )
        halo_results.append(rec)
        print(f"{h:10d} | {rec['mean_area_pct']:9.1f}% | {rec['psnr_mean_db']:6.2f} ({rec['psnr_min_db']:5.2f}) | "
              f"{rec['hole_l1_mean']:9.2e} | {rec['lapvar_rel_err_pct']:10.3f}% | {rec['gate_agree']:>10s}")

    # 3. Static TensorRT bucket efficiency across all 512 masks (using halo h=2)
    print("\n=== 3. STATIC TRT BUCKET COVERAGE & AREA-SCALED JETSON PROJECTION (all 512 masks) ===")
    # Pick smallest halo with >= 50 dB mean PSNR and 100/100 gate agreement
    best_h = next((r["halo"] for r in halo_results if r["psnr_mean_db"] >= 50.0 and r["gate_agree"] == f"{n}/{n}"), 2)
    print(f"Selected near-lossless halo: h={best_h} latent cells ({best_h*8} px)")

    eff_h = np.array([min(32, b[1] + best_h) - max(0, b[0] - best_h) for b in bboxes])
    eff_w = np.array([min(32, b[3] + best_h) - max(0, b[2] - best_h) for b in bboxes])

    # Strategy A: Exact tight rectangular dynamic ROI
    area_tight = float((eff_h * eff_w / 1024.0).mean())

    # Strategy B: Static square buckets {16x16, 24x24, 32x32}
    sq_buckets = [16, 24, 32]
    sq_areas, sq_counts = [], {b: 0 for b in sq_buckets}
    for rh, rw in zip(eff_h, eff_w):
        s = max(rh, rw)
        b = next(x for x in sq_buckets if x >= s)
        sq_counts[b] += 1
        sq_areas.append((b * b) / 1024.0)
    area_sq = float(np.mean(sq_areas))

    # Strategy C: Static rotatable rectangular buckets (transpose if h > w)
    rect_buckets = [(16, 16), (16, 24), (16, 32), (24, 24), (24, 32), (32, 32)]
    rect_areas, rect_counts = [], {b: 0 for b in rect_buckets}
    for rh, rw in zip(eff_h, eff_w):
        s_min, s_max = min(rh, rw), max(rh, rw)
        b = min((b for b in rect_buckets if b[0] >= s_min and b[1] >= s_max), key=lambda x: x[0] * x[1])
        rect_counts[b] += 1
        rect_areas.append((b[0] * b[1]) / 1024.0)
    area_rect = float(np.mean(rect_areas))

    # Sanity-check host PyTorch TAESD latency scaling vs area
    host_ms = {}
    for bh, bw in [(16, 16), (16, 32), (24, 24), (24, 32), (32, 32)]:
        z_dummy = torch.randn((1, 4, bh, bw), device=DEV)
        for _ in range(15):
            with torch.autocast("cuda", torch.bfloat16):
                _ = vae.decode(z_dummy).sample
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            with torch.autocast("cuda", torch.bfloat16):
                _ = vae.decode(z_dummy).sample
        torch.cuda.synchronize()
        host_ms[f"{bh}x{bw}"] = round((time.perf_counter() - t0) * 1000.0 / 100.0, 3)

    # Jetson MAXN/5W measured baseline: student=8.53/21.95 ms (38.9/54.5 mJ), TAESD=85.94/121.47 ms (535.3/443.9 mJ)
    print(f"  Square buckets {{16,24,32}} counts      : {sq_counts}")
    print(f"  Rotatable rect buckets counts         : { {f'{k[0]}x{k[1]}': v for k,v in rect_counts.items()} }")
    print(f"  Host RTX 5060 TAESD sanity ms/img     : {host_ms}\n")
    print(f"{'Decode Strategy':28s} | {'Area%':>6s} | {'MAXN E2E (ms / J)':>20s} | {'5W E2E (ms / J)':>20s} | {'vs Full':>8s}")
    print("-" * 92)
    summary = []
    for name, af in [
        ("Full 32x32 (baseline)", 1.0),
        ("Static Square {16,24,32}", area_sq),
        ("Static Rotatable Rect (6)", area_rect),
        ("Tight Dynamic ROI", area_tight),
    ]:
        mx_ms = 8.53 + af * 85.94
        mx_j = (38.9 + af * 535.3) / 1000.0
        w5_ms = 21.95 + af * 121.47
        w5_j = (54.5 + af * 443.9) / 1000.0
        sp = (8.53 + 85.94) / mx_ms
        print(f"{name:28s} | {af*100:5.1f}% | {mx_ms:6.2f} ms / {mx_j:.3f} J | {w5_ms:6.2f} ms / {w5_j:.3f} J | {sp:6.2f}x")
        summary.append(dict(strategy=name, area_frac=round(af, 4), maxn_ms=round(mx_ms, 2),
                            maxn_j=round(mx_j, 3), w5_ms=round(w5_ms, 2), w5_j=round(w5_j, 3), speedup_maxn=round(sp, 2)))

    json.dump(dict(
        halo_results=halo_results,
        selected_halo=best_h,
        sq_counts=sq_counts,
        rect_counts={f"{k[0]}x{k[1]}": v for k, v in rect_counts.items()},
        host_ms=host_ms,
        projections=summary,
    ), open(OUT_DIR / "roi_taesd_audit.json", "w"), indent=2)


if __name__ == "__main__":
    main()

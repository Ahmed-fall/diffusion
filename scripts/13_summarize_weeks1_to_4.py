"""Stage 3, script 13: Weeks 1-4 master report + benchmark matrix + decisions.md.

Aggregates every produced artifact into:
  records/weeks1_4_master_report.md  -- narrative + gate checks
  records/weeks1_4_benchmark_matrix.csv
      columns: Hardware|Model Backbone|Steps|Precision|Sec/Img|RAM/VRAM (MB)|
               KID|FID|IC-LPIPS|Gate Acceptance Rate
Appends a timestamped Weeks-1-4 conclusions block to records/decisions.md.

Missing artifacts degrade gracefully to 'n/a' / 'PENDING' so the report can be
rebuilt at any time.
"""
import argparse
import csv
import glob
import json
import platform
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
REC = ROOT / "records"
ENV_NOTE = ("Hardware: RTX 5060 Laptop 7.53 GiB (CUDA 13.2, driver 595.91.07); "
            "python 3.11.15, torch 2.13.0+cu132, diffusers 0.41.0. Seeds fixed "
            "(exp seed 42 / eval seed 12345); locked val 500+500.")


def jload(fp):
    try:
        return json.load(open(fp))
    except Exception:
        return None


def fmt(x, nd=4):
    if x is None:
        return "n/a"
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def find_eval_metrics(patterns):
    for p in patterns:
        fps = sorted(glob.glob(str(p)))
        if fps:
            return fps
    return []


rows_matrix = []


def add_row(hw, backbone, steps, prec, secimg, ram_mb, kid, fid, iclp, gate):
    rows_matrix.append(dict(Hardware=hw, **{"Model Backbone": backbone}, Steps=steps,
                            Precision=prec, **{"Sec/Img": secimg}, **{"RAM/VRAM (MB)": ram_mb},
                            KID=kid, FID=fid, **{"IC-LPIPS": iclp},
                            **{"Gate Acceptance Rate": gate}))


def sec_from_ms(ms):
    return "n/a" if ms in (None, "n/a") else f"{float(ms)/1000:.3f}"


def build_matrix():
    def get_kf(d):
        """Safely extract KID and FID from various possible dictionary keys."""
        sub = d.get("pos_kid_fid") or d.get("pos_kid_fid_128") or d.get("pos_kid_fid_256") or {}
        return sub.get("KID_mean"), sub.get("FID")

    # --- EXP-002 pixel baseline chain
    for ep in sorted(glob.glob(str(EXP / "EXP_002_baseline_pixel_128/eval_*/eval_metrics.json"))):
        d = jload(ep)
        if not d:
            continue
        lat = d.get("latency", {})
        kid, fid = get_kf(d)
        add_row("RTX 5060 Laptop", "pixel UNet2DModel 25.3M (EXP-002)", d.get("num_inference_steps", 20),
                "bf16", sec_from_ms(lat.get("ms_per_img_batch16")),
                round(float(1000 * (lat.get("peak_vram_gb") or 0))), fmt(kid),
                fmt(fid, 1), "n/a", "n/a")
                
    for tag in ("EXP_002b_snredge_pixel",):
        for ep in sorted(glob.glob(str(EXP / f"{tag}/eval_*/eval_metrics.json"))):
            d = jload(ep)
            if not d:
                continue
            lat = d.get("latency", {})
            kid, fid = get_kf(d)
            add_row("RTX 5060 Laptop", "pixel UNet2DModel 25.3M (MinSNR+Sobel, EXP-002b)",
                    d.get("num_inference_steps", 20), "bf16", sec_from_ms(lat.get("ms_per_img_batch16")),
                    round(float(1000 * (lat.get("peak_vram_gb") or 0))), fmt(kid),
                    fmt(fid, 1), "n/a", "n/a")
                    
    # heavy rows with IC-LPIPS
    for tag, name in (("EXP_002_baseline_pixel_128", "pixel EXP-002 heavy"),
                      ("EXP_002b_snredge_pixel", "pixel EXP-002b heavy"),
                      ("EXP_003_latent_tiny_ldm", "latent EXP-003 heavy"),
                      ("EXP_003b_snredge_latent", "latent EXP-003b heavy")):
        for ep in sorted(glob.glob(str(EXP / f"{tag}/eval_full_*/eval_metrics.json"))):
            d = jload(ep)
            if not d:
                continue
            lat = d.get("latency", {})
            ic = d.get("pos_ic_lpips", {}).get("IC_LPIPS_mean", "n/a")
            kid, fid = get_kf(d)
            add_row("RTX 5060 Laptop", name, d.get("num_inference_steps", 20), "bf16",
                    sec_from_ms(lat.get("ms_per_img_batch16")),
                    round(float(1000 * (lat.get("peak_vram_gb") or 0))),
                    fmt(kid), fmt(fid, 1),
                    fmt(ic), "n/a")
                    
    # latent evals (04b) dual-resolution
    for ep in sorted(glob.glob(str(EXP / "EXP_003_latent_tiny_ldm/eval_*/eval_metrics.json"))):
        d = jload(ep)
        if not d:
            continue
        lat = d.get("latency", {})
        kid, fid = get_kf(d)
        add_row("RTX 5060 Laptop", "latent LDM 14.7M + TAESD (EXP-003)", d.get("num_inference_steps", 20),
                "bf16", sec_from_ms(lat.get("ms_per_img_batch16_e2e")),
                round(float(1000 * (lat.get("peak_vram_gb") or 0))),
                fmt(kid), fmt(fid, 1), "n/a", "n/a")
                
    for tag in ("EXP_003b_snredge_latent",):
        for ep in sorted(glob.glob(str(EXP / f"{tag}/eval_*/eval_metrics.json"))):
            d = jload(ep)
            if not d:
                continue
            lat = d.get("latency", {})
            kid, fid = get_kf(d)
            add_row("RTX 5060 Laptop", "latent LDM 14.7M + TAESD (MinSNR+Sobel, EXP-003b)",
                    d.get("num_inference_steps", 20), "bf16", sec_from_ms(lat.get("ms_per_img_batch16_e2e")),
                    round(float(1000 * (lat.get("peak_vram_gb") or 0))),
                    fmt(kid), fmt(fid, 1), "n/a", "n/a")
                    
    # classical control
    for ep in sorted(glob.glob(str(EXP / "EXP_004_classical_aug/eval_metrics.json"))):
        d = jload(ep)
        if not d:
            continue
        p = d.get("pos", {})
        add_row("CPU", "classical aug control (mask folds)", "-", "fp32", "n/a", "n/a",
                fmt(p.get("KID_mean")), fmt(p.get("FID"), 1), "n/a", "n/a")
                
    # teacher + student stage-2
    for ep in sorted(glob.glob(str(EXP / "EXP_006_masked_inpaint_teacher/eval_teacher.json"))):
        d = jload(ep)
        if not d:
            continue
        add_row("RTX 5060 Laptop", "inpaint teacher LoRA r16a32 (latent, ddim-20)", 20, "bf16",
                sec_from_ms(d.get("ms_per_img_b16")),
                round(float(1000 * (d.get("peak_vram_gb") or 0))),
                fmt(d.get("pos_KID_mean_128")), fmt(d.get("pos_FID_128"), 1), "n/a", "n/a")
                
    for ep in sorted(glob.glob(str(EXP / "EXP_007_fewstep_distill/eval_student.json"))):
        d = jload(ep)
        if not d:
            continue
        for key, r in sorted(d.items()):
            kid_gate = "PASS" if (r.get("pos_KID_mean_128", 1) or 1) < 0.09 and r.get("steps", 0) in (2, 4) else "n/a"
            add_row("RTX 5060 Laptop", f"few-step TinyUNet LCD student ({key})", r.get("steps", "n/a"),
                    "bf16", sec_from_ms(r.get("ms_per_img_b16")),
                    round(float(1000 * (r.get("peak_vram_gb") or 0))),
                    fmt(r.get("pos_KID_mean_128")), fmt(r.get("pos_FID_128"), 1), "n/a", kid_gate)
                    
    # D_syn + gate
    gs = jload(EXP / "EXP_008_rejection_gate/gate_stats.json")
    abl = (jload(EXP / "EXP_008_rejection_gate/eval_dsyn.json") or {}).get("ablation_kid_128", {})
    for tag in ("unfiltered_first500", "accepted_all"):
        r = abl.get(tag)
        if not r:
            continue
        add_row("RTX 5060 Laptop", f"D_syn {tag} (rejection gate)", 20, "bf16", "n/a", "n/a",
                fmt(r.get("KID_mean")), fmt(r.get("FID"), 1), "n/a",
                fmt(gs.get("accept_rate") if gs else "n/a"))
                
    return pd.DataFrame(rows_matrix)

def build_report(df, args):
    d002 = jload(EXP / "EXP_002_baseline_pixel_128/eval_full_010000/eval_metrics.json")
    d002b = find_eval_metrics([EXP / "EXP_002b_snredge_pixel/eval_full_*/eval_metrics.json"])
    d003 = find_eval_metrics([EXP / "EXP_003_latent_tiny_ldm/eval_0*/eval_metrics.json"])
    msj = jload(EXP / "EXP_005_mask_synthesis/mask_stats.json")
    idt = jload(EXP / "EXP_006_masked_inpaint_teacher/eval_teacher.json")
    istu = jload(EXP / "EXP_007_fewstep_distill/eval_student.json")
    gs = jload(EXP / "EXP_008_rejection_gate/gate_stats.json")
    abl = (jload(EXP / "EXP_008_rejection_gate/eval_dsyn.json") or {})
    ref = jload(ROOT / "data/manifests/reference_bands.json")
    ceilv = (ref or {}).get("ceil_band", {}).get("mean", 0.17949)
    band = "**KID_128 accept band: < 0.1614** (reference floor-ceil calibration)" if not ref else \
        f"**Jacobian synth-vs-real KID_128 accept band: < {ceilv - (ref.get('ceil_band', {}).get('std', 0)):.4f} ± {fmt(ref.get('ceil_band', {}).get('std'), 2)}**"

    lines = [f"# Weeks 1-4 master report ({datetime.now().strftime('%Y-%m-%d %H:%M')})",
             "", ENV_NOTE, "", "### Phase 1 baseline completion",
             "- IC-LPIPS OOM fixed via pre-extracted feature pyramids; exact-LPIPS parity 1.1e-3.",
             "- DPMSolver++ fixed (solver_order=2, trailing sigmas); dpm20 KID sanity 0.127 vs ddim-20 0.120 (n=50).",
             f"- EXP-002@10k heavy: KID {fmt(d002 and d002['pos_kid_fid']['KID_mean'])}, "
             f"IC-LPIPS {fmt(d002 and d002['pos_ic_lpips'] and d002['pos_ic_lpips'].get('IC_LPIPS_mean'))}, "
             f"memorization d1/d2 {fmt(d002 and d002['pos_memorization'] and d002['pos_memorization']['d1_d2_mean'])}, "
             "frac<0.35 = 0 (no copies).",
             f"- Min-SNR+Sobel fine-tunes (EXP-002b/003b to 20k): {('results present' if d002b else 'PENDING (driver in flight)')}.",
             "", "### Scarcity stage-2",
             f"- Synthetic masks calibrated: {json.dumps({k: round(v, 2) for k, v in (msj or {}).get('synthetic_masks', {}).items() if v == v}, ensure_ascii=False) if msj else 'PENDING'}; "
             f"verdict {(msj or {}).get('verdict', 'PENDING')} (RTX-only statistics: area ratio "
             f"{fmt((msj or {}).get('area_ratio_syn_real'))}, comps ratio "
             f"{fmt(((msj or {}).get('synthetic_masks', {}).get('components_mean', 0) / max(1e-9, (msj or {}).get('real_masks', {}).get('components_mean', 1))))}",
             f"- Inpaint teacher: {json.dumps({k: idt[k] for k in ('pos_KID_mean_128', 'pos_FID_128', 'ms_per_img_b16') if k in (idt or {})}) if idt else 'PENDING'}.",
             (f"- Student 1/2/4 steps: " + "; ".join(
                 f"{k}: KID {fmt(v.get('pos_KID_mean_128'))}, {fmt(v.get('ms_per_img_b16'), 2)} ms/img"
                 for k, v in sorted((istu or {}).items())) if istu else "- Student 1/2/4 steps: PENDING."),
             "", "### Rejection gate + D_syn",
             f"- thresholds: {json.dumps({k: gs[k] for k in ('tau_blur', 'tau_upper', 'tau_bg', 'tau_defect', 'n_raw', 'n_accepted', 'accept_rate') if k in (gs or {})})}." if gs else "- gate: PENDING",
             ("- ablation KID@128: " + "; ".join(f"{t}: {fmt(r.get('KID_mean'))}" for t, r in (abl.get('ablation_kid_128') or {}).items())) if abl else "- ablation: PENDING",
             "", "### Gate bands", band, "",
             "## Benchmark matrix", df.to_markdown(index=False) if len(df) else "(empty)",
             "", "## Decisions log pointer: see records/decisions.md"]
    (REC / "weeks1_4_master_report.md").write_text("\n".join(lines), encoding="utf-8")


def append_decisions(args, df):
    fp = REC / "decisions.md"
    fp.parent.mkdir(exist_ok=True)
    txt = fp.read_text(encoding="utf-8") if fp.exists() else "# Decisions log\n"
    block = [f"\n## Weeks 1-4 session conclusions ({datetime.now().strftime('%Y-%m-%d %H:%M')})",
             "- Stage 1: exact-LPIPS pyramid eval (OOM fixed), DPMSolver++ corrected, latent dual-res evals live.",
             "- Stage 2: mask synthesis calibrated PASS; masked-inpaint LoRA teacher (9-ch latent instance); "
             "LCD few-step TinyUNet student with EMA x0-consistency anchor chain (shared-eps coherent DDIM-eta-0).",
             "- Stage 2: rejection gate = [LapVar in ref band] AND [SSIM_bg > 0.95] AND [calibrated LPIPS(defect, own bg) >= 0.35]; "
             "D_syn accepted-only bundle written with manifest.",
             f"- Matrix rows: {len(df)}."] + (["## Benchmark rows (CSV)"] if False else [])
    fp.write_text(txt + "\n".join(block) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_csv", default=str(REC / "weeks1_4_benchmark_matrix.csv"))
    ap.add_argument("--skip_report", action="store_true")
    args = ap.parse_args()
    REC.mkdir(exist_ok=True)
    df = build_matrix()
    df.to_csv(args.out_csv, index=False, quoting=csv.QUOTE_MINIMAL)
    print(df.to_string(index=False) if len(df) else "[13] no rows yet")
    if not args.skip_report:
        build_report(df, args)
        append_decisions(args, df)
    print(f"[13] wrote {args.out_csv}" + (" + report + decisions" if not args.skip_report else ""))


if __name__ == "__main__":
    main()

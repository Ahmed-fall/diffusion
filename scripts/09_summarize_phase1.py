"""Aggregate Phase 1 evaluation outputs into a report + acceptance gate check.

Scans experiments/EXP_*/**/eval_metrics.json (any EXP dir, any eval subdir,
pixel and latent alike), flattens every metric dict, and writes
records/phase1_report.md + records/phase1_metrics.csv. Gate checks are done
on the 128x128 KID metric (pos_kid_fid for pixel rows, pos_kid_fid_128 for
latent rows) against data/manifests/reference_bands.json.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def flatten(exp, eval_name, m):
    row = {"exp": exp, "eval_name": eval_name,
           "step": m.get("step"), "sampler": m.get("sampler"),
           "num_inference_steps": m.get("num_inference_steps")}
    for k, v in m.items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                row[f"{k}.{kk}"] = vv
        elif isinstance(v, (int, float, str, bool)) or v is None:
            row[k] = v
    # canonical apples-to-apples KID at 128
    kid128 = row.get("pos_kid_fid.KID_mean")
    if kid128 is None:
        kid128 = row.get("pos_kid_fid_128.KID_mean")
    row["KID_128"] = kid128
    fid128 = row.get("pos_kid_fid.FID")
    if fid128 is None:
        fid128 = row.get("pos_kid_fid_128.FID")
    row["FID_128"] = fid128
    ic = row.get("pos_ic_lpips_128.IC_LPIPS_mean", row.get("pos_ic_lpips.IC_LPIPS_mean"))
    row["IC_LPIPS"] = ic
    d12 = row.get("pos_memorization_128.d1_d2_mean", row.get("pos_memorization.d1_d2_mean"))
    row["d1_d2"] = d12
    mem = row.get("pos_memorization_128.flagged_memorized", row.get("pos_memorization.flagged_memorized"))
    row["memorized_frac"] = mem
    ms = row.get("latency.ms_per_img_batch16", row.get("latency.ms_per_img_b16_e2e"))
    row["ms_per_img"] = ms
    return row


def _collect(experiments_root):
    rows = []
    for mfile in sorted(Path(experiments_root).glob("EXP_*/*/eval_metrics.json")):
        try:
            m = json.load(open(mfile))
        except Exception as e:  # noqa: BLE001
            print(f"[warn] unreadable {mfile}: {e}")
            continue
        exp = mfile.parts[-3]
        rows.append(flatten(exp, mfile.parts[-2], m))
    for mfile in sorted(Path(experiments_root).glob("EXP_*/*/*/eval_metrics.json")):
        try:
            m = json.load(open(mfile))
        except Exception as e:  # noqa: BLE001
            print(f"[warn] unreadable {mfile}: {e}")
            continue
        exp = mfile.parts[-4]
        rows.append(flatten(exp, "/".join(mfile.parts[-3:-1]), m))
    return rows


def main(experiments_root, out_md, out_csv, reference_json):
    ref = {}
    if Path(reference_json).exists():
        ref = json.load(open(reference_json))
    floor = ref.get("KID_real_floor", {}).get("kid_mean")
    ceil = ref.get("KID_noise_ceil", {}).get("kid_mean")
    ceil_sig = ref.get("KID_noise_ceil", {}).get("kid_std")

    rows = _collect(experiments_root)
    if not rows:
        print("No eval_metrics.json found; nothing to summarize.")
        return

    keys = ["exp", "eval_name"] + sorted({k for r in rows for k in r} - {"exp", "eval_name"})
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})

    lines = ["# Phase 1 evaluation summary (all EXP dirs)", ""]
    lines.append(f"Reference: KID_real_floor={floor}, KID_noise_ceil={ceil} (+/-{ceil_sig})")
    lines.append("")
    lines.append("| exp | step | KID_128 | FID_128 | IC-LPIPS | d1/d2 | memorized | ms/img |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in sorted(rows, key=lambda r: (r["exp"], r["step"] if isinstance(r["step"], int) else 0)):
        kid = r.get("KID_128")
        lines.append("| {exp} | {step} | {kid} | {fid} | {ic} | {d12} | {mem} | {ms} |".format(
            exp=r["exp"], step=r.get("step"),
            kid=f"{kid:.5f}" if isinstance(kid, float) else "-",
            fid=f"{r['FID_128']:.2f}" if isinstance(r.get("FID_128"), float) else "-",
            ic=f"{r['IC_LPIPS']:.4f}" if isinstance(r.get("IC_LPIPS"), float) else "-",
            d12=f"{r['d1_d2']:.3f}" if isinstance(r.get("d1_d2"), float) else "-",
            mem=f"{r['memorized_frac']:.3f}" if isinstance(r.get("memorized_frac"), float) else "-",
            ms=f"{r['ms_per_img']:.1f}" if isinstance(r.get("ms_per_img"), float) else "-",
        ))
    lines.append("")

    # gate checks on 128-KID chains
    lines.append("## Phase 1G gate checks (128x128 KID)")
    chains = {}
    for r in rows:
        if isinstance(r.get("KID_128"), float) and isinstance(r.get("step"), int):
            chains.setdefault(r["exp"], []).append((r["step"], r["KID_128"]))
    for exp in sorted(chains):
        pts = sorted(chains[exp])
        first, last = pts[0][1], pts[-1][1]
        drop = (first - last) / first if first else float("nan")
        lines.append(f"- {exp}: KID {first:.5f} -> {last:.5f} (steps {pts[0][0]}->{pts[-1][0]}), "
                     f"drop {drop*100:.1f}% (target >=60%).")
    if ceil is not None and ceil_sig is not None:
        thr = ceil - 2 * ceil_sig
        best = min((r["KID_128"] for r in rows if isinstance(r.get("KID_128"), float)), default=None)
        if best is not None:
            lines.append(f"- Best 128-KID {best:.5f} below ceil-2sigma ({thr:.4f}): {best < thr}.")
    mems = [r.get("memorized_frac") for r in rows if isinstance(r.get("memorized_frac"), float)]
    if mems:
        lines.append(f"- Memorization: best flagged fraction {min(mems):.3f} (target <=0.05).")
    Path(out_md).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWrote {out_md} and {out_csv}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--experiments_root", default="experiments")
    p.add_argument("--out_md", default="records/phase1_report.md")
    p.add_argument("--out_csv", default="records/phase1_metrics.csv")
    p.add_argument("--reference_json", default="data/manifests/reference_bands.json")
    main(**vars(p.parse_args()))

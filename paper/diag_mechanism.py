"""EXPLORATORY diagnostic (not preregistered): are the cross-dataset gains real feature gains
or a binarisation-threshold artifact?

For each A-vs-B pair, target dataset, N <= 50 and backbone, compares the paired deltas of
  * f1_tol2  (thresholded at the CRACK500-val threshold; the preregistered H2 metric)
  * ap       (threshold-free average precision)
and adds a pooled endpoint = mean over the 5 external datasets.

If delta_f1 is large but delta_ap is ~0, the gain is mostly calibration (threshold transfer),
not better crack features.

    python -m paper.diag_mechanism --config configs/paper/full.yaml
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .common import load_config, work_dir
from .stats import hier_bootstrap, paired, ttest_1samp

TARGETS = ["cfd", "cracktree200", "ael", "gaps384", "deepcrack"]
PAIRS = [
    ("ours_strong", "ccicenc_strong"),
    ("ours_strong", "real_strong"),
    ("core_edge_strong", "ccicenc_strong"),
    ("core_edge_ccicenc_strong", "ccicenc_strong"),
    ("ours_relabel_strong", "ours_strong"),
    ("sd_relabel_strong", "ccicenc_strong"),
    ("iad_cpl_strong", "ccicenc_strong"),
    ("iad_cpl_strong", "core_edge_strong"),
]


def cell(df, a, b, n, model, metric, B=2000):
    if metric not in df.columns:
        return None
    m = paired(df, a, b, n, model, metric).dropna(subset=["delta"])
    if m.empty:
        return None
    by_rep = {r: g["delta"].to_numpy() for r, g in m.groupby("rep")}
    rep_means = [v.mean() for v in by_rep.values()]
    bs = hier_bootstrap(by_rep, B=B)
    return dict(delta=float(np.mean(rep_means)), lo=float(np.quantile(bs, 0.025)), hi=float(np.quantile(bs, 0.975)),
                p=ttest_1samp(rep_means), wins=f"{int((m.delta > 0).sum())}/{len(m)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--max_n", type=int, default=50)
    args = ap.parse_args()
    cfg = load_config(args.config)
    wd = work_dir(cfg)
    df = pd.read_csv(wd / "results.csv")
    for metric in ("f1_tol2", "ap"):
        cols = [f"{t}.{metric}" for t in TARGETS if f"{t}.{metric}" in df.columns]
        df[f"pooled.{metric}"] = df[cols].mean(axis=1) if cols else np.nan

    rows = []
    for a, b in PAIRS:
        if a not in set(df.arm) or b not in set(df.arm):
            continue
        for n in sorted(x for x in df.n.unique() if x <= args.max_n):
            for model in sorted(df.model.unique()):
                for tgt in TARGETS + ["pooled"]:
                    f1 = cell(df, a, b, n, model, f"{tgt}.f1_tol2")
                    apr = cell(df, a, b, n, model, f"{tgt}.ap")
                    if f1 is None:
                        continue
                    rows.append(dict(a=a, b=b, n=int(n), model=model, target=tgt,
                                     d_f1=f1["delta"], f1_ci=f"[{f1['lo']:+.3f},{f1['hi']:+.3f}]", p_f1=f1["p"],
                                     wins_f1=f1["wins"],
                                     d_ap=apr["delta"] if apr else np.nan,
                                     ap_ci=f"[{apr['lo']:+.3f},{apr['hi']:+.3f}]" if apr else "",
                                     p_ap=apr["p"] if apr else np.nan,
                                     wins_ap=apr["wins"] if apr else ""))
    res = pd.DataFrame(rows)
    out_dir = wd / "stats"
    out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_dir / "diag_mechanism.csv", index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 500)
    fmt = res.copy()
    for c in ("d_f1", "d_ap"):
        fmt[c] = fmt[c].map(lambda v: f"{v:+.4f}" if pd.notna(v) else "")
    for c in ("p_f1", "p_ap"):
        fmt[c] = fmt[c].map(lambda v: f"{v:.4f}" if pd.notna(v) else "")
    print("EXPLORATORY - not preregistered. Pooled = mean over the 5 external datasets.")
    print(fmt.to_string(index=False))
    print(f"\nwrote {out_dir / 'diag_mechanism.csv'}")


if __name__ == "__main__":
    main()

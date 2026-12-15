"""Phase 0/1: replicate CRACK500 label subsets and small validation sets.

Design (fixed in records/preregistration.md):
  * CRACK500 crops share source photos across the official splits (5 train/test,
    1 val/test). Training and validation images whose source photo appears in
    the test split are excluded, so no test photo is ever seen in training.
  * R replicates own disjoint sets of source photos. Inside a replicate the
    N-level subsets are nested prefixes (N=10 is inside N=25, ...), ordered
    round-robin across photos so small subsets cover many photos.
  * Each replicate has its own disjoint validation set (val_size images from
    the official val split, grouped by photo). The full official val split
    (minus test-shared photos) is kept for a sensitivity analysis only.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .common import CRACK500, crack500_parent, load_config, log, manifests_dir, write_json


def official_split(split: str) -> pd.DataFrame:
    imgs = sorted((CRACK500 / split / "images").glob("*.jpg"))
    rows = []
    for p in imgs:
        m = CRACK500 / split / "masks" / (p.stem + ".png")
        if not m.exists():
            raise FileNotFoundError(m)
        rows.append(dict(filepath=str(p.resolve()), mask_filepath=str(m.resolve()),
                         source="crack500", split=split, parent=crack500_parent(p)))
    return pd.DataFrame(rows)


def round_robin_order(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Shuffle photos and crops, then interleave photos so prefixes span many photos."""
    groups = [g.sample(frac=1.0, random_state=int(rng.integers(1 << 31))).index.tolist()
              for _, g in df.groupby("parent")]
    order = rng.permutation(len(groups))
    groups = [groups[i] for i in order]
    out = []
    depth = 0
    while any(depth < len(g) for g in groups):
        for g in groups:
            if depth < len(g):
                out.append(g[depth])
        depth += 1
    return df.loc[out].reset_index(drop=True)


def assign_parents(df: pd.DataFrame, n_rep: int, need: int, rng: np.random.Generator) -> list[pd.DataFrame]:
    """Greedy: give each replicate whole photos until it holds >= need images."""
    parents = df["parent"].unique().tolist()
    rng.shuffle(parents)
    sizes = df.groupby("parent").size().to_dict()
    buckets = [[] for _ in range(n_rep)]
    counts = [0] * n_rep
    for par in parents:
        if min(counts) >= need:
            break
        k = int(np.argmin(counts))
        buckets[k].append(par)
        counts[k] += sizes[par]
    if min(counts) < need:
        raise ValueError(f"not enough photos: replicate sizes {counts}, need {need}")
    return [df[df["parent"].isin(set(b))] for b in buckets]


def build(cfg: dict) -> dict:
    sp = cfg["splits"]
    n_rep, levels, val_size = int(sp["replicates"]), sorted(int(n) for n in sp["n_levels"]), int(sp["val_size"])
    rng = np.random.default_rng(int(sp.get("seed", 2026)))
    out = manifests_dir(cfg)

    train, val, test = official_split("train"), official_split("val"), official_split("test")
    test_par = set(test["parent"])
    train_ok = train[~train["parent"].isin(test_par)]
    val_ok = val[~val["parent"].isin(test_par)]
    excluded = dict(train=int(len(train) - len(train_ok)), val=int(len(val) - len(val_ok)),
                    train_parents=sorted(set(train["parent"]) & test_par),
                    val_parents=sorted(set(val["parent"]) & test_par))
    log(f"[splits] excluded test-shared photos: train {excluded['train']} imgs, val {excluded['val']} imgs")

    test.to_csv(out / "test.csv", index=False)
    val_ok.to_csv(out / "val_full.csv", index=False)

    # train_pool_min (confirmation config) spreads all usable photos over the replicates instead of
    # stopping at max(levels), so small-N subsets still cover many photos when R is large.
    reps_train = assign_parents(train_ok, n_rep, max(max(levels), int(sp.get("train_pool_min", 0))), rng)
    reps_val = assign_parents(val_ok, n_rep, val_size, rng)
    used_val_par = set().union(*(set(rv["parent"]) for rv in reps_val))
    val_holdout = val_ok[~val_ok["parent"].isin(used_val_par)].reset_index(drop=True)
    if len(val_holdout):
        val_holdout.to_csv(out / "val_holdout.csv", index=False)
    summary = dict(replicates=n_rep, n_levels=levels, val_size=val_size,
                   val_holdout=int(len(val_holdout)),
                   val_holdout_photos=int(val_holdout["parent"].nunique()) if len(val_holdout) else 0,
                   excluded=excluded, reps={})
    for r in range(n_rep):
        rd = out / f"rep{r}"
        rd.mkdir(parents=True, exist_ok=True)
        ordered = round_robin_order(reps_train[r], rng)
        for n in levels:
            sub = ordered.iloc[:n]
            sub.to_csv(rd / f"train_N{n}.csv", index=False)
        v = round_robin_order(reps_val[r], rng).iloc[:val_size]
        v.to_csv(rd / "val.csv", index=False)
        summary["reps"][r] = dict(
            train_pool=int(len(ordered)), train_photos=int(ordered["parent"].nunique()),
            photos_per_level={n: int(ordered.iloc[:n]["parent"].nunique()) for n in levels},
            val=int(len(v)), val_photos=int(v["parent"].nunique()))
    write_json(out / "splits_summary.json", summary)
    log(f"[splits] wrote {n_rep} replicates x N{levels} + val{val_size} to {out}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    build(load_config(ap.parse_args().config))


if __name__ == "__main__":
    main()

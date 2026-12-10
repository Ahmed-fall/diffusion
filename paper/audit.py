"""Phase 0 leakage audit for the replicate splits and every background pool.

Replaces the old check in scripts/28_downstream_shootout.py, which compared the
paths of *renamed* background crops (bg_c5_XXX.png) against test paths and so
could never fail. Here every background crop is traced to its source image via
the ``source_image`` column, and images are compared by path, MD5 and source photo.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .common import (CCIC_VAL_LOCKED, ROOT, crack500_parent, load_config, log, manifests_dir, md5_file,
                     read_manifest_csv, work_dir, write_json)
from .grid import n_levels, reps


def run(cfg: dict, strict: bool = True) -> dict:
    md = manifests_dir(cfg)
    checks = []

    def check(name, ok, detail=""):
        checks.append(dict(name=name, passed=bool(ok), detail=detail))

    test = pd.read_csv(md / "test.csv")
    test_paths = set(test["filepath"])
    test_par = set(test["parent"])
    test_md5 = {md5_file(p) for p in test_paths}
    levels = n_levels(cfg)
    train_by_rep, val_by_rep = {}, {}
    for r in reps(cfg):
        subs = {n: pd.read_csv(md / f"rep{r}" / f"train_N{n}.csv") for n in levels}
        big = subs[max(levels)]
        train_by_rep[r] = big
        val_by_rep[r] = pd.read_csv(md / f"rep{r}" / "val.csv")
        check(f"rep{r}_train_vs_test_path", not (set(big["filepath"]) & test_paths))
        check(f"rep{r}_train_vs_test_photo", not (set(big["parent"]) & test_par))
        md5s = {md5_file(p) for p in big["filepath"]}
        check(f"rep{r}_train_vs_test_md5", not (md5s & test_md5))
        check(f"rep{r}_val_vs_test_photo", not (set(val_by_rep[r]["parent"]) & test_par))
        for a, b in zip(levels, levels[1:]):
            check(f"rep{r}_N{a}_nested_in_N{b}", set(subs[a]["filepath"]) <= set(subs[b]["filepath"]))
        for n in levels:
            check(f"rep{r}_N{n}_size", len(subs[n]) == n, f"{len(subs[n])}")
    all_val = set().union(*[set(v["filepath"]) for v in val_by_rep.values()])
    for r in reps(cfg):
        check(f"rep{r}_train_vs_any_val", not (set(train_by_rep[r]["filepath"]) & all_val))
        for q in reps(cfg):
            if q > r:
                check(f"rep{r}_vs_rep{q}_train_photos_disjoint",
                      not (set(train_by_rep[r]["parent"]) & set(train_by_rep[q]["parent"])))
                check(f"rep{r}_vs_rep{q}_val_disjoint",
                      not (set(val_by_rep[r]["filepath"]) & set(val_by_rep[q]["filepath"])))

    val_holdout_fp = md / "val_holdout.csv"
    if val_holdout_fp.exists():
        vh = pd.read_csv(val_holdout_fp)
        vh_par = set(vh["parent"])
        check("val_holdout_vs_test_photo", not (vh_par & test_par))
        all_val_par = set().union(*[set(v["parent"]) for v in val_by_rep.values()])
        check("val_holdout_vs_rep_val_photo", not (vh_par & all_val_par))
        all_tr_par = set().union(*[set(t["parent"]) for t in train_by_rep.values()])
        check("val_holdout_vs_train_photo", not (vh_par & all_tr_par))

    # Background pools: every CRACK500 crop must come from that run's own N training images.
    ccic_val = set(str(Path(p).resolve()) for p in read_manifest_csv(CCIC_VAL_LOCKED)["filepath"])
    n_bg_checked = 0
    for bg_csv in sorted((work_dir(cfg) / "gen").glob("*/rep*_N*/bg.csv")):
        run_name = bg_csv.parent.name
        r, n = int(run_name.split("_")[0][3:]), int(run_name.split("_N")[1])
        own = set(pd.read_csv(md / f"rep{r}" / f"train_N{n}.csv")["filepath"])
        bg = pd.read_csv(bg_csv)
        c5 = bg[bg["source"] == "crack500_nocrack"]
        tag = f"{bg_csv.parent.parent.name}/{run_name}"
        check(f"bg[{tag}]_crack500_sources_in_own_train", set(c5["source_image"]) <= own,
              f"{len(set(c5['source_image']) - own)} foreign sources")
        check(f"bg[{tag}]_no_test_photo", not ({crack500_parent(p) for p in c5["source_image"]} & test_par))
        ccic = bg[bg["source"] == "ccic_negative"]
        check(f"bg[{tag}]_ccic_not_in_ccic_val", not (set(ccic["filepath"]) & ccic_val))
        n_bg_checked += 1

    legacy = ROOT / "data/manifests/subset_crack500_scarcity_50.csv"
    legacy_note = None
    if legacy.exists():
        lg = read_manifest_csv(legacy)
        k = sum(crack500_parent(p) in test_par for p in lg["filepath"])
        legacy_note = (f"legacy 50-image subset (pre-paper results) has {k}/{len(lg)} images from photos "
                       f"that also appear in the CRACK500 test split")
    out = dict(passed=all(c["passed"] for c in checks), n_checks=len(checks), n_bg_pools=n_bg_checked,
               failed=[c for c in checks if not c["passed"]], checks=checks, legacy_note=legacy_note)
    write_json(work_dir(cfg) / "audit.json", out)
    log(f"[audit] {len(checks)} checks, {n_bg_checked} background pools: "
        f"{'PASS' if out['passed'] else 'FAIL ' + str([c['name'] for c in out['failed']])}")
    if legacy_note:
        log(f"[audit] note: {legacy_note}")
    if strict and not out["passed"]:
        raise SystemExit("leakage audit failed; see audit.json")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    run(load_config(ap.parse_args().config))


if __name__ == "__main__":
    main()

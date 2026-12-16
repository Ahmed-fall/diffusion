"""Sealed confirmatory run of VM-UDA under records/freeze.json (one shot; reported in full whatever happens).

The run reuses the development code paths unchanged (paper.vm_uda_eval prepare/worker, the same harvester,
pool builders and trainers). The only additions are the sealed-target loader (scene-grouped split, Stone331
surface ROI) and the confirmatory scorer seg.scores_sealed (ROI, ap_tol2).

Stages:
    link_shared  reuse the development CCIC encoders (identical recipe; CCIC is not CRACK500 data)
    check        verify the freeze is committed and the code tree is clean (also run by `run`)
    run          prepare + train every frozen job on the sealed targets, then `report`
    report       fixed-sequence primary test + secondary tables -> <work_dir>/confirm/report_confirmatory.md
    seedvar      DEVELOPMENT data only: variance components (replicate vs seed) of the primary deltas, and
                 projected power for R replicates x S seeds. Run with configs/paper/iad.yaml.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from . import heldout, stats, vm_uda_eval
from .common import ROOT, load_config, log, read_json, work_dir, write_json
from .run import _run_parallel


def confirm_root(cfg: dict) -> Path:
    p = work_dir(cfg) / "confirm"
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_freeze() -> dict:
    if not heldout.FREEZE.exists():
        raise PermissionError("records/freeze.json missing: the protocol is not frozen")
    return read_json(heldout.FREEZE)


# ------------------------------------------------------------------ guards
def _git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def check_frozen() -> dict:
    """The freeze must be a commit, and the code that runs must be exactly that commit (or a descendant
    that does not touch the protocol)."""
    rel = str(heldout.FREEZE.relative_to(ROOT))
    if not _git("ls-files", rel):
        raise PermissionError(f"{rel} is not committed: commit the freeze before unsealing")
    dirty = _git("status", "--porcelain", "--", "paper", "configs", "records/freeze.json", "records/preregistration.md")
    if dirty:
        raise PermissionError(f"uncommitted changes in protocol files:\n{dirty}")
    freeze_commit = _git("log", "-1", "--format=%H", "--", rel)
    head = _git("rev-parse", "HEAD")
    changed = _git("diff", "--name-only", freeze_commit, head, "--", "paper", "configs", rel)
    if changed:
        raise PermissionError(f"protocol files changed after the freeze commit {freeze_commit[:10]}:\n{changed}")
    return dict(freeze_commit=freeze_commit, head=head)


# --------------------------------------------------------------- link_shared
def link_shared(cfg: dict, dev_work_dir: str = "experiments/paper"):
    src = (ROOT / dev_work_dir / "ccic_pretrain").resolve()
    dst = work_dir(cfg) / "ccic_pretrain"
    if dst.exists():
        log(f"[confirm] {dst} already present")
        return
    if not src.exists():
        raise FileNotFoundError(f"{src} missing: run `python -m paper.run ccic --config {cfg['_path']}` instead")
    dst.symlink_to(src, target_is_directory=True)
    log(f"[confirm] linked {dst} -> {src}")


# ----------------------------------------------------------------------- run
def stage_run(cfg: dict, workers: int):
    fz = load_freeze()
    guard = check_frozen()
    g = fz["grid"]
    reps = list(range(int(g["replicates"])))
    if len(reps) != int(cfg["splits"]["replicates"]):
        raise RuntimeError("freeze.json and the config disagree on the number of replicates")
    croot = confirm_root(cfg)
    write_json(croot / "run_started.json", dict(started=time.ctime(), **guard))
    t0 = time.time()
    vm_uda_eval.stage_prepare(cfg, reps, int(g["n"]), fz["targets"], n_pool=int(g["n_pool"]),
                              sigma_d=float(g["sigma_d"]))
    root = vm_uda_eval.vm_root(cfg)
    jobs = vm_uda_eval.build_jobs(cfg, reps, int(g["n"]), [int(s) for s in g["seeds"]], list(g["models"]),
                                  fz["targets"], arms=fz["arms"]["source"] + fz["arms"]["target"])
    jobs_fp = root / "jobs.jsonl"
    with open(jobs_fp, "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    todo = [j for j in jobs if not vm_uda_eval.job_result_fp(root, j).exists()]
    k = max(1, min(int(workers), len(todo) or 1))
    log(f"[confirm] {len(jobs)} jobs, {len(todo)} to run on {k} workers")
    if todo:
        cmds = [[sys.executable, "-m", "paper.vm_uda_eval", "worker", "--config", cfg["_path"],
                 "--jobs", str(jobs_fp), "--worker", str(i), "--n_workers", str(k)] for i in range(k)]
        _run_parallel(cmds, k, root / "logs",
                      progress=lambda: sum(vm_uda_eval.job_result_fp(root, j).exists() for j in jobs),
                      total=len(jobs), cfg_env={"PAPER_EVAL_BATCH": cfg["seg"].get("eval_batch", 64)})
    write_json(croot / "run_finished.json", dict(finished=time.ctime(), minutes=round((time.time() - t0) / 60, 1),
                                                 n_jobs=len(jobs), **guard))
    stage_report(cfg)


# -------------------------------------------------------------------- report
def load_long(results_dir: Path, targets: list[str], metrics: list[str]) -> pd.DataFrame:
    rows = []
    for fp in sorted(results_dir.glob("*/*.json")):
        r = read_json(fp)
        m = r["meta"]
        for ds, sc in r["test"].items():
            if ds not in targets:
                continue
            rows.append(dict(arm=m["arm"], rep=int(m["rep"]), model=m["model"], seed=int(m["seed"]), target=ds,
                             **{k: (float(sc[k]) if sc.get(k) is not None else np.nan) for k in metrics}))
    return pd.DataFrame(rows)


def per_run_pooled(lg: pd.DataFrame, targets: list[str], metric: str) -> pd.DataFrame:
    """One value per (arm, rep, model, seed): mean over targets; NaN unless every target is present."""
    w = lg.pivot_table(index=["arm", "rep", "model", "seed"], columns="target", values=metric)
    for t in targets:
        if t not in w.columns:
            w[t] = np.nan
    return w[targets].mean(axis=1, skipna=False).rename(metric).reset_index()


def replicate_deltas(pr: pd.DataFrame, a: str, b: str, metric: str, models: list[str] | None = None) -> pd.Series:
    """Paired by (rep, model, seed); averaged over seeds and the listed models inside each replicate."""
    x = pr[pr.arm == a].merge(pr[pr.arm == b], on=["rep", "model", "seed"], suffixes=("_a", "_b"))
    if models is not None:
        x = x[x.model.isin(models)]
    x["d"] = x[f"{metric}_a"] - x[f"{metric}_b"]
    if x["d"].isna().any():
        raise RuntimeError(f"{a} vs {b}: incomplete runs (a target or seed is missing)")
    return x.groupby("rep")["d"].mean()


def fixed_sequence(tiers: list[dict], pr_f1: pd.DataFrame, pr_guard: pd.DataFrame, fz: dict) -> list[dict]:
    pp = fz["primary"]
    alpha, n_reps = float(pp["alpha"]), int(fz["grid"]["replicates"])
    out, open_gate = [], True
    for t in tiers:
        d = replicate_deltas(pr_f1, pp["arm"], t["vs"], "f1_tol2", pp["models"])
        dg = replicate_deltas(pr_guard, pp["arm"], t["vs"], pp["guard"]["metric"], pp["models"])
        if len(d) != n_reps:
            raise RuntimeError(f"{t['name']}: {len(d)} replicates, expected {n_reps}")
        p = stats.ttest_1samp(d.values)
        se = d.std(ddof=1) / np.sqrt(len(d))
        ci = d.mean() + np.array([-1, 1]) * sps.t.ppf(0.975, len(d) - 1) * se
        guard_ok = bool(dg.mean() >= float(pp["guard"]["min_delta"]))
        sig = bool(p < alpha and d.mean() > 0)
        passed = open_gate and sig and guard_ok
        out.append(dict(tier=t["name"], vs=t["vs"], delta_f1=d.mean(), ci_lo=ci[0], ci_hi=ci[1], p=p,
                        wins=f"{int((d > 0).sum())}/{len(d)}", delta_guard=dg.mean(), guard_ok=guard_ok,
                        tested=open_gate, confirmed=passed))
        open_gate = passed
    return out


def stage_report(cfg: dict, B: int = 10000) -> Path:
    fz = load_freeze()
    targets = list(fz["targets"])
    root = vm_uda_eval.vm_root(cfg)
    lg = load_long(root / "results", targets, ["f1_tol2", "ap_tol2", "ap_full", "ods_f1_tol2", "dice"])
    croot = confirm_root(cfg)
    if lg.empty:
        log("[confirm] no results yet")
        return croot
    lg.to_csv(croot / "results_long.csv", index=False)
    pr = {m: per_run_pooled(lg, targets, m) for m in ("f1_tol2", "ap_tol2", "ap_full", "ods_f1_tol2")}
    prim = fixed_sequence(fz["primary"]["tiers"], pr["f1_tol2"], pr[fz["primary"]["guard"]["metric"]], fz)
    pd.DataFrame(prim).to_csv(croot / "primary.csv", index=False)

    lines = ["# Sealed confirmatory run (records/freeze.json)", "",
             f"Primary arm `{fz['primary']['arm']}`; endpoint pooled F1@tol2 over {', '.join(targets)}; "
             f"replicate = unit (R={fz['grid']['replicates']}, both backbones averaged inside each replicate); "
             f"fixed-sequence testing at alpha={fz['primary']['alpha']}; a tier counts only if every earlier "
             f"tier was confirmed and pooled {fz['primary']['guard']['metric']} did not drop "
             f"(delta >= {fz['primary']['guard']['min_delta']}).", "",
             "## Primary (confirmatory)", "",
             "| tier | vs | delta F1@tol2 | 95% CI | p | wins (reps) | delta guard | guard | tested | CONFIRMED |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in prim:
        lines.append(f"| {r['tier']} | {r['vs']} | {r['delta_f1']:+.4f} | [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] | "
                     f"{r['p']:.4f} | {r['wins']} | {r['delta_guard']:+.4f} | {'ok' if r['guard_ok'] else 'FAIL'} | "
                     f"{'yes' if r['tested'] else 'no (gate closed)'} | {'**yes**' if r['confirmed'] else 'no'} |")

    # Secondary: descriptive, no multiplicity claim
    lines += ["", "## Secondary (descriptive; not part of the confirmatory claim)", "",
              "| A | B | target | model | metric | delta | 95% CI (hier. bootstrap) | p | wins (reps) |",
              "|---|---|---|---|---|---|---|---|---|"]
    sec_rows = []
    lgp = lg.copy()
    for m in ("f1_tol2", "ap_tol2", "ap_full", "ods_f1_tol2"):
        pooled = pr[m].assign(target="pooled")
        lgp_m = pd.concat([lgp[["arm", "rep", "model", "seed", "target", m]], pooled], ignore_index=True)
        for a, b in fz["secondary_pairs"]:
            for tgt in targets + ["pooled"]:
                for model in fz["grid"]["models"]:
                    sa = lgp_m[(lgp_m.arm == a) & (lgp_m.model == model) & (lgp_m.target == tgt)]
                    sb = lgp_m[(lgp_m.arm == b) & (lgp_m.model == model) & (lgp_m.target == tgt)]
                    x = sa.merge(sb, on=["rep", "seed"], suffixes=("_a", "_b"))
                    if x.empty:
                        continue
                    x["d"] = x[f"{m}_a"] - x[f"{m}_b"]
                    by = {int(r): g["d"].dropna().values for r, g in x.groupby("rep")}
                    by = {r: v for r, v in by.items() if len(v)}
                    if len(by) < 2:
                        continue
                    rm = np.array([v.mean() for v in by.values()])
                    bs = stats.hier_bootstrap(by, B=B, seed=0)
                    row = dict(a=a, b=b, target=tgt, model=model, metric=m, delta=rm.mean(),
                               lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), p=stats.ttest_1samp(rm),
                               wins=f"{int((rm > 0).sum())}/{len(rm)}")
                    sec_rows.append(row)
                    lines.append(f"| {a} | {b} | {tgt} | {model} | {m} | {row['delta']:+.4f} | "
                                 f"[{row['lo']:+.4f}, {row['hi']:+.4f}] | {row['p']:.4f} | {row['wins']} |")
    pd.DataFrame(sec_rows).to_csv(croot / "secondary.csv", index=False)

    # Arm means
    lines += ["", "## Pooled means by arm (mean over replicates x seeds)", "",
              "| arm | model | F1@tol2 | AP_tol2 | AP_full | ODS-F1 (oracle) |", "|---|---|---|---|---|---|"]
    mm = pr["f1_tol2"]
    for m in ("ap_tol2", "ap_full", "ods_f1_tol2"):
        mm = mm.merge(pr[m], on=["arm", "rep", "model", "seed"])
    for (arm, model), g in mm.groupby(["arm", "model"]):
        if g["f1_tol2"].isna().all():
            continue
        lines.append(f"| {arm} | {model} | {g.f1_tol2.mean():.4f} | {g.ap_tol2.mean():.4f} | "
                     f"{g.ap_full.mean():.4f} | {g.ods_f1_tol2.mean():.4f} |")

    # Source CRACK500 retention (descriptive: verifies zero catastrophic forgetting)
    c5_rows = []
    for fp in sorted((root / "results").glob("*/*.json")):
        r = read_json(fp)
        m = r["meta"]
        sc = r["test"].get("crack500_test")
        if sc is not None:
            c5_rows.append(dict(arm=m["arm"], target=m["target"], rep=int(m["rep"]),
                                model=m["model"], seed=int(m["seed"]), c5_dice=float(sc["dice"])))
    if c5_rows:
        c5df = pd.DataFrame(c5_rows)
        lines += ["", "## Source retention (CRACK500 test Dice; mean over replicates x seeds)", "",
                  "| arm | target | model | CRACK500 Dice | n |", "|---|---|---|---|---|"]
        for (arm, tgt, model), g in c5df.groupby(["arm", "target", "model"]):
            lines.append(f"| {arm} | {tgt} | {model} | {g.c5_dice.mean():.4f} | {len(g)} |")

    audit = root / "veto_audit.csv"
    if audit.exists():
        lines += ["", f"Veto audit (post-hoc, target GT never used in training): `{audit}`"]
    fp = croot / "report_confirmatory.md"
    fp.write_text("\n".join(lines) + "\n")
    log(f"[confirm] wrote {fp}")
    return fp


# ------------------------------------------------------------------- seedvar
def stage_seedvar(cfg: dict, reps_total: tuple[int, ...] = (5, 8, 10, 12, 15), seeds_opts=(3, 5)):
    """Development data only. For pooled F1@tol2 deltas of the primary arm vs each primary comparator,
    split the variance of a replicate mean (both backbones averaged) into replicate and seed parts and
    project power of the fixed-sequence t-test (alpha 0.05, two-sided) for R replicates x S seeds."""
    targets = vm_uda_eval.DEFAULT_TARGETS
    lg = load_long(vm_uda_eval.vm_root(cfg) / "results", targets, ["f1_tol2"])
    pr = per_run_pooled(lg, targets, "f1_tol2")
    lines = ["# Seed-vs-replicate variance (development VM-UDA results, reps 0-4)", "",
             "| vs | delta | sd(rep means) | var_rep | var_seed (per run, both models avg) | "
             + " | ".join(f"power R={r},S={s}" for s in seeds_opts for r in reps_total) + " |",
             "|---|---|---|---|---|" + "---|" * (len(reps_total) * len(seeds_opts))]
    for b in ["target_vm_cutpaste", "source_core_edge_ccicenc", "target_pseudo_conf"]:
        x = pr[pr.arm == "target_vm_core_edge"].merge(pr[pr.arm == b], on=["rep", "model", "seed"],
                                                       suffixes=("_a", "_b"))
        if x.empty:
            continue
        x["d"] = x["f1_tol2_a"] - x["f1_tol2_b"]
        per_seed = x.groupby(["rep", "seed"])["d"].mean().reset_index()   # backbones averaged
        S0 = per_seed.groupby("rep").size().min()
        rep_means = per_seed.groupby("rep")["d"].mean()
        within = per_seed.groupby("rep")["d"].var(ddof=1).mean()          # seed variance
        var_rep = max(rep_means.var(ddof=1) - within / S0, 0.0)
        cells = []
        for s in seeds_opts:
            for r in reps_total:
                sd = np.sqrt(var_rep + within / s)
                nc = rep_means.mean() / sd * np.sqrt(r)
                crit = sps.t.ppf(0.975, r - 1)
                cells.append(f"{1 - sps.nct.cdf(crit, r - 1, nc) + sps.nct.cdf(-crit, r - 1, nc):.2f}")
        lines.append(f"| {b} | {rep_means.mean():+.4f} | {rep_means.std(ddof=1):.4f} | {var_rep:.2e} | "
                     f"{within:.2e} | " + " | ".join(cells) + " |")
    lines += ["", "Power is a projection from 5 replicates (the variance estimates are themselves uncertain), "
              "on the development targets, for one tier on its own."]
    fp = vm_uda_eval.vm_root(cfg) / "seedvar.md"
    fp.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return fp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["link_shared", "check", "run", "report", "seedvar"])
    ap.add_argument("--config", default="configs/paper/confirm.yaml")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.stage == "link_shared":
        link_shared(cfg)
    elif a.stage == "check":
        print(json.dumps(check_frozen(), indent=1))
    elif a.stage == "run":
        stage_run(cfg, a.workers)
    elif a.stage == "report":
        stage_report(cfg)
    elif a.stage == "seedvar":
        stage_seedvar(cfg)


if __name__ == "__main__":
    main()

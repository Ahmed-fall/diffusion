"""Preregistered analysis (records/preregistration.md, section 5).

For a comparison A vs B in one cell (N, model, metric):
  * runs are paired by (replicate, seed); delta = A - B
  * primary test: one-sample t-test on the R replicate-mean deltas (df = R-1).
    The replicate (label subset + its retrained generator) is the unit of
    replication, so seeds are averaged inside a replicate first.
  * 95% CI: hierarchical bootstrap (resample replicates, then seeds within each)
  * Holm correction across every cell of the comparison's family in the phase
  * equivalence comparisons: TOST on replicate means with margin +/- m
  * "best_control": for each (N, model), the control arm with the highest mean
    *validation* Dice (never test), chosen before looking at test results
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy import stats as sps

from .common import load_config, log, work_dir, write_json


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for k, i in enumerate(order):
        running = max(running, min(1.0, (m - k) * p[i]))
        adj[i] = running
    return adj


def hier_bootstrap(deltas_by_rep: dict, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    reps = list(deltas_by_rep)
    arrs = [np.asarray(deltas_by_rep[r], float) for r in reps]
    out = np.empty(B)
    for b in range(B):
        pick = rng.integers(len(arrs), size=len(arrs))
        out[b] = np.mean([arrs[i][rng.integers(len(arrs[i]), size=len(arrs[i]))].mean() for i in pick])
    return out


def ttest_1samp(x, popmean=0.0, alternative="two-sided"):
    x = np.asarray(x, float)
    if len(x) < 2 or np.allclose(x, x[0]):
        return float("nan")
    return float(sps.ttest_1samp(x, popmean, alternative=alternative).pvalue)


def paired(df, a, b, n, model, metric):
    cols = ["rep", "seed", metric]
    da = df[(df.arm == a) & (df.n == n) & (df.model == model)][cols]
    db = df[(df.arm == b) & (df.n == n) & (df.model == model)][cols]
    m = da.merge(db, on=["rep", "seed"], suffixes=("_a", "_b"))
    m["delta"] = m[f"{metric}_a"] - m[f"{metric}_b"]
    return m


def best_control(df, controls, n, model):
    sub = df[(df.n == n) & (df.model == model) & (df.arm.isin(controls))]
    if sub.empty:
        return None
    return sub.groupby("arm")["val_dice"].mean().idxmax()


def compare(df, comp: dict, B: int, default_metric: str = "crack500_test.dice") -> list[dict]:
    rows = []
    metric = comp.get("metric", default_metric)
    if metric not in df.columns:
        return rows
    ns = comp.get("n_levels") or sorted(df[df.arm == comp["a"]].n.unique())
    if isinstance(ns, str):  # symbolic, resolved against what actually ran
        ns = sorted(df[df.arm == comp["a"]].n.unique())
    models = comp.get("models") or sorted(df.model.unique())
    for n in ns:
        for model in models:
            b = comp["b"]
            if b == "best_control":
                b = best_control(df, comp["controls"], n, model)
                if b is None:
                    continue
            m = paired(df, comp["a"], b, n, model, metric).dropna(subset=["delta"])
            if m.empty:
                continue
            by_rep = {r: g["delta"].to_numpy() for r, g in m.groupby("rep")}
            rep_means = np.array([v.mean() for v in by_rep.values()])
            boot = hier_bootstrap(by_rep, B=B)
            row = dict(comparison=comp["name"], family=comp.get("family", "secondary"),
                       type=comp.get("type", "superiority"), a=comp["a"], b=b, n=int(n), model=model,
                       metric=metric, n_reps=len(by_rep), n_pairs=len(m),
                       mean_a=float(m[f"{metric}_a"].mean()), mean_b=float(m[f"{metric}_b"].mean()),
                       delta=float(m["delta"].mean()), ci_lo=float(np.percentile(boot, 2.5)),
                       ci_hi=float(np.percentile(boot, 97.5)), p=ttest_1samp(rep_means),
                       wins=int((m["delta"] > 0).sum()))
            if row["type"] == "equivalence":
                mg = float(comp["margin"])
                p_lo = ttest_1samp(rep_means, -mg, "greater")
                p_hi = ttest_1samp(rep_means, mg, "less")
                row.update(margin=mg, p_tost=float(max(p_lo, p_hi)),
                           ci90_lo=float(np.percentile(boot, 5)), ci90_hi=float(np.percentile(boot, 95)))
            rows.append(row)
    return rows


def descriptive(df, metric="crack500_test.dice"):
    g = df.groupby(["arm", "n", "model"])
    out = g[metric].agg(["mean", "std", "count"]).reset_index()
    out["val_dice_mean"] = g["val_dice"].mean().values
    return out


def report(cfg: dict, phase: str) -> dict:
    wd = work_dir(cfg)
    fp = wd / "results.csv"
    if not fp.exists():
        log("[stats] no results.csv yet")
        return {}
    df = pd.read_csv(fp)
    pcfg = cfg["phases"][str(phase)]
    arms = [a["arm"] for a in pcfg["arms"]]
    df_p = df[df.arm.isin(set(arms) | {c for comp in pcfg.get("comparisons", []) for c in comp.get("controls", [])}
                          | {comp["b"] for comp in pcfg.get("comparisons", [])})]
    B = int(cfg.get("stats", {}).get("bootstrap", 10000))
    rows = []
    levels = [int(n) for n in cfg["splits"]["n_levels"]]
    pn = int(cfg["splits"]["primary_n"])
    sym = {"all": levels, "primary": [pn], "low": [n for n in levels if n <= pn]}
    primary_eval = cfg.get("seg", {}).get("primary_eval", "crack500_test")
    primary_metric = f"{primary_eval}.dice"
    for comp in pcfg.get("comparisons", []):
        comp = dict(comp)
        if isinstance(comp.get("n_levels"), str):
            comp["n_levels"] = sym[comp["n_levels"]]
        rows.extend(compare(df, comp, B, default_metric=primary_metric))
    res = pd.DataFrame(rows)
    if not res.empty:
        res["p_holm"] = np.nan
        for fam, idx in res.groupby("family").groups.items():
            ok = res.loc[idx, "p"].notna()
            if ok.any():
                res.loc[ok[ok].index, "p_holm"] = holm(res.loc[ok[ok].index, "p"])
    out_dir = wd / "stats"
    out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_dir / f"comparisons_phase{phase}.csv", index=False)
    desc = descriptive(df_p, metric=primary_metric) if (not df_p.empty and primary_metric in df_p.columns) else pd.DataFrame()
    desc.to_csv(out_dir / f"descriptive_phase{phase}.csv", index=False)
    gate = evaluate_gate(cfg, phase, res)
    write_json(out_dir / f"gate_phase{phase}.json", gate)
    write_markdown(out_dir / f"report_phase{phase}.md", phase, res, desc, gate)
    log(f"[stats] phase {phase}: {len(res)} comparison cells -> {out_dir / f'report_phase{phase}.md'}")
    if gate:
        log(f"[stats] gate {gate.get('gate')}: {gate.get('verdict')}")
    return gate


def evaluate_gate(cfg, phase, res: pd.DataFrame) -> dict:
    g = cfg["phases"][str(phase)].get("gate")
    if not g or res.empty:
        return {}
    from fnmatch import fnmatch
    sub = res[res.comparison.apply(lambda c: any(fnmatch(c, pat) for pat in g["comparisons"]))]
    thr, alpha = float(g.get("min_delta", 0.01)), float(g.get("alpha", 0.05))
    primary_eval = cfg.get("seg", {}).get("primary_eval", "crack500_test")
    if g.get("max_n"):
        sub = sub[(sub.n <= int(g["max_n"])) | (~sub.metric.str.startswith(primary_eval))]
    hits = sub[(sub.delta >= thr) & (sub.p_holm < alpha)]
    return dict(gate=g["name"], rule=f"delta >= {thr} with Holm p < {alpha} in any of {g['comparisons']}"
                + (f" (CRACK500 cells with N <= {g['max_n']})" if g.get("max_n") else ""),
                verdict="PASS" if len(hits) else "NOT MET",
                passing_cells=hits[["comparison", "b", "n", "model", "metric", "delta", "p_holm"]].to_dict("records"))


def write_markdown(fp, phase, res, desc, gate):
    lines = [f"# Phase {phase} statistics", ""]
    if gate:
        lines += [f"**Gate {gate['gate']}: {gate['verdict']}**", "", f"Rule: {gate['rule']}", ""]
    if not res.empty:
        lines += ["## Comparisons", "",
                  "| comparison | A | B | N | model | metric | delta | 95% CI | p | p (Holm) | wins |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in res.itertuples():
            lines.append(f"| {r.comparison} | {r.a} | {r.b} | {r.n} | {r.model} | {r.metric} | {r.delta:+.4f} | "
                         f"[{r.ci_lo:+.4f}, {r.ci_hi:+.4f}] | {r.p:.4f} | {r.p_holm:.4f} | {r.wins}/{r.n_pairs} |")
        if "p_tost" in res.columns and res["p_tost"].notna().any():
            lines += ["", "## Equivalence (TOST)", "", "| comparison | N | model | delta | 90% CI | margin | p_TOST |",
                      "|---|---|---|---|---|---|---|"]
            for r in res[res["p_tost"].notna()].itertuples():
                lines.append(f"| {r.comparison} | {r.n} | {r.model} | {r.delta:+.4f} | [{r.ci90_lo:+.4f}, {r.ci90_hi:+.4f}] | "
                             f"+/-{r.margin} | {r.p_tost:.4f} |")
    if not desc.empty:
        lines += ["", "## Test Dice by arm (mean +/- sd over replicates x seeds)", "",
                  "| arm | N | model | test Dice | n runs | val Dice |", "|---|---|---|---|---|---|"]
        for r in desc.sort_values(["n", "model", "mean"], ascending=[True, True, False]).itertuples():
            lines.append(f"| {r.arm} | {r.n} | {r.model} | {r.mean:.4f} +/- {0 if np.isnan(r.std) else r.std:.4f} | "
                         f"{r.count} | {r.val_dice_mean:.4f} |")
    open(fp, "w").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--phase", required=True)
    a = ap.parse_args()
    report(load_config(a.config), a.phase)


if __name__ == "__main__":
    main()

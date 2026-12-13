"""Phase 5: do image-quality metrics predict training value?

For every synthetic pool that was used in a segmentation arm, compute
  KID (whole image) and crack-crop KID vs the CRACK500 validation images,
  median crack-crop Laplacian variance (the old sharpness gate statistic),
  median label/pixel agreement (align IoU), mean label area,
and its utility: Delta Dice = arm - real_strong (same replicate, N, model, seeds).
Spearman rank correlations (bootstrap CI over pools) answer whether quality
predicts utility. Outputs <work>/quality/{pool_metrics,correlations}.csv + report.md.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch

from .common import load_config, load_script, log, read_json, work_dir
from .pools import SOFT_LABELS, load_pool, resolve_indices

MAX_IMGS = 300


def _crops(imgs, masks, s11):
    return np.stack([s11.crop_masked_tile(im, m) for im, m in zip(imgs, masks)])


def _update_chunked(metric, imgs_u8: torch.Tensor, real: bool, dev: str, bs: int = 32):
    for i in range(0, len(imgs_u8), bs):
        metric.update(imgs_u8[i:i + bs].to(dev), real=real)


class _QualityScorer:
    """Caches InceptionV3 + real reference features once across all pools."""

    def __init__(self, ref_img128: torch.Tensor, ref_crop128: torch.Tensor, dev: str):
        from torchmetrics.image import FrechetInceptionDistance, KernelInceptionDistance
        self.dev = dev
        self.n_ref = len(ref_img128)
        self.fid_w = FrechetInceptionDistance(feature=2048, normalize=False, reset_real_features=False).to(dev)
        _update_chunked(self.fid_w, ref_img128, True, dev)
        self.ref_img128 = ref_img128
        self.ref_crop128 = ref_crop128
        self._kid_cache: dict[tuple[str, int, int], KernelInceptionDistance] = {}

    def _kid(self, kind: str, subset_size: int, subsets: int):
        from torchmetrics.image import KernelInceptionDistance
        key = (kind, subset_size, subsets)
        if key not in self._kid_cache:
            k = KernelInceptionDistance(subset_size=subset_size, subsets=subsets, normalize=False,
                                        reset_real_features=False).to(self.dev)
            _update_chunked(k, self.ref_img128 if kind == "w" else self.ref_crop128, True, self.dev)
            self._kid_cache[key] = k
        return self._kid_cache[key]

    @torch.no_grad()
    def score(self, img128: torch.Tensor, crop128: torch.Tensor) -> dict:
        k = min(100, len(img128), self.n_ref)
        sub = max(1, min(50, len(img128) // 4))
        kw = self._kid("w", k, sub)
        kc = self._kid("c", k, sub)
        kw.reset(); _update_chunked(kw, img128, False, self.dev)
        kid_w = float(kw.compute()[0])
        kc.reset(); _update_chunked(kc, crop128, False, self.dev)
        kid_c = float(kc.compute()[0])
        self.fid_w.reset(); _update_chunked(self.fid_w, img128, False, self.dev)
        fid_w = float(self.fid_w.compute())
        return dict(kid=kid_w, fid=fid_w, crack_kid=kid_c)


def pool_metrics(cfg, spec_fp, scorer: _QualityScorer, s11) -> dict:
    spec = read_json(spec_fp)
    z = np.load(spec["raw"])
    idx = resolve_indices(spec, z)[:MAX_IMGS]
    imgs, lab = z["imgs"][idx], z[spec.get("label", "mask")][idx]
    lab = (lab > (127 if spec.get("label") in SOFT_LABELS else 0)).astype(np.uint8)
    t = lambda a: torch.from_numpy(a).permute(0, 3, 1, 2).contiguous()
    scores = scorer.score(t(imgs[:, ::2, ::2].copy()), t(_crops(imgs, lab, s11)))
    lv = z["lapvar"][idx] if "lapvar" in z.files else np.array([np.nan])
    al = z["align_iou"][idx] if "align_iou" in z.files else np.array([np.nan])
    return dict(kid=scores["kid"], fid=scores["fid"], crack_kid=scores["crack_kid"],
                lapvar_median=float(np.nanmedian(lv)), align_iou_median=float(np.nanmedian(al)),
                label_area_pct=float(lab.mean() * 100), n_imgs=len(idx))


def run(cfg: dict):
    wd = work_dir(cfg)
    res = pd.read_csv(wd / "results.csv")
    s11 = load_script("11_train_inpaint_and_distill.py", "s11_q")
    from .evalsets import load as load_eval
    vx, vy = load_eval(cfg, "val_full")
    dev = os.environ.get("PAPER_QUALITY_DEV", "cuda" if torch.cuda.is_available() else "cpu")
    scorer = _QualityScorer(
        torch.from_numpy(vx[:, ::2, ::2].copy()).permute(0, 3, 1, 2).contiguous(),
        torch.from_numpy(_crops(vx, vy, s11)).permute(0, 3, 1, 2).contiguous(),
        dev=dev,
    )
    out = wd / "quality"
    out.mkdir(parents=True, exist_ok=True)
    cache_fp = out / "pool_metrics.csv"
    cached = pd.read_csv(cache_fp) if cache_fp.exists() else pd.DataFrame()
    syn = res[res.pool_def.notna()]
    # one utility point per (arm, rep, n, model): mean over seeds of (arm - real_strong)
    primary_metric = f"{cfg.get('seg', {}).get('primary_eval', 'crack500_test')}.dice"
    base = res[res.arm == "real_strong"].set_index(["rep", "n", "model", "seed"])[primary_metric]
    rows = []
    for (arm, pool, rep, n, model, ep, ratio), g in syn.groupby(["arm", "pool_def", "rep", "n", "model", "epochs", "syn_ratio"]):
        if ep != int(cfg["seg"]["epochs"]) or abs(ratio - float(cfg["seg"].get("syn_ratio", 0.5))) > 1e-9:
            continue  # sweeps change the protocol; keep the standard arms only
        keys = [(rep, n, model, s) for s in g.seed]
        if not all(k in base.index for k in keys):
            continue
        delta = float(np.mean(g[primary_metric].to_numpy() - base.loc[keys].to_numpy()))
        rows.append(dict(arm=arm, pool_def=pool, rep=rep, n=n, model=model, delta_dice=delta))
    util = pd.DataFrame(rows)
    if util.empty:
        log("[quality] no synthetic arms with matching real_strong runs")
        return
    metrics = []
    from .grid import pool_spec_path
    for (pool, rep, n), _ in util.groupby(["pool_def", "rep", "n"]):
        hit = cached[(cached.pool_def == pool) & (cached.rep == rep) & (cached.n == n)] if not cached.empty else cached
        if len(hit):
            metrics.append(hit.iloc[0].to_dict())
            continue
        m = pool_metrics(cfg, pool_spec_path(cfg, pool, rep, n), scorer, s11)
        m.update(pool_def=pool, rep=rep, n=n)
        metrics.append(m)
        pd.DataFrame(metrics).to_csv(cache_fp, index=False)
        log(f"[quality] {pool} rep{rep} N{n}: KID {m['kid']:.4f} crack-KID {m['crack_kid']:.4f} "
            f"align {m['align_iou_median']:.3f}")
    met = pd.DataFrame(metrics)
    met.to_csv(cache_fp, index=False)
    j = util.merge(met, on=["pool_def", "rep", "n"])
    j.to_csv(out / "utility_vs_quality.csv", index=False)
    from scipy.stats import spearmanr
    rng = np.random.default_rng(0)
    corr = []
    for model, g in [("all", j)] + list(j.groupby("model")):
        pts = g.groupby(["pool_def", "rep", "n"]).agg(delta=("delta_dice", "mean"), **{
            c: (c, "first") for c in ["kid", "crack_kid", "lapvar_median", "align_iou_median", "label_area_pct"]}).reset_index()
        for c in ["kid", "crack_kid", "lapvar_median", "align_iou_median", "label_area_pct"]:
            ok = pts[[c, "delta"]].dropna()
            if len(ok) < 4 or ok[c].nunique() < 2:
                continue
            rho = spearmanr(ok[c], ok["delta"]).statistic
            boots = []
            for _ in range(2000):
                s = ok.iloc[rng.integers(len(ok), size=len(ok))]
                if s[c].nunique() > 1 and s["delta"].nunique() > 1:
                    boots.append(spearmanr(s[c], s["delta"]).statistic)
            corr.append(dict(model=model, metric=c, n_pools=len(ok), spearman=float(rho),
                             ci_lo=float(np.nanpercentile(boots, 2.5)) if boots else np.nan,
                             ci_hi=float(np.nanpercentile(boots, 97.5)) if boots else np.nan))
    cdf = pd.DataFrame(corr)
    cdf.to_csv(out / "correlations.csv", index=False)
    lines = ["# Quality vs utility", "", "Spearman rank correlation between pool quality metrics and Delta Dice "
             "(arm - real_strong). Lower KID is better, so a useful KID shows a *negative* rho.", "",
             "| model | metric | pools | rho | 95% CI |", "|---|---|---|---|---|"]
    for r in cdf.itertuples():
        lines.append(f"| {r.model} | {r.metric} | {r.n_pools} | {r.spearman:+.3f} | [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] |")
    open(out / "report.md", "w").write("\n".join(lines) + "\n")
    log(f"[quality] {len(met)} pools, {len(cdf)} correlations -> {out / 'report.md'}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    run(load_config(ap.parse_args().config))

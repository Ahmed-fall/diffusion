"""Few-shot segmentation runs (Phase 1-3 downstream evaluation).

One *job* = one training run, described by a flat dict (see paper/grid.py):
  name, arm, rep, n, model, seed, epochs, samples_per_epoch, syn_ratio, strong,
  pool (pool-spec path or null), encoder ("imagenet" | "ccic"), val ("val" | "val_full"),
  save_ckpt (bool)

Training follows scripts/28_seg_shootout.py (AdamW 3e-4, cosine, BCE+Dice, bf16,
16-image batches, 200 samples per epoch, flips/rot90 and optional strong
augmentation). The checkpoint and threshold are chosen on the job's validation
set only; every test set is scored once with that threshold.

Workers: ``python -m paper.seg --config C --jobs J.jsonl --worker i --n_workers k``
runs every k-th job; finished jobs (result JSON present) are skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from . import evalsets
from .common import (amp_dtype, load_config, load_script, log, make_grad_scaler, manifests_dir, read_manifest_csv,
                     read_mask_256, read_rgb_256, set_seed, work_dir, write_json)
from .pools import load_pool

DEV = os.environ.get("EDGE_DEV", "cuda")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
_CACHE: dict = {}


def s28():
    return load_script("28_seg_shootout.py", "s28_seg")


def result_path(cfg, job) -> Path:
    return work_dir(cfg) / "seg" / "results" / job["arm"] / f"{job['name']}.json"


def ckpt_path(cfg, job) -> Path:
    return work_dir(cfg) / "seg" / "ckpt" / f"{job['name']}.pt"


# ------------------------------------------------------------------ models
def build_net(model: str, encoder: str, cfg: dict):
    net = s28().build_net(model)
    if encoder == "ccic":
        from .ccic_pretrain import load_encoder_into
        load_encoder_into(net, model, work_dir(cfg) / "ccic_pretrain" / f"{model}.pt")
    elif encoder != "imagenet":
        raise ValueError(f"unknown encoder init {encoder}")
    return net


# -------------------------------------------------------------------- data
def real_train(cfg, rep, n):
    key = ("train", rep, n)
    if key not in _CACHE:
        df = read_manifest_csv(manifests_dir(cfg) / f"rep{rep}" / f"train_N{n}.csv")
        _CACHE[key] = (torch.from_numpy(np.stack([read_rgb_256(p) for p in df["filepath"]])),
                       torch.from_numpy(np.stack([read_mask_256(p) for p in df["mask_filepath"]])))
    return _CACHE[key]


def eval_set(cfg, name):
    key = ("eval", name)
    if key not in _CACHE:
        x, y = evalsets.load(cfg, name)
        _CACHE[key] = (torch.from_numpy(x), torch.from_numpy(y))
    return _CACHE[key]


def syn_pool(spec):
    key = ("pool", spec)
    if key not in _CACHE:
        x, y, scale = load_pool(spec)
        _CACHE[key] = (torch.from_numpy(x), torch.from_numpy(y), scale)
    return _CACHE[key]


def drop_cache(prefix):
    for k in [k for k in _CACHE if k[0] == prefix]:
        del _CACHE[k]


# ---------------------------------------------------------------- metrics
@torch.no_grad()
def predict(net, X_u8, bs=None):
    bs = bs or int(os.environ.get("PAPER_EVAL_BATCH", 64))
    net.eval()
    mean_d, std_d = MEAN.to(DEV), STD.to(DEV)
    dt = amp_dtype()
    probs = []
    for i in range(0, len(X_u8), bs):
        xb = X_u8[i:i + bs].to(DEV).permute(0, 3, 1, 2).float() / 255.0
        with torch.autocast("cuda", dt):
            probs.append(torch.sigmoid(net((xb - mean_d) / std_d).float()).half().cpu())
    return torch.cat(probs)[:, 0]  # [N,256,256] fp16


def best_threshold(P, Y):
    Yf = Y.float()
    best_t, best_d = 0.5, -1.0
    for t in np.linspace(0.20, 0.80, 13):
        pred = (P >= t).float()
        d = 2.0 * (pred * Yf).sum().item() / max((pred.sum() + Yf.sum()).item(), 1.0)
        if d > best_d:
            best_d, best_t = d, float(t)
    return best_t


def scores(P, Y, thr, ap=True, tol=2):
    pred = (P >= thr).float()
    Yf = Y.float()
    inter = (pred * Yf).sum().item()
    dice = 2.0 * inter / max((pred.sum() + Yf.sum()).item(), 1.0)
    iou = inter / max(((pred + Yf) > 0).float().sum().item(), 1.0)
    num = 2 * (pred * Yf).sum((1, 2))
    den = pred.sum((1, 2)) + Yf.sum((1, 2))
    per_img = torch.where(den > 0, num / den.clamp_min(1.0), torch.ones_like(den))
    out = dict(dice=float(dice), iou=float(iou), dice_img_mean=float(per_img.mean()), thr=float(thr))
    if tol:
        k = 2 * tol + 1
        near_gt = F.max_pool2d(Yf[:, None], k, 1, tol)[:, 0]
        near_pr = F.max_pool2d(pred[:, None], k, 1, tol)[:, 0]
        prec = (pred * near_gt).sum().item() / max(pred.sum().item(), 1.0)
        rec = (Yf * near_pr).sum().item() / max(Yf.sum().item(), 1.0)
        out[f"f1_tol{tol}"] = float(2 * prec * rec / max(prec + rec, 1e-9))
    if ap:
        from sklearn.metrics import average_precision_score
        y = Y[:, ::4, ::4].numpy().ravel().astype(np.uint8)
        out["ap"] = float(average_precision_score(y, P[:, ::4, ::4].float().numpy().ravel())) if y.any() else None
    return out


# Logit-spaced threshold grid (1e-4 .. 1-1e-4): dense in both tails, so tolerance AP barely depends on
# how a model's probabilities are calibrated. Fixed in records/freeze.json.
SWEEP_THRESHOLDS = torch.sigmoid(torch.linspace(-9.21, 9.21, 241))


def _hist_ge_thresholds(vals: torch.Tensor, th: torch.Tensor) -> torch.Tensor:
    """Exact count of elements in `vals` with vals >= th[i] for all ascending `th` in O(|vals| + |th|).

    Mathematically identical to [(vals >= t).sum() for t in th] using a single searchsorted + bincount.
    """
    T = len(th)
    if vals.numel() == 0:
        return torch.zeros(T, dtype=torch.float64, device=th.device)
    idx = torch.searchsorted(th, vals, right=True)
    cnt = torch.bincount(idx, minlength=T + 1)[1:T + 1].to(torch.float64)
    return torch.flip(torch.cumsum(torch.flip(cnt, dims=(0,)), dim=0), dims=(0,))


@torch.no_grad()
def tol_pr_sweep(P: torch.Tensor, Y: torch.Tensor, roi: torch.Tensor | None = None, tol: int = 2,
                 thresholds: torch.Tensor | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tolerance precision/recall at every threshold (exact O(1) max_pool2d via monotonicity).

    Uses the exact identity max_pool2d((p >= t) * r) == (max_pool2d(p * r) >= t) for all t > 0,
    computing 241 thresholds in one max_pool2d + bucketize pass (>30x faster, bit-for-bit identical).
    """
    dev = DEV if torch.cuda.is_available() else "cpu"
    th = (SWEEP_THRESHOLDS if thresholds is None else thresholds).to(dev)
    k = 2 * tol + 1
    tp_p = torch.zeros(len(th), dtype=torch.float64, device=dev)
    n_p = torch.zeros_like(tp_p)
    hit = torch.zeros_like(tp_p)
    n_y = 0.0
    for s in range(0, len(P), 32):
        p = P[s:s + 32].float().to(dev)
        y = (Y[s:s + 32] > 0).float().to(dev)
        r = torch.ones_like(y) if roi is None else (roi[s:s + 32] > 0).float().to(dev)
        y = y * r
        n_y += float(y.sum())
        near_gt = F.max_pool2d(y[:, None], k, 1, tol)[:, 0] > 0.5
        p_dil = F.max_pool2d((p * r)[:, None], k, 1, tol)[:, 0]
        r_m = r > 0.5
        n_p += _hist_ge_thresholds(p[r_m], th)
        tp_p += _hist_ge_thresholds(p[r_m & near_gt], th)
        hit += _hist_ge_thresholds(p_dil[y > 0.5], th)
    prec = torch.where(n_p > 0, tp_p / n_p.clamp_min(1.0), torch.ones_like(n_p))
    rec = hit / max(n_y, 1.0)
    return th.cpu().numpy(), prec.cpu().numpy(), rec.cpu().numpy()


def ap_from_sweep(prec: np.ndarray, rec: np.ndarray) -> float:
    """Step-wise AP (sklearn convention): sum over decreasing thresholds of (R_k - R_{k-1}) * P_k."""
    p, r = prec[::-1], rec[::-1]          # high threshold -> low threshold, recall non-decreasing
    r_prev = np.r_[0.0, r[:-1]]
    return float(np.sum(np.clip(r - r_prev, 0.0, None) * p))


@torch.no_grad()
def scores_sealed(P: torch.Tensor, Y: torch.Tensor, thr: float, roi: torch.Tensor | None = None, tol: int = 2) -> dict:
    """Confirmatory metrics (records/freeze.json): ROI-restricted thresholded scores at the source threshold,
    threshold-free tolerance AP (ap_tol2, the calibration guard), and supplementary full-resolution pixel AP
    and oracle ODS-F1 (best threshold chosen on the test set itself: diagnostic only)."""
    R = torch.ones_like(Y, dtype=torch.float32) if roi is None else (roi > 0).float()
    pred = (P >= thr).float() * R
    Yf = (Y > 0).float() * R
    inter = (pred * Yf).sum().item()
    out = dict(dice=2.0 * inter / max((pred.sum() + Yf.sum()).item(), 1.0),
               iou=inter / max(((pred + Yf) > 0).float().sum().item(), 1.0), thr=float(thr),
               roi_frac=float(R.mean()))
    k = 2 * tol + 1
    near_gt = F.max_pool2d(Yf[:, None], k, 1, tol)[:, 0]
    near_pr = F.max_pool2d(pred[:, None], k, 1, tol)[:, 0]
    prec = (pred * near_gt).sum().item() / max(pred.sum().item(), 1.0)
    rec = (Yf * near_pr).sum().item() / max(Yf.sum().item(), 1.0)
    out[f"f1_tol{tol}"] = float(2 * prec * rec / max(prec + rec, 1e-9))
    _, pr, rc = tol_pr_sweep(P, Y, roi, tol)
    out[f"ap_tol{tol}"] = ap_from_sweep(pr, rc)
    out[f"ods_f1_tol{tol}"] = float(np.max(2 * pr * rc / np.maximum(pr + rc, 1e-9)))
    m = R.numpy().ravel() > 0.5
    y = (Y.numpy().ravel()[m] > 0).astype(np.uint8)
    if y.any():
        from sklearn.metrics import average_precision_score
        out["ap_full"] = float(average_precision_score(y, P.float().numpy().ravel()[m]))
    else:
        out["ap_full"] = None
    return out


def score_eval(P: torch.Tensor, ev: tuple, thr: float) -> dict:
    """Score one eval entry: (x, y) -> development metrics; (x, y, roi) -> sealed confirmatory metrics."""
    if len(ev) == 3:
        return scores_sealed(P, ev[1], thr, roi=ev[2])
    return scores(P, ev[1], thr)


# ---------------------------------------------------------------- training
def train_job(cfg: dict, job: dict) -> dict:
    fp = result_path(cfg, job)
    if fp.exists():
        return json.load(open(fp))
    m28 = s28()
    set_seed(int(job["seed"]))
    net = build_net(job["model"], job.get("encoder", "imagenet"), cfg).to(DEV)
    epochs = int(job["epochs"])
    spe = int(job.get("samples_per_epoch", 200))
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    mean_d, std_d = MEAN.to(DEV), STD.to(DEV)
    rx, ry = real_train(cfg, job["rep"], job["n"])
    pool = job.get("pool")
    sx, sy, sscale = syn_pool(pool) if pool else (None, None, 1.0)
    ratio = float(job.get("syn_ratio", 0.5)) if pool else 0.0
    n_syn = int(round(spe * ratio))
    val_name = f"val_rep{job['rep']}" if job.get("val", "val") == "val" else "val_full"
    vx, vy = eval_set(cfg, val_name)
    eval_every = max(1, epochs // 5)
    dt = amp_dtype()
    scaler = make_grad_scaler(dt)
    best_vd, best_thr, best_st = -1.0, 0.5, None
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        net.train()
        r_idx = torch.randint(0, len(rx), (spe - n_syn,))
        bx = rx[r_idx].float()
        by = ry[r_idx].float()
        if n_syn:
            s_idx = torch.randint(0, len(sx), (n_syn,))
            bx = torch.cat([bx, sx[s_idx].float()])
            by = torch.cat([by, sy[s_idx].float() / sscale])
            perm = torch.randperm(spe)
            bx, by = bx[perm], by[perm]
        for i in range(0, spe, 16):
            xb = bx[i:i + 16].to(DEV).permute(0, 3, 1, 2) / 255.0
            yb = by[i:i + 16].to(DEV)[:, None]
            xb, yb = m28.augment_batch(xb, yb, strong=bool(job.get("strong", False)))
            with torch.autocast("cuda", dt):
                lg = net((xb - mean_d) / std_d)
                loss = F.binary_cross_entropy_with_logits(lg.float(), yb) + m28.dice_loss(lg.float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
        sched.step()
        if ep % eval_every == 0 or ep == epochs:
            P = predict(net, vx)
            thr = best_threshold(P, vy)
            vd = scores(P, vy, thr, ap=False, tol=0)["dice"]
            if vd > best_vd:
                best_vd, best_thr = vd, thr
                best_st = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    train_s = time.perf_counter() - t0
    net.load_state_dict(best_st)
    res = dict(job=job, train_seconds=round(train_s, 2),
               val=scores(predict(net, vx), vy, best_thr, ap=False, tol=0), test={})
    primary_eval = cfg.get("seg", {}).get("primary_eval", "crack500_test")
    for name in [primary_eval] + [d for d in cfg.get("cross_datasets", [])
                                  if (evalsets.cache_dir(cfg) / f"{d}.npz").exists()]:
        tx, ty = eval_set(cfg, name)
        res["test"][name] = scores(predict(net, tx), ty, best_thr)
    res["seconds"] = round(time.perf_counter() - t0, 2)
    if job.get("save_ckpt"):
        cp = ckpt_path(cfg, job)
        cp.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(state=best_st, thr=best_thr, job=job), cp)
    write_json(fp, res)
    t = res["test"][primary_eval]
    log(f"[seg] {job['name']}: val {res['val']['dice']:.4f} {primary_eval} {t['dice']:.4f} "
        f"(iou {t['iou']:.4f}) {res['seconds']:.1f}s")
    del net, best_st
    torch.cuda.empty_cache()
    return res


def run_worker(cfg, jobs_fp, worker, n_workers):
    jobs = [json.loads(l) for l in open(jobs_fp) if l.strip()]
    mine = [j for i, j in enumerate(jobs) if i % n_workers == worker]
    todo = [j for j in mine if not result_path(cfg, j).exists()]
    log(f"[seg] worker {worker}/{n_workers}: {len(todo)} to run ({len(mine) - len(todo)} cached)")
    last_pool = None
    for j in sorted(todo, key=lambda j: (str(j.get("pool")), j["rep"], j["n"])):
        if j.get("pool") != last_pool:  # keep at most one synthetic pool in RAM
            drop_cache("pool")
            last_pool = j.get("pool")
        train_job(cfg, j)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n_workers", type=int, default=1)
    a = ap.parse_args()
    run_worker(load_config(a.config), a.jobs, a.worker, a.n_workers)


if __name__ == "__main__":
    main()

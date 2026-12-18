"""POST-FREEZE EXPLORATORY references for the sealed confirmation (not part of records/freeze.json).

Two references, run after the confirmatory run (amendment A1, masks_any) has finished, on exactly the same
sealed adapt/test halves, replicates, seeds, backbones, validation sets and scorer. Nothing here feeds back
into the confirmatory tiers T1-T3; the report labels every number as post-freeze and exploratory.

1. dacs     DACS (Tranheden et al., WACV 2021), adapted faithfully to binary crack segmentation:
            - student trained on a labelled source batch + a ClassMix-mixed batch every step;
            - teacher = EMA of the student (alpha_t = min(1 - 1/(t+1), 0.99), as in the DACS code);
            - target pseudo-labels = teacher argmax (p >= 0.5) on the un-augmented target image;
            - confidence weight q = fraction of the batch's target pixels with max(p, 1-p) > 0.968, applied to the
              target pixels of the mixed image; source pixels in the mix keep weight 1;
            - ClassMix: DACS pastes half of the classes present in the source image. With two classes the
              meaningful choice is the foreground class, so the mask is the source crack mask ("fg", the
              default); "random" picks crack or background with p = 0.5 (the literal rule) for a check;
            - augmentation after mixing, with the same strong augmentation every other arm uses.
            Matched to the VM-UDA arms: same CCIC-initialised backbone, same labelled source data (CRACK500
            real + the CoRe-Edge source pool, 2:1 as in the 50/25 split), same unlabelled target images as
            the pseudo-label arms (the adapt half at 256 px; Stone331 off-surface pixels carry no loss),
            same optimiser, schedule, epochs, checkpoint and threshold selection on the CRACK500 val set,
            same scorer. No veto and no generated target positives: those are what VM-UDA adds.
            Jobs: 12 replicates x 3 targets x 2 backbones x 5 seeds = 360.

2. oracle   Target-supervised upper bound: the same backbone and recipe trained on the LABELLED adapt half
            of each sealed target (masks_any), checkpoint/threshold chosen on a scene-grouped 20% of that
            adapt half, scored on the same test half. Uses target labels by design; it is a ceiling, never
            a competitor. Independent of the CRACK500 replicate: 3 targets x 2 backbones x 5 seeds = 30.

Usage (workstation, only after `paper.confirm run` has finished):
    python -m paper.explore run    --config configs/paper/confirm.yaml --workers 6
    python -m paper.explore report --config configs/paper/confirm.yaml
    cat experiments/paper_confirm/explore/report_explore.md
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from . import evalsets, grid, heldout, stats
from .breakthrough_probe import masked_bce_dice_loss
from .ccic_pretrain import MEAN, STD
from .common import (amp_dtype, load_config, load_script, log, make_grad_scaler, manifests_dir, read_json,
                     read_manifest_csv, read_mask_256, read_rgb_256, set_seed, work_dir, write_json)
from .confirm import load_freeze, load_long, per_run_pooled
from .core_edge_adapt import train_and_eval
from .pools import DEV, load_pool
from .run import _run_parallel
from .seg import best_threshold, build_net, predict, score_eval, scores
from .vm_uda_eval import SEALED_OFFSETS, SEALED_SPLIT_SEED, sealed_group_split, vm_root

DACS_ARM = "explore_dacs"
ORACLE_ARM = "explore_oracle"
CONF_TAU = 0.80    # Dev-calibrated on deepcrack (0.891) & cfd (0.908) for BCE+Dice soft-label models (0.968 gave q=0.000)
EMA_ALPHA = 0.99   # DACS EMA decay
ORACLE_VAL_FRAC = 0.2
ORACLE_SPLIT_SEED = 4040
METRICS = ["f1_tol2", "ap_tol2", "ap_full", "ods_f1_tol2"]


def explore_root(cfg: dict) -> Path:
    p = work_dir(cfg) / "explore"
    p.mkdir(parents=True, exist_ok=True)
    return p


def job_result_fp(root: Path, job: dict) -> Path:
    return root / "results" / job["arm"] / f"{job['name']}.json"


# ---------------------------------------------------------------- DACS pieces
def classmix_mask(ys: torch.Tensor, mode: str = "fg", gen: torch.Generator | None = None) -> torch.Tensor:
    """ys: [B,1,H,W] source labels in {0,1}. Returns the paste mask M (1 = take the source pixel)."""
    fg = (ys > 0.5).float()
    if mode == "fg":
        return fg
    if mode == "random":
        pick_fg = torch.rand((ys.shape[0], 1, 1, 1), generator=gen, device=ys.device) < 0.5
        return torch.where(pick_fg, fg, 1.0 - fg)
    raise ValueError(mode)


def dacs_mixed_loss(logits: torch.Tensor, y: torch.Tensor, w: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Loss on the ClassMix batch, keeping q's role from DACS (where the loss is mean(CE * weight) over all
    pixels, so a low-confidence batch contributes proportionally less).
    - BCE: mean over ALL pixels of bce * w (w = 1 on pasted source pixels, q on target ROI pixels, 0 off ROI).
      Normalising by sum(w) instead would cancel q whenever it is uniform over the target pixels.
    - Dice: computed on the valid region (w > 0) with binary weights, then scaled by the batch q. A binary
      region keeps an exact prediction at zero Dice loss; a continuous weight inside Dice would either
      penalise exact predictions (w^2 in the numerator) or cancel q (uniform weight drops out of the ratio)."""
    bce = (F.binary_cross_entropy_with_logits(logits, y, reduction="none") * w).mean()
    v = (w > 0).float()
    p = torch.sigmoid(logits) * v
    yv = y * v
    inter = (p * yv).sum((1, 2, 3))
    dice_i = 1.0 - (2.0 * inter + 1.0) / (p.sum((1, 2, 3)) + yv.sum((1, 2, 3)) + 1.0)
    return bce + (q.to(dice_i.dtype) * dice_i).mean()


def dacs_mix(xs, ys, xt, yt_hat, roi_t, q, mask):
    """Cross-domain mix. xs/xt: [B,3,H,W]; ys/yt_hat/roi_t/mask: [B,1,H,W]; q: [B] target confidence weight.
    Returns mixed image, mixed label and the per-pixel loss weight (1 on source pixels, q on target pixels
    inside the target ROI, 0 on target pixels off the ROI)."""
    x = mask * xs + (1 - mask) * xt
    y = mask * ys + (1 - mask) * yt_hat
    w = mask + (1 - mask) * roi_t * q.view(-1, 1, 1, 1)
    return x, y, w


def confidence_weight(p: torch.Tensor, roi: torch.Tensor, tau: float = CONF_TAU) -> torch.Tensor:
    """DACS weight: share of the batch's target (ROI) pixels whose max class probability exceeds tau, one
    scalar per batch as in the DACS code, returned broadcast to [B]. p, roi: [B,1,H,W]."""
    conf = (torch.maximum(p, 1 - p) > tau).float() * roi
    q = conf.sum() / roi.sum().clamp_min(1.0)
    return q.expand(p.shape[0])


@torch.no_grad()
def ema_update(teacher: torch.nn.Module, student: torch.nn.Module, it: int, alpha: float = EMA_ALPHA):
    a = min(1.0 - 1.0 / (it + 1), alpha)
    for tp, sp in zip(teacher.parameters(), student.parameters()):
        tp.mul_(a).add_(sp.detach(), alpha=1 - a)
    for tb, sb in zip(teacher.buffers(), student.buffers()):
        if tb.dtype.is_floating_point:
            tb.mul_(a).add_(sb.detach(), alpha=1 - a)
        else:
            tb.copy_(sb)


def train_and_eval_dacs(cfg, out_json, rx, ry, vx, vy, eval_dict, model, encoder, seed, src_pool, tgt_x, tgt_roi,
                        epochs: int = 25, spe: int = 200, src_syn_frac: float = 1 / 3, mix_mode: str = "fg",
                        meta: dict | None = None) -> dict:
    """Same optimiser/schedule/epochs/checkpointing as train_and_eval_vm; every step one labelled source batch
    (real:syn = 2:1) and one ClassMix batch of the same size."""
    if out_json.exists():
        return read_json(out_json)
    m28 = load_script("28_seg_shootout.py", "s28_seg")
    set_seed(seed)
    student = build_net(model, encoder, cfg).to(DEV)
    teacher = copy.deepcopy(student).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(student.parameters(), lr=3e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    mean_d, std_d = MEAN.to(DEV), STD.to(DEV)
    dt = amp_dtype()
    scaler = make_grad_scaler(dt)
    sx, sy, sscale = src_pool
    eval_every = max(1, epochs // 5)
    best_vd, best_thr, best_st, it = -1.0, 0.5, None, 0
    q_log = []
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        student.train()
        for _ in range(0, spe, 16):
            b = 16
            n_syn = int(round(b * src_syn_frac))
            ri = torch.randint(0, len(rx), (b - n_syn,))
            si = torch.randint(0, len(sx), (n_syn,))
            xs = torch.cat([rx[ri].float(), sx[si].float()]).to(DEV).permute(0, 3, 1, 2) / 255.0
            ys = torch.cat([ry[ri].float(), sy[si].float() / sscale]).to(DEV)[:, None].clamp(0, 1)
            ti = torch.randint(0, len(tgt_x), (b,))
            xt = tgt_x[ti].float().to(DEV).permute(0, 3, 1, 2) / 255.0
            rt = tgt_roi[ti].float().to(DEV)[:, None]
            with torch.no_grad(), torch.autocast("cuda", dt):
                pt = torch.sigmoid(teacher((xt - mean_d) / std_d).float())
            yt_hat = (pt >= 0.5).float() * rt
            q = confidence_weight(pt, rt)
            q_log.append(float(q.mean()))
            xm, ym, wm = dacs_mix(xs, ys, xt, yt_hat, rt, q, classmix_mask(ys, mix_mode))
            xs_a, ys_a = m28.augment_batch(xs, ys, strong=True)
            xm_a, yw = m28.augment_batch(xm, torch.cat([ym, wm], 1), strong=True)
            with torch.autocast("cuda", dt):
                lg = student((torch.cat([xs_a, xm_a]) - mean_d) / std_d).float()
            loss = (masked_bce_dice_loss(lg[:b], ys_a.clamp(0, 1), torch.ones_like(ys_a))
                    + dacs_mixed_loss(lg[b:], yw[:, 0:1].clamp(0, 1), yw[:, 1:2].clamp(0, 1), q))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            ema_update(teacher, student, it)
            it += 1
        sched.step()
        if ep % eval_every == 0 or ep == epochs:
            P = predict(student, vx)
            thr = best_threshold(P, vy)
            vd = scores(P, vy, thr, ap=False, tol=0)["dice"]
            if vd > best_vd:
                best_vd, best_thr = vd, thr
                best_st = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
    student.load_state_dict(best_st)
    k5 = max(1, len(q_log) // 5)
    res = dict(meta=meta or {}, val_dice=best_vd, thr=best_thr, seconds=round(time.perf_counter() - t0, 1),
               dacs=dict(mix_mode=mix_mode, conf_tau=CONF_TAU, ema=EMA_ALPHA,
                         mean_q=float(np.mean(q_log)), q_early=float(np.mean(q_log[:k5])),
                         q_late=float(np.mean(q_log[-k5:]))),
               test={})
    for name, ev in eval_dict.items():
        res["test"][name] = score_eval(predict(student, ev[0]), ev, best_thr)
    write_json(out_json, res)
    del student, teacher, best_st
    torch.cuda.empty_cache()
    return res


# --------------------------------------------------------------- oracle data
def oracle_split(rows: list[dict], adapt_idx: list[int], seed: int, frac: float = ORACLE_VAL_FRAC):
    """Scene-grouped train/val split of the adapt half (indices into rows)."""
    sub = [rows[i] for i in adapt_idx]
    val_local, train_local = sealed_group_split(sub, seed, frac=frac)
    return [adapt_idx[i] for i in train_local], [adapt_idx[i] for i in val_local]


def sealed_halves(cfg: dict, target: str):
    """Recompute the frozen adapt/test split and check it against the confirmatory evalset."""
    freeze = read_json(heldout.FREEZE)
    cdir = work_dir(cfg) / "cache" / "heldout_sealed"
    rows = read_json(cdir / f"{target}_pairs.json")
    adapt_idx, test_idx = sealed_group_split(rows, int(freeze.get("split_seed", SEALED_SPLIT_SEED))
                                             + SEALED_OFFSETS[target])
    sp = read_json(vm_root(cfg) / "evalsets" / f"{target}_split.json")
    if sp["test"] != [rows[i]["key"] for i in test_idx] or sp["adapt"] != [rows[i]["key"] for i in adapt_idx]:
        raise RuntimeError(f"{target}: recomputed split differs from the confirmatory evalset")
    return rows, adapt_idx, test_idx


def check_confirm_finished(cfg: dict):
    fz = load_freeze()
    mk = fz.get("mask_key") or fz.get("data", {}).get("mask_key")
    for t in fz["targets"]:
        sp = read_json(vm_root(cfg) / "evalsets" / f"{t}_split.json")
        if sp.get("mask_key") != mk:
            raise RuntimeError(f"{t}: confirmatory evalset mask_key={sp.get('mask_key')!r}, freeze says {mk!r} "
                               "(run the amended confirmatory run first)")
    if not (work_dir(cfg) / "confirm" / "run_finished.json").exists():
        raise RuntimeError("the confirmatory run has not finished: run `paper.confirm run` first")
    return fz


# ----------------------------------------------------------------------- jobs
def build_jobs(fz: dict, n: int) -> list[dict]:
    g = fz["grid"]
    jobs = []
    for rep in range(int(g["replicates"])):
        for model in g["models"]:
            for seed in g["seeds"]:
                for tgt in fz["targets"]:
                    jobs.append(dict(kind="dacs", arm=DACS_ARM, rep=rep, n=n, model=model, seed=int(seed),
                                     encoder="ccic", target=tgt, src_pool="core_edge",
                                     name=f"rep{rep}_N{n}_{model}_s{seed}_{tgt}"))
    for tgt in fz["targets"]:
        for model in g["models"]:
            for seed in g["seeds"]:
                jobs.append(dict(kind="oracle", arm=ORACLE_ARM, rep=-1, n=0, model=model, seed=int(seed),
                                 encoder="ccic", target=tgt, name=f"oracle_{model}_s{seed}_{tgt}"))
    return jobs


def run_worker(cfg: dict, jobs_fp: Path, worker: int, n_workers: int):
    root, vroot = explore_root(cfg), vm_root(cfg)
    jobs = [json.loads(l) for l in open(jobs_fp) if l.strip()]
    mine = [j for i, j in enumerate(jobs) if i % n_workers == worker]
    todo = [j for j in mine if not job_result_fp(root, j).exists()]
    log(f"[explore-worker {worker}/{n_workers}] {len(todo)} to run ({len(mine) - len(todo)} cached)")
    if not todo:
        return
    c5_x, c5_y = evalsets.load(cfg, "crack500_test")
    c5_eval = (torch.from_numpy(c5_x), torch.from_numpy(c5_y))
    cache: dict = {}

    def tgt_eval(t):
        if ("ev", t) not in cache:
            z = np.load(vroot / "evalsets" / f"{t}_test.npz")
            cache[("ev", t)] = (torch.from_numpy(z["imgs"]), torch.from_numpy(z["masks"]), torch.from_numpy(z["roi"]))
        return cache[("ev", t)]

    for j in sorted(todo, key=lambda x: (x["kind"], x["rep"], x["target"])):
        out_fp, t = job_result_fp(root, j), j["target"]
        evals = {"crack500_test": c5_eval, t: tgt_eval(t)}
        if j["kind"] == "dacs":
            rep, n = j["rep"], j["n"]
            if ("tr", rep) not in cache:
                df = read_manifest_csv(manifests_dir(cfg) / f"rep{rep}" / f"train_N{n}.csv")
                vx, vy = evalsets.load(cfg, f"val_rep{rep}")
                sx, sy, sc = load_pool(grid.pool_spec_path(cfg, j["src_pool"], rep, n))
                cache[("tr", rep)] = (
                    torch.from_numpy(np.stack([read_rgb_256(p) for p in df["filepath"]])),
                    torch.from_numpy(np.stack([read_mask_256(p) for p in df["mask_filepath"]])),
                    torch.from_numpy(vx), torch.from_numpy(vy), (torch.from_numpy(sx), torch.from_numpy(sy), sc))
            rx, ry, vx, vy, sp = cache[("tr", rep)]
            # the unlabelled adapt half exactly as the pseudo-label arms see it (ROI in w_pure)
            z = np.load(vroot / "pools" / f"rep{rep}_N{n}" / f"{t}_pseudo.npz")
            train_and_eval_dacs(cfg, out_fp, rx, ry, vx, vy, evals, j["model"], j["encoder"], j["seed"], sp,
                                torch.from_numpy(z["imgs"]), torch.from_numpy((z["w_pure"] > 127).astype(np.uint8)),
                                meta=j)
        else:
            if ("or", t) not in cache:
                rows, adapt_idx, _ = sealed_halves(cfg, t)
                imgs, masks, _ = heldout.load_sealed(cfg, t)
                tr, va = oracle_split(rows, adapt_idx, ORACLE_SPLIT_SEED + SEALED_OFFSETS[t])
                cache[("or", t)] = tuple(torch.from_numpy(np.ascontiguousarray(a)) for a in
                                         (imgs[tr], masks[tr], imgs[va], masks[va]))
            ox, oy, ovx, ovy = cache[("or", t)]
            train_and_eval(cfg, out_fp, ox, oy, ovx, ovy, evals, j["model"], j["encoder"], j["seed"], None,
                           meta=j)


def stage_run(cfg: dict, workers: int):
    fz = check_confirm_finished(cfg)
    root = explore_root(cfg)
    jobs = build_jobs(fz, int(fz["grid"]["n"]))
    jobs_fp = root / "jobs.jsonl"
    with open(jobs_fp, "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    todo = [j for j in jobs if not job_result_fp(root, j).exists()]
    k = max(1, min(int(workers), len(todo) or 1))
    log(f"[explore] {len(jobs)} jobs, {len(todo)} to run on {k} workers")
    t0 = time.time()
    if todo:
        cmds = [[sys.executable, "-m", "paper.explore", "worker", "--config", cfg["_path"], "--jobs", str(jobs_fp),
                 "--worker", str(i), "--n_workers", str(k)] for i in range(k)]
        _run_parallel(cmds, k, root / "logs", progress=lambda: sum(job_result_fp(root, j).exists() for j in jobs),
                      total=len(jobs), cfg_env={"PAPER_EVAL_BATCH": cfg["seg"].get("eval_batch", 64)})
    write_json(root / "run_finished.json", dict(finished=time.ctime(), minutes=round((time.time() - t0) / 60, 1)))
    stage_report(cfg)


# --------------------------------------------------------------------- report
def gap_closed(method: float, source: float, oracle: float) -> float:
    """Share of the source-to-oracle gap a zero-label method closes (nan if the gap is not positive)."""
    gap = oracle - source
    return float((method - source) / gap) if gap > 1e-9 else float("nan")


def paired_rows(lg: pd.DataFrame, a: str, b: str, metric: str, tgt: str, models: list[str], B: int):
    sa = lg[(lg.arm == a) & (lg.target == tgt) & lg.model.isin(models)]
    sb = lg[(lg.arm == b) & (lg.target == tgt) & lg.model.isin(models)]
    x = sa.merge(sb, on=["rep", "model", "seed"], suffixes=("_a", "_b"))
    if x.empty:
        return None
    x["d"] = x[f"{metric}_a"] - x[f"{metric}_b"]
    by = {int(r): g["d"].dropna().values for r, g in x.groupby("rep")}
    by = {r: v for r, v in by.items() if len(v)}
    if len(by) < 2:
        return None
    rm = np.array([v.mean() for v in by.values()])
    bs = stats.hier_bootstrap(by, B=B, seed=0)
    return dict(delta=rm.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), p=stats.ttest_1samp(rm),
                wins=f"{int((rm > 0).sum())}/{len(rm)}")


def stage_report(cfg: dict, B: int = 10000) -> Path:
    fz = load_freeze()
    targets, models = list(fz["targets"]), list(fz["grid"]["models"])
    root = explore_root(cfg)
    conf = load_long(vm_root(cfg) / "results", targets, METRICS)
    exp = load_long(root / "results", targets, METRICS)
    if exp.empty:
        log("[explore] no results yet")
        return root
    dacs = exp[exp.arm == DACS_ARM]
    orc = exp[exp.arm == ORACLE_ARM]
    lg = pd.concat([conf, dacs], ignore_index=True)
    pooled = {m: per_run_pooled(lg, targets, m).assign(target="pooled") for m in METRICS}
    L = ["# POST-FREEZE EXPLORATORY references (not part of the confirmatory claim)", "",
         "Added after records/freeze.json; same sealed halves, replicates, seeds, backbones, validation sets and "
         "scorer as the confirmatory run. Descriptive: replicate-level t-test p and hierarchical-bootstrap 95% CI, "
         "no multiplicity claim.", ""]

    if not dacs.empty:
        L += ["## DACS-style cross-domain mixing baseline", "",
              "| A | B | target | model | metric | delta | 95% CI | p | wins (reps) |",
              "|---|---|---|---|---|---|---|---|---|"]
        pairs = [("target_vm_core_edge", DACS_ARM), (DACS_ARM, "source_core_edge_ccicenc"),
                 (DACS_ARM, "target_pseudo_conf"), (DACS_ARM, "target_vm_cutpaste")]
        for m in ("f1_tol2", "ap_tol2"):
            lgm = pd.concat([lg[["arm", "rep", "model", "seed", "target", m]], pooled[m]], ignore_index=True)
            for a, b in pairs:
                for tgt in targets + ["pooled"]:
                    for mods, lab in [([x], x) for x in models] + [(models, "both")]:
                        r = paired_rows(lgm, a, b, m, tgt, mods, B)
                        if r:
                            L.append(f"| {a} | {b} | {tgt} | {lab} | {m} | {r['delta']:+.4f} | "
                                     f"[{r['lo']:+.4f}, {r['hi']:+.4f}] | {r['p']:.4f} | {r['wins']} |")
        d_meta = [read_json(fp)["dacs"] for fp in (root / "results" / DACS_ARM).glob("*.json")]
        qs = [d["mean_q"] for d in d_meta]
        qe = [d.get("q_early", float("nan")) for d in d_meta]
        ql = [d.get("q_late", float("nan")) for d in d_meta]
        L += ["", f"DACS confidence weight q (conf_tau={d_meta[0]['conf_tau']}): mean={np.mean(qs):.3f}, "
                  f"early={np.nanmean(qe):.3f}, late={np.nanmean(ql):.3f} ({len(qs)} runs)."]

    if not orc.empty:
        L += ["", "## Target-supervised oracle (uses target labels; a ceiling, not a competitor)", "",
              "| target | model | source F1 | VM-UDA F1 | DACS F1 | oracle F1 | VM-UDA gap closed | DACS gap closed |",
              "|---|---|---|---|---|---|---|---|"]
        mean = lambda arm, t, mo, m="f1_tol2": float(lg[(lg.arm == arm) & (lg.target == t) & (lg.model == mo)][m].mean())
        for t in targets:
            for mo in models:
                o = float(orc[(orc.target == t) & (orc.model == mo)]["f1_tol2"].mean())
                s, v = mean("source_core_edge_ccicenc", t, mo), mean("target_vm_core_edge", t, mo)
                d = mean(DACS_ARM, t, mo) if not dacs.empty else float("nan")
                L.append(f"| {t} | {mo} | {s:.4f} | {v:.4f} | {d:.4f} | {o:.4f} | {gap_closed(v, s, o):+.1%} | "
                         f"{gap_closed(d, s, o):+.1%} |")
        L += ["", "| target | model | oracle AP_tol2 | oracle ODS-F1 | n runs |", "|---|---|---|---|---|"]
        for (t, mo), g in orc.groupby(["target", "model"]):
            L.append(f"| {t} | {mo} | {g.ap_tol2.mean():.4f} | {g.ods_f1_tol2.mean():.4f} | {len(g)} |")

    fp = root / "report_explore.md"
    fp.write_text("\n".join(L) + "\n")
    log(f"[explore] report -> {fp}")
    return fp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["run", "worker", "report"])
    ap.add_argument("--config", default="configs/paper/confirm.yaml")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--jobs", default=None)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n_workers", type=int, default=1)
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.stage == "run":
        stage_run(cfg, a.workers)
    elif a.stage == "worker":
        run_worker(cfg, Path(a.jobs), a.worker, a.n_workers)
    else:
        stage_report(cfg, B=int(cfg.get("stats", {}).get("bootstrap", 10000)))


if __name__ == "__main__":
    main()

"""Parallel 5-replicate x 5-seed statistical benchmark for VM-UDA across all 5 cross-datasets.

Evaluates zero-label target adaptation at N=50 across all 5 replicates (rep 0..4), 5 seeds (0..4),
both backbones (mobilenetv3_unet, resnet18_unet), and all 5 external benchmarks
(deepcrack, cfd, cracktree200, ael, gaps384):

  Source-only arms (trained once per rep/model/seed, evaluated on all 5 held-out target tests):
    - source_real
    - source_ccicenc
    - source_core_edge_ccicenc      (TinyUNet + TAESD-Lite CoRe-Edge + CCIC encoder)
    - source_iad_cpl_ccicenc        (Single-engine VAE-free IAD-Coupled + CCIC encoder)

  Target-adaptation arms (zero target labels; 50% source real + 25% source syn + 25% target pool):
    - target_pseudo                 (strong self-training UDA using source_core_edge_ccicenc scorer)
    - target_pseudo_conf            (confidence-filtered PU self-training: ignore uncertain band W=0)
    - target_unvetoed               (exact causal ablation: identical to target_vm_core_edge with W=1)
    - target_vm_negonly             (vetoed clean target backgrounds only, zero synthetic cracks)
    - target_vm_cutpaste            (cut-paste source cracks onto target patches + identical veto W)
    - target_vm_core_edge           (CoRe-Edge + calibrated pixelwise veto mask W_pure)
    - target_vm_iad                 (VAE-free IAD-Coupled + calibrated pixelwise veto mask W_pure)

Usage (after Phase 4 and Phase 5 finish, ~30-35 min on 2x Quadro RTX 5000 with 6 workers):
  python -m paper.vm_uda_eval run --config configs/paper/iad.yaml --workers 6
  cat experiments/paper/vm_uda/report_vm_uda.md
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from . import evalsets, grid, heldout, stats
from .breakthrough_probe import (build_veto_supervision, build_vm_target_pool, ensure_source_scorer,
                                 harvest_veto_target_patches, train_and_eval_vm)
from .common import (load_config, load_script, log, manifests_dir, read_json, read_manifest_csv, read_mask_256,
                     read_rgb_256, save_npz_atomic, work_dir, write_json)
from .core_edge_adapt import get_target_split, train_and_eval
from .generator import gen_dir
from .iad_student import train_iad
from .pools import load_pool
from .run import _run_parallel, build_pool
from .seg import build_net, predict

DEFAULT_TARGETS = ["deepcrack", "cfd", "cracktree200", "ael", "gaps384"]
SOURCE_ARMS = [
    ("source_real", "imagenet", None),
    ("source_ccicenc", "ccic", None),
    ("source_core_edge_ccicenc", "ccic", "core_edge"),
    ("source_iad_cpl_ccicenc", "ccic", "iad_cpl"),
]
TARGET_ARMS = [
    ("target_pseudo", "ccic", "core_edge", "pseudo"),
    ("target_pseudo_conf", "ccic", "core_edge", "pseudo_conf"),
    ("target_unvetoed", "ccic", "core_edge", "unvetoed"),
    ("target_vm_negonly", "ccic", "core_edge", "vm_negonly"),
    ("target_vm_cutpaste", "ccic", "core_edge", "vm_cutpaste"),
    ("target_vm_core_edge", "ccic", "core_edge", "vm_core"),
    ("target_vm_iad", "ccic", "iad_cpl", "vm_iad"),
]


def vm_root(cfg: dict) -> Path:
    p = work_dir(cfg) / "vm_uda"
    p.mkdir(parents=True, exist_ok=True)
    return p


def job_result_fp(root: Path, job: dict) -> Path:
    return root / "results" / job["arm"] / f"{job['name']}.json"


@torch.no_grad()
def _build_pseudo_pool_from_scorer(cfg: dict, scorer_ck_fp: Path, adapt_pairs: list[tuple[Path, Path]], out_fp: Path,
                                   conf_out_fp: Path | None = None, tau_veto: float = 0.20, dilate_px: int = 4,
                                   tau_pos: float = 0.80, roi_paths: list | None = None):
    """Build standard self-training UDA pool + confidence-filtered PU self-training pool."""
    need_std = not out_fp.exists()
    need_conf = conf_out_fp is not None and not conf_out_fp.exists()
    if not (need_std or need_conf):
        return
    ck = torch.load(scorer_ck_fp, map_location="cpu", weights_only=False)
    net = build_net(ck["model"], ck["encoder"], cfg).to("cuda")
    net.load_state_dict(ck["state"])
    net.eval()
    xs = np.stack([read_rgb_256(ip) for ip, _ in adapt_pairs])
    P = predict(net, torch.from_numpy(xs)).float().numpy()
    # Sealed Stone331: no supervision off the stone surface (input ROI masks, no crack labels).
    on = np.ones(P.shape, bool) if roi_paths is None else np.stack(
        [np.ones(P.shape[1:], bool) if r is None else _roi_256(r) for r in roi_paths])
    if need_std:
        ys = ((P >= float(ck["thr"])) & on).astype(np.uint8) * 255
        ws = np.where(on, 255, 0).astype(np.uint8)
        save_npz_atomic(out_fp, imgs=xs, y_pure=ys, w_pure=ws)
    if need_conf:
        yc, wc = build_pseudo_conf_arrays(P, tau_veto=tau_veto, dilate_px=dilate_px, tau_pos=tau_pos)
        save_npz_atomic(conf_out_fp, imgs=xs, y_pure=np.where(on, yc, 0).astype(np.uint8),
                        w_pure=np.where(on, wc, 0).astype(np.uint8))
    del net
    torch.cuda.empty_cache()


def build_pseudo_conf_arrays(
    p_src_batch: np.ndarray,
    tau_veto: float = 0.20,
    dilate_px: int = 4,
    tau_pos: float = 0.80,
    max_veto_quantile: float = 0.90,
) -> tuple[np.ndarray, np.ndarray]:
    """Confidence-filtered self-training: Y=1 at P>=tau_pos, Y=0 outside dilated veto, W=0 in between."""
    zero_u8 = np.zeros(p_src_batch.shape[1:], np.uint8)
    zero_hole = np.zeros(p_src_batch.shape[1:], np.float32)
    ys, ws = [], []
    for p in p_src_batch:
        y, w = build_veto_supervision(
            zero_u8, zero_hole, p.astype(np.float32),
            tau_veto=tau_veto, dilate_px=dilate_px, tau_pos=tau_pos,
            max_veto_quantile=max_veto_quantile,
        )
        ys.append(y); ws.append(w)
    return np.stack(ys), np.stack(ws)


def build_vm_negonly_pool(
    bg_imgs_u8: np.ndarray,
    bg_psrc: np.ndarray,
    out_fp: Path,
    tau_veto: float = 0.20,
    dilate_px: int = 4,
    max_veto_quantile: float = 0.90,
):
    """Vetoed clean target backgrounds only (Y=0 on clean surface, W=0 on suspected cracks, zero syn cracks)."""
    if out_fp.exists():
        return
    zero_u8 = np.zeros(bg_imgs_u8.shape[1:3], np.uint8)
    zero_hole = np.zeros(bg_imgs_u8.shape[1:3], np.float32)
    ys, ws = [], []
    for p in bg_psrc:
        y, w = build_veto_supervision(
            zero_u8, zero_hole, p.astype(np.float32),
            tau_veto=tau_veto, dilate_px=dilate_px, tau_pos=None,
            max_veto_quantile=max_veto_quantile,
        )
        ys.append(y); ws.append(w)
    save_npz_atomic(out_fp, imgs=bg_imgs_u8.astype(np.uint8), y_pure=np.stack(ys), w_pure=np.stack(ws))


def build_vm_cutpaste_pool(
    real_x: np.ndarray,
    real_y: np.ndarray,
    bg_imgs_u8: np.ndarray,
    bg_psrc: np.ndarray,
    out_fp: Path,
    n_samples: int,
    seed: int,
    tau_veto: float = 0.20,
    dilate_px: int = 4,
    max_veto_quantile: float = 0.90,
):
    """Cut-paste source cracks onto harvested target patches with the exact same pixelwise veto mask."""
    if out_fp.exists():
        return
    s28 = load_script("28_seg_shootout.py", "s28_seg")
    rng = np.random.default_rng(seed)
    xs, ys, ws = [], [], []
    for _ in range(n_samples):
        kb = int(rng.integers(len(bg_imgs_u8)))
        bg = bg_imgs_u8[kb]
        ps = bg_psrc[kb].astype(np.float32)
        if rng.random() < 0.5:
            bg = bg[:, ::-1].copy()
            ps = ps[:, ::-1].copy()
        kr = int(rng.integers(len(real_x)))
        im, mk = real_x[kr], real_y[kr]
        if rng.random() < 0.5:
            im, mk = im[:, ::-1].copy(), mk[:, ::-1].copy()
        syn_u8, mk_out = s28.cutpaste_pair(im, mk, bg)
        mk_u8 = (mk_out > 0).astype(np.uint8)
        y_u8, w_u8 = build_veto_supervision(
            mk_u8 * 255, mk_u8.astype(np.float32), ps,
            tau_veto=tau_veto, dilate_px=dilate_px, tau_pos=None,
            max_veto_quantile=max_veto_quantile,
        )
        xs.append(syn_u8); ys.append(y_u8); ws.append(w_u8)
    save_npz_atomic(out_fp, imgs=np.stack(xs), y_pure=np.stack(ys), w_pure=np.stack(ws))


def _roi_256(fp) -> np.ndarray:
    return np.asarray(Image.open(fp).convert("L").resize((256, 256), Image.NEAREST)) > 127


SEALED_SPLIT_SEED = 2026
SEALED_OFFSETS = {"crkwh100": 1, "crackls315": 2, "stone331": 3}


def sealed_group_split(rows: list[dict], seed: int, frac: float = 0.5) -> tuple[list[int], list[int]]:
    """50/50 adapt/test split by scene group (CrackLS315 views of one scene never cross)."""
    groups = sorted({str(r["group"]) for r in rows})
    perm = [groups[int(i)] for i in np.random.default_rng(seed).permutation(len(groups))]
    k = max(1, min(len(perm) - 1, int(round(len(perm) * frac))))
    a_groups = set(perm[:k])
    adapt = [i for i, r in enumerate(rows) if str(r["group"]) in a_groups]
    test = [i for i, r in enumerate(rows) if str(r["group"]) not in a_groups]
    return adapt, test


def _sealed_target(cfg: dict, root: Path, target: str):
    """Sealed held-out target: unseal (needs records/freeze.json), split by scene group, cache the test set
    with its ROI. Adaptation reads only the unlabelled adapt images (GT paths feed the post-hoc audit only)."""
    freeze = read_json(heldout.FREEZE) if heldout.FREEZE.exists() else {}
    imgs, masks, rois = heldout.load_sealed(cfg, target)  # raises while sealed
    cdir = work_dir(cfg) / "cache" / "heldout_sealed"
    rows = read_json(cdir / f"{target}_pairs.json")
    names = [str(k) for k in np.load(cdir / f"{target}.npz")["names"]]
    if [r["key"] for r in rows] != names or len(rows) != len(imgs):
        raise RuntimeError(f"{target}: pairs.json and cache disagree")
    adapt_idx, test_idx = sealed_group_split(rows, int(freeze.get("split_seed", SEALED_SPLIT_SEED))
                                             + SEALED_OFFSETS[target])
    ga = {rows[i]["group"] for i in adapt_idx}
    if ga & {rows[i]["group"] for i in test_idx}:
        raise RuntimeError(f"{target}: scene group leakage between adapt and test")
    ev_fp = root / "evalsets" / f"{target}_test.npz"
    if not ev_fp.exists():
        save_npz_atomic(ev_fp, imgs=imgs[test_idx], masks=masks[test_idx], roi=rois[test_idx])
        write_json(root / "evalsets" / f"{target}_split.json",
                   dict(adapt=[rows[i]["key"] for i in adapt_idx], test=[rows[i]["key"] for i in test_idx],
                        n_adapt_groups=len(ga),
                        mask_key=freeze.get("mask_key") or freeze.get("data", {}).get("mask_key")))
        log(f"[vm-eval] cached SEALED {target}_test: {len(test_idx)} imgs, adapt {len(adapt_idx)}")
    adapt_pairs = [(Path(rows[i]["img"]), Path(rows[i]["gt"])) for i in adapt_idx]
    roi_paths = [Path(rows[i]["roi"]) if rows[i].get("roi") else None for i in adapt_idx]
    return adapt_pairs, ev_fp, (roi_paths if any(r is not None for r in roi_paths) else None)


def _ensure_heldout_target_eval(cfg: dict, root: Path, target: str):
    """Returns (adapt_pairs, test_npz, adapt_roi_paths or None)."""
    if target in heldout.NAMES:
        return _sealed_target(cfg, root, target)
    adapt_pairs, test_pairs = get_target_split(cfg, target)
    ev_fp = root / "evalsets" / f"{target}_test.npz"
    if not ev_fp.exists():
        tx = np.stack([read_rgb_256(a) for a, _ in test_pairs])
        ty = np.stack([evalsets.read_gt_256(b) for _, b in test_pairs])
        save_npz_atomic(ev_fp, imgs=tx, masks=ty)
        log(f"[vm-eval] cached {target}_test: {len(test_pairs)} held-out pairs ({ty.mean() * 100:.2f}% crack px)")
    return adapt_pairs, ev_fp, None


def build_jobs(cfg: dict, reps: list[int], n: int, seeds: list[int], models: list[str],
               targets: list[str], arms: list[str] | None = None) -> list[dict]:
    keep = (lambda a: True) if not arms else (lambda a: a in set(arms))
    jobs = []
    for rep in reps:
        for model in models:
            for seed in seeds:
                for arm, enc, src_pool_name in SOURCE_ARMS:
                    if not keep(arm):
                        continue
                    jobs.append(dict(
                        kind="source", arm=arm, target="all", rep=int(rep), n=int(n),
                        model=model, encoder=enc, seed=int(seed), src_pool=src_pool_name,
                        targets=list(targets),
                        name=f"{arm}__rep{rep}__N{n}__{model}__s{seed}",
                    ))
        for tgt in targets:
            for model in models:
                for seed in seeds:
                    for arm, enc, src_pool_name, tgt_kind in TARGET_ARMS:
                        if not keep(arm):
                            continue
                        jobs.append(dict(
                            kind="target", arm=arm, target=tgt, rep=int(rep), n=int(n),
                            model=model, encoder=enc, seed=int(seed), src_pool=src_pool_name,
                            tgt_kind=tgt_kind,
                            name=f"{arm}__{tgt}__rep{rep}__N{n}__{model}__s{seed}",
                        ))
    return jobs


def stage_prepare(cfg: dict, reps: list[int], n: int, targets: list[str], n_pool: int = 500, sigma_d: float = 4.0):
    """Build held-out target test sets, replicate source scorers, and all target veto/pseudo pools."""
    root = vm_root(cfg)
    adapt_by_tgt, roi_by_tgt = {}, {}
    for tgt in targets:
        adapt_pairs, _, roi_paths = _ensure_heldout_target_eval(cfg, root, tgt)
        adapt_by_tgt[tgt] = adapt_pairs
        roi_by_tgt[tgt] = roi_paths

    audit_rows = []
    for rep in reps:
        # Ensure IAD student exists (no-op if Phase 5 already ran) and reuse Phase 4/5 pool specs
        gdir = gen_dir(cfg, "ours", rep, n)
        train_iad(cfg, gdir, name="iad", rep=rep, n=n)
        ce_spec = build_pool(cfg, "core_edge", rep, n)
        iad_spec = build_pool(cfg, "iad_cpl", rep, n)
        ce_x, ce_y, ce_sc = load_pool(ce_spec)
        src_cf_pool = (torch.from_numpy(ce_x), torch.from_numpy(ce_y), ce_sc)

        vx, vy = evalsets.load(cfg, f"val_rep{rep}")
        tr_df = read_manifest_csv(manifests_dir(cfg) / f"rep{rep}" / f"train_N{n}.csv")
        rx_np = np.stack([read_rgb_256(p) for p in tr_df["filepath"]])
        ry_np = np.stack([read_mask_256(p) for p in tr_df["mask_filepath"]])
        rx = torch.from_numpy(rx_np)
        ry = torch.from_numpy(ry_np)

        scorer_ck = ensure_source_scorer(
            cfg, root, rep, n, rx, ry, torch.from_numpy(vx), torch.from_numpy(vy), src_cf_pool
        )

        for tgt in targets:
            bgs, psrc, vmeta = harvest_veto_target_patches(
                cfg, scorer_ck, tgt, adapt_by_tgt[tgt], root / "veto_bgs" / f"rep{rep}",
                roi_paths=roi_by_tgt[tgt],
            )
            audit_rows.append(dict(rep=rep, n=n, **vmeta))
            pdir = root / "pools" / f"rep{rep}_N{n}"
            tv, dp, tp = float(vmeta["tau_veto"]), int(vmeta["dilate_px"]), float(vmeta["tau_pos"])

            # 1) Strong self-training pseudo pool + confidence-filtered PU self-training pool
            _build_pseudo_pool_from_scorer(
                cfg, scorer_ck, adapt_by_tgt[tgt], pdir / f"{tgt}_pseudo.npz",
                conf_out_fp=pdir / f"{tgt}_pseudo_conf.npz", tau_veto=tv, dilate_px=dp, tau_pos=tp,
                roi_paths=roi_by_tgt[tgt],
            )

            # 2) Vetoed clean target backgrounds only (no synthetic cracks)
            build_vm_negonly_pool(bgs, psrc, pdir / f"{tgt}_vm_negonly.npz", tau_veto=tv, dilate_px=dp)

            # 3) Cut-paste source cracks onto target patches + identical veto mask
            build_vm_cutpaste_pool(
                rx_np, ry_np, bgs, psrc, pdir / f"{tgt}_vm_cutpaste.npz",
                n_samples=n_pool, seed=910 + 100 * rep + n, tau_veto=tv, dilate_px=dp,
            )

            # 4) CoRe-Edge target pool (used by both target_vm_core_edge and W=1 target_unvetoed)
            build_vm_target_pool(
                gdir, bgs, psrc, pdir / f"{tgt}_vm_core_edge.npz", n_pool, seed=900 + 100 * rep + n,
                generator_kind="core_edge", sigma_d=sigma_d, tau_veto=tv, dilate_px=dp, tau_pos=tp,
            )

            # 5) VAE-free IAD-Coupled target pool
            build_vm_target_pool(
                gdir, bgs, psrc, pdir / f"{tgt}_vm_iad.npz", n_pool, seed=950 + 100 * rep + n,
                generator_kind="iad", sigma_d=sigma_d, tau_veto=tv, dilate_px=dp, tau_pos=tp, coupled=True,
            )
            _ = iad_spec  # ensured present for worker runs

    pd.DataFrame(audit_rows).to_csv(root / "veto_audit.csv", index=False)
    log(f"[vm-eval] prepared {len(reps)} reps x {len(targets)} targets -> {root / 'veto_audit.csv'}")


def run_worker(cfg: dict, jobs_fp: Path, worker: int, n_workers: int):
    root = vm_root(cfg)
    jobs = [json.loads(l) for l in open(jobs_fp) if l.strip()]
    mine = [j for i, j in enumerate(jobs) if i % n_workers == worker]
    todo = [j for j in mine if not job_result_fp(root, j).exists()]
    log(f"[vm-worker {worker}/{n_workers}] {len(todo)} to run ({len(mine) - len(todo)} cached)")
    if not todo:
        return

    c5_x, c5_y = evalsets.load(cfg, "crack500_test")
    c5_eval = (torch.from_numpy(c5_x), torch.from_numpy(c5_y))
    tgt_eval_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    val_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    train_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
    src_pool_cache: dict[tuple[str, int, int], tuple[torch.Tensor, torch.Tensor, float]] = {}

    def get_tgt_eval(tgt: str):
        if tgt not in tgt_eval_cache:
            z = np.load(root / "evalsets" / f"{tgt}_test.npz")
            ev = (torch.from_numpy(z["imgs"]), torch.from_numpy(z["masks"]))
            if "roi" in z.files:  # sealed target -> scored with seg.scores_sealed (ROI, ap_tol2)
                ev = ev + (torch.from_numpy(z["roi"]),)
            tgt_eval_cache[tgt] = ev
        return tgt_eval_cache[tgt]

    def get_val(rep: int):
        if rep not in val_cache:
            vx, vy = evalsets.load(cfg, f"val_rep{rep}")
            val_cache[rep] = (torch.from_numpy(vx), torch.from_numpy(vy))
        return val_cache[rep]

    def get_train(rep: int, n: int):
        key = (rep, n)
        if key not in train_cache:
            tr_df = read_manifest_csv(manifests_dir(cfg) / f"rep{rep}" / f"train_N{n}.csv")
            train_cache[key] = (
                torch.from_numpy(np.stack([read_rgb_256(p) for p in tr_df["filepath"]])),
                torch.from_numpy(np.stack([read_mask_256(p) for p in tr_df["mask_filepath"]])),
            )
        return train_cache[key]

    def get_src_pool(pool_name: str, rep: int, n: int):
        key = (pool_name, rep, n)
        if key not in src_pool_cache:
            spec = grid.pool_spec_path(cfg, pool_name, rep, n)
            sx, sy, sc = load_pool(spec)
            src_pool_cache[key] = (torch.from_numpy(sx), torch.from_numpy(sy), sc)
        return src_pool_cache[key]

    # Sort so adjacent jobs reuse the same target pool in RAM
    last_tkey, cur_tpool = None, None
    for j in sorted(todo, key=lambda x: (x["kind"], x["rep"], x["target"], x.get("tgt_kind", ""))):
        rep, n = j["rep"], j["n"]
        rx, ry = get_train(rep, n)
        vx, vy = get_val(rep)
        out_fp = job_result_fp(root, j)
        if j["kind"] == "source":
            evals = {"crack500_test": c5_eval}
            for tgt in j["targets"]:
                evals[tgt] = get_tgt_eval(tgt)
            sp = get_src_pool(j["src_pool"], rep, n) if j["src_pool"] else None
            train_and_eval(cfg, out_fp, rx, ry, vx, vy, evals, j["model"], j["encoder"], j["seed"], sp, meta=j)
        else:
            tgt = j["target"]
            tk = j["tgt_kind"]
            tkey = (rep, n, tgt, tk)
            if tkey != last_tkey:
                pdir = root / "pools" / f"rep{rep}_N{n}"
                if tk == "pseudo":
                    z = np.load(pdir / f"{tgt}_pseudo.npz")
                    cur_tpool = (torch.from_numpy(z["imgs"]), torch.from_numpy(z["y_pure"]), torch.from_numpy(z["w_pure"]))
                elif tk == "pseudo_conf":
                    z = np.load(pdir / f"{tgt}_pseudo_conf.npz")
                    cur_tpool = (torch.from_numpy(z["imgs"]), torch.from_numpy(z["y_pure"]), torch.from_numpy(z["w_pure"]))
                elif tk == "vm_negonly":
                    z = np.load(pdir / f"{tgt}_vm_negonly.npz")
                    cur_tpool = (torch.from_numpy(z["imgs"]), torch.from_numpy(z["y_pure"]), torch.from_numpy(z["w_pure"]))
                elif tk == "vm_cutpaste":
                    z = np.load(pdir / f"{tgt}_vm_cutpaste.npz")
                    cur_tpool = (torch.from_numpy(z["imgs"]), torch.from_numpy(z["y_pure"]), torch.from_numpy(z["w_pure"]))
                elif tk == "unvetoed":
                    z = np.load(pdir / f"{tgt}_vm_core_edge.npz")
                    w_ones = np.full_like(z["w_pure"], 255)
                    cur_tpool = (torch.from_numpy(z["imgs"]), torch.from_numpy(z["y_pure"]), torch.from_numpy(w_ones))
                elif tk == "vm_core":
                    z = np.load(pdir / f"{tgt}_vm_core_edge.npz")
                    cur_tpool = (torch.from_numpy(z["imgs"]), torch.from_numpy(z["y_pure"]), torch.from_numpy(z["w_pure"]))
                elif tk == "vm_iad":
                    z = np.load(pdir / f"{tgt}_vm_iad.npz")
                    cur_tpool = (torch.from_numpy(z["imgs"]), torch.from_numpy(z["y_pure"]), torch.from_numpy(z["w_pure"]))
                else:
                    raise ValueError(tk)
                last_tkey = tkey
            sp = get_src_pool(j["src_pool"], rep, n)
            evals = {"crack500_test": c5_eval, tgt: get_tgt_eval(tgt)}
            train_and_eval_vm(cfg, out_fp, rx, ry, vx, vy, evals, j["model"], j["encoder"], j["seed"],
                              sp, cur_tpool, meta=j)


def stage_report(cfg: dict, targets: list[str], n: int = 50, B: int = 10000) -> Path:
    """Collect all finished JSONs and compute 5-replicate paired t-test + 10k bootstrap + Holm."""
    root = vm_root(cfg)
    rows = []
    for fp in sorted((root / "results").glob("*/*.json")):
        r = read_json(fp)
        m = r["meta"]
        row = dict(
            arm=m["arm"], kind=m["kind"], target=m["target"], rep=int(m["rep"]), n=int(m["n"]),
            model=m["model"], seed=int(m["seed"]), val_dice=float(r["val_dice"]),
            **{"crack500_test.dice": float(r["test"]["crack500_test"]["dice"])},
        )
        for ds, sc in r["test"].items():
            if ds != "crack500_test":
                row[f"{ds}.f1_tol2"] = float(sc["f1_tol2"])
                row[f"{ds}.dice"] = float(sc["dice"])
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(root / "results.csv", index=False)

    comp_specs = [
        ("V1_vm_core_vs_source_core", "vm_target", "target_vm_core_edge", "source_core_edge_ccicenc"),
        ("V2_vm_core_vs_pseudo", "vm_target", "target_vm_core_edge", "target_pseudo"),
        ("V3_vm_core_vs_unvetoed", "vm_ablation", "target_vm_core_edge", "target_unvetoed"),
        ("V4_vm_iad_vs_source_iad", "vm_target", "target_vm_iad", "source_iad_cpl_ccicenc"),
        ("V5_vm_iad_vs_pseudo", "vm_target", "target_vm_iad", "target_pseudo"),
        ("V6_vm_iad_vs_unvetoed", "vm_ablation", "target_vm_iad", "target_unvetoed"),
        ("V7_vm_core_vs_cutpaste", "vm_controls", "target_vm_core_edge", "target_vm_cutpaste"),
        ("V8_vm_core_vs_negonly", "vm_controls", "target_vm_core_edge", "target_vm_negonly"),
        ("V9_vm_core_vs_pseudo_conf", "vm_controls", "target_vm_core_edge", "target_pseudo_conf"),
        ("V10_vm_iad_vs_cutpaste", "vm_controls", "target_vm_iad", "target_vm_cutpaste"),
        ("V11_vm_iad_vs_negonly", "vm_controls", "target_vm_iad", "target_vm_negonly"),
        ("V12_vm_iad_vs_pseudo_conf", "vm_controls", "target_vm_iad", "target_pseudo_conf"),
    ]
    ret_specs = [
        ("R1_vm_core_c5_retention", "vm_retention", "target_vm_core_edge", "source_core_edge_ccicenc"),
        ("R2_vm_iad_c5_retention", "vm_retention", "target_vm_iad", "source_iad_cpl_ccicenc"),
    ]

    comp_rows = []
    for tgt in targets:
        sub = df[(df.target == "all") | (df.target == tgt)]
        col = f"{tgt}.f1_tol2"
        for cname, fam, arm_a, arm_b in comp_specs:
            comp_rows.extend(stats.compare(
                sub, dict(name=f"{cname}_{tgt}", family=fam, a=arm_a, b=arm_b, metric=col, n_levels=[n]), B=B
            ))
        for cname, fam, arm_a, arm_b in ret_specs:
            comp_rows.extend(stats.compare(
                sub, dict(name=f"{cname}_{tgt}", family=fam, a=arm_a, b=arm_b,
                          metric="crack500_test.dice", n_levels=[n]), B=B
            ))

    res = pd.DataFrame(comp_rows)
    if not res.empty:
        res["p_holm"] = np.nan
        for _, idx in res.groupby("family").groups.items():
            ok = res.loc[idx, "p"].notna()
            if ok.any():
                res.loc[ok[ok].index, "p_holm"] = stats.holm(res.loc[ok[ok].index, "p"])
    res.to_csv(root / "comparisons.csv", index=False)

    # Build Markdown report
    lines = ["# 5-Replicate VM-UDA Statistical Report (All 5 Cross-Datasets)", ""]
    audit_fp = root / "veto_audit.csv"
    if audit_fp.exists():
        au = pd.read_csv(audit_fp)
        ag = au.groupby("target")[[
            "tau_veto", "certified_clean_area_pct", "posthoc_patches_with_any_crack_frac",
            "posthoc_veto_recall_on_gt_cracks", "posthoc_unvetoed_crack_poison_pct"
        ]].mean().reset_index()
        lines += [
            "## 1. Calibrated Veto Audit (Mean Across 5 Replicates)",
            "",
            "| target | tau_veto | clean_area % | patches_w_gt_crack | veto_recall | residual_poison % |",
            "|---|---|---|---|---|---|",
        ]
        for r in ag.itertuples():
            lines.append(f"| {r.target} | {r.tau_veto:.3f} | {r.certified_clean_area_pct:.2f}% | "
                         f"{r.posthoc_patches_with_any_crack_frac:.3f} | {r.posthoc_veto_recall_on_gt_cracks:.3f} | "
                         f"{r.posthoc_unvetoed_crack_poison_pct:.4f}% |")
        lines.append("")

    if not res.empty:
        lines += [
            "## 2. Paired 5-Replicate Comparisons (10,000-Resample Hierarchical Bootstrap + Holm)",
            "",
            "| comparison | A | B | model | metric | delta | 95% CI | p | p (Holm) | wins |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in res.itertuples():
            lines.append(f"| {r.comparison} | {r.a} | {r.b} | {r.model} | {r.metric} | {r.delta:+.4f} | "
                         f"[{r.ci_lo:+.4f}, {r.ci_hi:+.4f}] | {r.p:.4f} | {r.p_holm:.4f} | {r.wins}/{r.n_pairs} |")

    desc_rows = []
    for tgt in targets:
        col = f"{tgt}.f1_tol2"
        sub = df[(df.target == "all") | (df.target == tgt)]
        if col not in sub.columns:
            continue
        g = sub.groupby(["model", "arm"]).agg(
            f1_mean=(col, "mean"), f1_sd=(col, "std"),
            c5_mean=("crack500_test.dice", "mean"), n_runs=(col, "count")
        ).reset_index()
        lines += [
            "",
            f"## 3. `{tgt}` Held-Out F1@tol2 & CRACK500 Retention (Mean +/- SD over Replicates x Seeds)",
            "",
            "| model | arm | target F1@tol2 | crack500 Dice | n runs |",
            "|---|---|---|---|---|",
        ]
        for r in g.sort_values(["model", "f1_mean"], ascending=[True, False]).itertuples():
            sd = 0.0 if np.isnan(r.f1_sd) else r.f1_sd
            lines.append(f"| {r.model} | {r.arm} | {r.f1_mean:.4f} +/- {sd:.4f} | {r.c5_mean:.4f} | {r.n_runs} |")
            desc_rows.append(dict(target=tgt, model=r.model, arm=r.arm, f1_mean=r.f1_mean, f1_sd=sd,
                                  c5_mean=r.c5_mean, n_runs=int(r.n_runs)))
    pd.DataFrame(desc_rows).to_csv(root / "descriptive.csv", index=False)

    rep_fp = root / "report_vm_uda.md"
    rep_fp.write_text("\n".join(lines) + "\n")
    log(f"[vm-eval] wrote {rep_fp} ({len(df)} total runs, {len(res)} comparison cells)")
    return rep_fp


def stage_report_ext(cfg: dict, targets: list[str], n: int = 50, B: int = 10000,
                     dev_reps: tuple[int, ...] = (0,)) -> Path:
    """Supplementary analysis (no retraining), labelled as such in the report.

    * threshold-free AP next to F1@tol2 (is the gain calibration or features?)
    * sensitivity: excludes the development replicate(s) used while designing VM-UDA v2
    * pooled endpoint: per (arm, rep, model, seed) mean over the external targets
    """
    root = vm_root(cfg)
    long_rows = []
    for fp in sorted((root / "results").glob("*/*.json")):
        r = read_json(fp)
        m = r["meta"]
        for ds, sc in r["test"].items():
            if ds == "crack500_test" or ds not in targets:
                continue
            long_rows.append(dict(arm=m["arm"], rep=int(m["rep"]), n=int(m["n"]), model=m["model"],
                                  seed=int(m["seed"]), target=ds, f1_tol2=float(sc["f1_tol2"]),
                                  ap=float(sc["ap"]) if sc.get("ap") is not None else np.nan))
    lg = pd.DataFrame(long_rows)
    if lg.empty:
        log("[vm-eval] no results for report_ext")
        return root
    key = ["arm", "rep", "n", "model", "seed"]
    wide = lg.pivot_table(index=key, columns="target", values=["f1_tol2", "ap"]).reset_index()
    wide.columns = [c[0] if not c[1] else f"{c[1]}.{c[0]}" for c in wide.columns]
    # pooled only where an arm has all targets for that (rep, model, seed)
    for met in ("f1_tol2", "ap"):
        cols = [f"{t}.{met}" for t in targets if f"{t}.{met}" in wide.columns]
        wide[f"pooled.{met}"] = wide[cols].mean(axis=1, skipna=False)

    pairs = [
        ("target_vm_core_edge", "source_core_edge_ccicenc"),
        ("target_vm_core_edge", "target_pseudo"),
        ("target_vm_core_edge", "target_unvetoed"),
        ("target_vm_iad", "source_iad_cpl_ccicenc"),
        ("target_vm_iad", "target_pseudo"),
        ("target_vm_iad", "target_unvetoed"),
        ("target_vm_iad", "target_vm_core_edge"),
        ("source_core_edge_ccicenc", "source_ccicenc"),
        ("target_pseudo", "source_core_edge_ccicenc"),
    ]
    pairs += [(a, b) for a, b in [("target_vm_core_edge", "target_vm_cutpaste"),
                                  ("target_vm_core_edge", "target_vm_negonly"),
                                  ("target_vm_core_edge", "target_pseudo_conf"),
                                  ("target_vm_iad", "target_vm_cutpaste"),
                                  ("target_vm_iad", "target_vm_negonly"),
                                  ("target_vm_iad", "target_pseudo_conf"),
                                  ("target_vm_core_edge", "target_vm_procedural")]
              if b in set(wide.arm)]
    rows = []
    for subset, df in (("all_reps", wide), ("excl_dev_reps", wide[~wide.rep.isin(dev_reps)])):
        for a, b in pairs:
            for tgt in targets + ["pooled"]:
                for met in ("f1_tol2", "ap"):
                    rows.extend(dict(subset=subset, **x) for x in stats.compare(
                        df, dict(name=f"{tgt}", family=f"{subset}_{met}", a=a, b=b,
                                 metric=f"{tgt}.{met}", n_levels=[n]), B=B))
    res = pd.DataFrame(rows)
    res.to_csv(root / "comparisons_ext.csv", index=False)
    lines = ["# VM-UDA supplementary analysis (NOT part of the committed V1-V6 plan)", "",
             f"Development replicate(s) excluded in `excl_dev_reps`: {list(dev_reps)}. "
             "`pooled` = mean over the external targets per run. Holm is not applied here.", "",
             "| subset | A | B | target | model | metric | delta | 95% CI | p | wins |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in res.itertuples():
        lines.append(f"| {r.subset} | {r.a} | {r.b} | {r.comparison} | {r.model} | {r.metric.split('.')[-1]} | "
                     f"{r.delta:+.4f} | [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}] | {r.p:.4f} | {r.wins}/{r.n_pairs} |")
    fp = root / "report_vm_uda_ext.md"
    fp.write_text("\n".join(lines) + "\n")
    log(f"[vm-eval] wrote {fp} ({len(res)} cells)")
    return fp


def stage_run(cfg: dict, reps: list[int], n: int, seeds: list[int], models: list[str],
              targets: list[str], workers: int):
    t0 = time.time()
    stage_prepare(cfg, reps, n, targets)
    root = vm_root(cfg)
    jobs = build_jobs(cfg, reps, n, seeds, models, targets)
    jobs_fp = root / "jobs.jsonl"
    with open(jobs_fp, "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    todo = [j for j in jobs if not job_result_fp(root, j).exists()]
    k = max(1, min(int(workers), len(todo) or 1))
    log(f"[vm-eval] {len(jobs)} total jobs, {len(todo)} to run on {k} workers")
    if todo:
        cmds = [[sys.executable, "-m", "paper.vm_uda_eval", "worker", "--config", cfg["_path"],
                 "--jobs", str(jobs_fp), "--worker", str(i), "--n_workers", str(k)] for i in range(k)]
        _run_parallel(cmds, k, root / "logs",
                      progress=lambda: sum(job_result_fp(root, j).exists() for j in jobs),
                      total=len(jobs),
                      cfg_env={"PAPER_EVAL_BATCH": cfg["seg"].get("eval_batch", 64)})
    stage_report(cfg, targets, n=n, B=int(cfg.get("stats", {}).get("bootstrap", 10000)))
    stage_report_ext(cfg, targets, n=n, B=int(cfg.get("stats", {}).get("bootstrap", 10000)))
    write_json(root / "last_run.json", dict(seconds=round(time.time() - t0, 1), finished=time.ctime(),
                                            reps=reps, n=n, seeds=seeds, targets=targets))
    log(f"[vm-eval] finished in {(time.time() - t0) / 60:.1f} min")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["run", "prepare", "worker", "report", "report_ext"])
    ap.add_argument("--config", default="configs/paper/iad.yaml")
    ap.add_argument("--reps", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--models", nargs="+", default=["mobilenetv3_unet", "resnet18_unet"])
    ap.add_argument("--targets", nargs="+", default=DEFAULT_TARGETS)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--jobs", default=None)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--n_workers", type=int, default=1)
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.stage == "run":
        stage_run(cfg, a.reps, a.n, a.seeds, a.models, a.targets, a.workers)
    elif a.stage == "prepare":
        stage_prepare(cfg, a.reps, a.n, a.targets)
    elif a.stage == "worker":
        run_worker(cfg, Path(a.jobs), a.worker, a.n_workers)
    elif a.stage == "report":
        stage_report(cfg, a.targets, n=a.n, B=int(cfg.get("stats", {}).get("bootstrap", 10000)))
    elif a.stage == "report_ext":
        stage_report_ext(cfg, a.targets, n=a.n, B=int(cfg.get("stats", {}).get("bootstrap", 10000)))


if __name__ == "__main__":
    main()

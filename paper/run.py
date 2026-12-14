"""Orchestrator. Every stage is resumable; re-running skips finished work.

    python -m paper.run <stage> --config configs/paper/<profile>.yaml [--phase P]

Stages
  splits     replicate label subsets + validation sets       (Phase 0)
  audit      leakage audit (re-run after generators to cover background pools)
  evalsets   cache CRACK500 test/val and cross-dataset sets
  ccic       CCIC-pretrained encoders for the 'ccic' encoder control
  generators retrain the generator chain for every run a phase needs
  adv        adversarial one-step students (Phase 2.2)
  sd         Stable Diffusion inpainting + LoRA baseline (Phase 3)
  pools      synthetic + control pools and pool specs
  seg        segmentation jobs (parallel workers)
  collect    flatten results into <work>/results.csv
  stats      preregistered comparisons, Holm, TOST, gate report
  quality    quality-vs-utility analysis (Phase 5)
  phase      generators -> adv -> sd -> pools -> seg -> collect -> stats for --phase
  all        splits, audit, evalsets, ccic, phases in cfg 'all_phases' (default: 1 only, so a
             person decides at gate G1 before phase 2), audit
  plan       job counts and a time estimate (uses <work>/benchmark.json if present)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from . import grid
from .common import ROOT, load_config, log, visible_gpus, work_dir, write_json


# ------------------------------------------------------------------- pools
def _bgc_suffix(d: dict) -> str:
    bgf = d.get("bg_ccic_frac")
    return f"_bgc{int(round(float(bgf) * 100))}" if bgf is not None else ""


def _render_suffix(d: dict) -> str:
    render = d.get("render", "rgb")
    if render == "rgb":
        return ""
    sig = float(d.get("sigma_d", 4.0))
    return f"_{render}_s{sig:g}"


def raw_student_fp(cfg, d: dict, rep: int, n: int) -> Path:
    key = (f"{d.get('gen', 'ours')}_{d.get('decoder', 'taesd')}_{d.get('student', 'base')}"
           f"_tex{int(d.get('texture', True))}_{d['raw_n']}{_bgc_suffix(d)}{_render_suffix(d)}")
    return work_dir(cfg) / "pools" / "raw" / key / f"rep{rep}_N{n}.npz"


def raw_iad_fp(cfg, d: dict, rep: int, n: int) -> Path:
    sig = float(d.get("sigma_d", 4.0))
    cpl = "_cpl1" if d.get("coupled", False) else ""
    key = f"iad_{d.get('gen', 'ours')}_{d.get('student', 'iad')}_s{sig:g}{cpl}_{d['raw_n']}{_bgc_suffix(d)}"
    return work_dir(cfg) / "pools" / "raw" / key / f"rep{rep}_N{n}.npz"


def build_pool(cfg, name: str, rep: int, n: int) -> Path:
    from .generator import gen_dir, prepare_inputs
    from .pools import control_raw_pool, student_raw_pool, write_spec
    spec_fp = grid.pool_spec_path(cfg, name, rep, n)
    if spec_fp.exists():
        return spec_fp
    d = grid.pool_def(cfg, name)
    seed = int(cfg["pools"].get("seed", 7)) + 1000 * rep + n
    bg_ccic_frac = d.get("bg_ccic_frac")
    extra = {}
    if d["source"] == "student":
        gdir = gen_dir(cfg, d.get("gen", "ours"), rep, n)
        ck = gdir / ("student" if d.get("student", "base") == "base" else d["student"]) / "ckpt_student_direct_x0.pt"
        if not ck.exists():
            raise FileNotFoundError(f"{ck} missing (run 'generators'/'adv' for this phase first)")
        raw = raw_student_fp(cfg, d, rep, n)
        student_raw_pool(gdir, raw, d["raw_n"], seed, decoder=d.get("decoder", "taesd"),
                         texture=bool(d.get("texture", True)), student_ckpt=ck,
                         bg_ccic_frac=bg_ccic_frac, lite_ckpt=cfg["pools"].get("taesd_lite_ckpt"),
                         render=d.get("render", "rgb"), sigma_d=float(d.get("sigma_d", 4.0)))
        if d["select"] == "utility_drop":
            from .seg import ckpt_path
            from .utility import score_raw_pool
            sj = dict(name=f"{d['scorer_arm']}__rep{rep}__N{n}__{d.get('scorer_model', 'resnet18_unet')}__s{d.get('scorer_seed', 0)}")
            sck = ckpt_path(cfg, sj)
            if not sck.exists():
                raise FileNotFoundError(f"{sck} missing: scorer arm '{d['scorer_arm']}' must run with save_ckpt_seeds first")
            score_fp = raw.parent / f"{raw.stem}__score_{sj['name']}.npy"
            extra["score_file"] = str(score_raw_pool(raw, sck, score_fp, cfg))
            extra["drop_frac"] = float(d.get("drop_frac", 0.3))
        elif d["select"] == "align_drop":
            extra["drop_frac"] = float(d.get("drop_frac", 0.3))
    elif d["source"] == "control":
        gdir, train_csv, _ = prepare_inputs(cfg, d.get("gen", "ours"), rep, n)
        raw = work_dir(cfg) / "pools" / "raw" / f"control_{d['kind']}_{d['raw_n']}{_bgc_suffix(d)}" / f"rep{rep}_N{n}.npz"
        control_raw_pool(d["kind"], train_csv, gdir / "bg.csv", raw, d["raw_n"], seed, bg_ccic_frac=bg_ccic_frac)
    elif d["source"] == "sd":
        from .sd_baseline import sd_raw_fp
        raw = sd_raw_fp(cfg, d, rep, n)
        if not raw.exists():
            raise FileNotFoundError(f"{raw} missing (run the 'sd' stage first)")
    elif d["source"] == "iad":
        from .iad_student import iad_raw_pool
        gdir = gen_dir(cfg, d.get("gen", "ours"), rep, n)
        sname = d.get("student", "iad")
        ck = gdir / sname / "ckpt_iad_student.pt"
        if not ck.exists():
            raise FileNotFoundError(f"{ck} missing (run the 'iad' stage first)")
        raw = raw_iad_fp(cfg, d, rep, n)
        iad_raw_pool(gdir, raw, d["raw_n"], seed, student_name=sname,
                     sigma_d=float(d.get("sigma_d", 4.0)), coupled=bool(d.get("coupled", False)),
                     bg_ccic_frac=bg_ccic_frac)
    else:
        raise ValueError(f"unknown pool source {d['source']}")
    return write_spec(spec_fp, raw, select=d["select"], label=d["label"], n=d["n"], pool_def=name, **extra)


# ------------------------------------------------------------------ stages
def stage_generators(cfg, phase):
    arms = grid.phase_arms(cfg, phase)
    gens = grid.generators_needed(cfg, grid.pools_needed(cfg, arms))
    gens = [g for g in gens if _needs_full_generator(cfg, phase, g)]
    workers = int(cfg["generator"].get("workers", 1))
    log(f"[run] phase {phase}: {len(gens)} generator runs ({workers} parallel)")
    cmds = [[sys.executable, "-m", "paper.generator", "--config", cfg["_path"], "--variant", v,
             "--rep", str(r), "--n", str(n)] for v, r, n in gens]
    _run_parallel(cmds, workers, work_dir(cfg) / "logs" / f"generators_phase{phase}")


def _needs_full_generator(cfg, phase, g):
    """Controls only need the background pool; skip the GPU chain if no student pool uses this run."""
    v, r, n = g
    for a in grid.phase_arms(cfg, phase):
        if a["pool"] and n in a["n_levels"]:
            d = grid.pool_def(cfg, a["pool"])
            if d["source"] in ("student", "sd", "iad") and d.get("gen", "ours") == v:
                return True
    return False


def stage_iad(cfg, phase):
    from .generator import gen_dir
    arms = grid.phase_arms(cfg, phase)
    cmds, seen = [], set()
    for name, r, n in grid.pools_needed(cfg, arms):
        d = grid.pool_def(cfg, name)
        if d["source"] == "iad":
            v = d.get("gen", "ours")
            sname = d.get("student", "iad")
            ck = gen_dir(cfg, v, r, n) / sname / "ckpt_iad_student.pt"
            if ck in seen or ck.exists():
                continue
            seen.add(ck)
            cmds.append([sys.executable, "-m", "paper.iad_student", "--config", cfg["_path"],
                         "--variant", v, "--name", sname, "--rep", str(r), "--n", str(n)])
    if not cmds:
        return
    gpus = visible_gpus()
    workers = max(1, min(len(cmds), len(gpus)))
    log(f"[run] phase {phase}: {len(cmds)} VAE-free IAD student runs ({workers} parallel across GPUs {gpus})")
    _run_parallel(cmds, workers, work_dir(cfg) / "logs" / f"iad_phase{phase}")


def stage_adv(cfg, phase):
    from .generator import gen_dir
    arms = grid.phase_arms(cfg, phase)
    for name, r, n in grid.pools_needed(cfg, arms):
        d = grid.pool_def(cfg, name)
        if d["source"] == "student" and d.get("student", "base") != "base":
            from .adv_student import train_adv
            train_adv(cfg, gen_dir(cfg, d.get("gen", "ours"), r, n), d["student"], r, n)


def stage_sd(cfg, phase):
    from .sd_baseline import sd_raw_fp
    arms = grid.phase_arms(cfg, phase)
    cmds, seen = [], set()
    for name, r, n in grid.pools_needed(cfg, arms):
        d = grid.pool_def(cfg, name)
        if d["source"] == "sd":
            fp = sd_raw_fp(cfg, d, r, n)
            if fp in seen or fp.exists():
                continue
            seen.add(fp)
            cmds.append([sys.executable, "-m", "paper.sd_baseline", "--config", cfg["_path"],
                         "--rep", str(r), "--n", str(n), "--pool_def", json.dumps(d)])
    if not cmds:
        return
    gpus = visible_gpus()
    workers = max(1, min(len(cmds), len(gpus)))
    log(f"[run] phase {phase}: {len(cmds)} SD baseline runs ({workers} parallel across GPUs {gpus})")
    _run_parallel(cmds, workers, work_dir(cfg) / "logs" / f"sd_phase{phase}",
                  cfg_env={"HF_HUB_OFFLINE": "0"})


def stage_pools(cfg, phase):
    need = grid.pools_needed(cfg, grid.phase_arms(cfg, phase))
    log(f"[run] phase {phase}: {len(need)} pool specs")
    for name, r, n in need:
        build_pool(cfg, name, r, n)


def stage_seg(cfg, phase):
    from .seg import result_path
    jobs = grid.jobs_for(cfg, grid.phase_arms(cfg, phase))
    jd = work_dir(cfg) / "seg"
    jd.mkdir(parents=True, exist_ok=True)
    jobs_fp = jd / f"jobs_phase{phase}.jsonl"
    with open(jobs_fp, "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    todo = [j for j in jobs if not result_path(cfg, j).exists()]
    k = max(1, min(int(cfg["seg"].get("workers", 1)), len(todo) or 1))
    log(f"[run] phase {phase}: {len(jobs)} segmentation jobs, {len(todo)} to run on {k} workers")
    if not todo:
        return
    cmds = [[sys.executable, "-m", "paper.seg", "--config", cfg["_path"], "--jobs", str(jobs_fp),
             "--worker", str(i), "--n_workers", str(k)] for i in range(k)]
    total = len(jobs)
    _run_parallel(cmds, k, work_dir(cfg) / "logs" / f"seg_phase{phase}",
                  progress=lambda: sum(result_path(cfg, j).exists() for j in jobs), total=total,
                  cfg_env={"PAPER_EVAL_BATCH": cfg["seg"].get("eval_batch", 64)})


def _run_parallel(cmds, workers, log_dir: Path, progress=None, total=None, cfg_env=None):
    """Run commands with at most `workers` at once; spread over PAPER_GPUS or all visible GPUs."""
    log_dir.mkdir(parents=True, exist_ok=True)
    gpus = visible_gpus()
    pending, running, failed = list(enumerate(cmds)), [], []
    t0, last = time.time(), 0.0
    while pending or running:
        while pending and len(running) < workers:
            i, cmd = pending.pop(0)
            env = dict(os.environ, PYTHONUNBUFFERED="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
            if cfg_env:
                env.update({k: str(v) for k, v in cfg_env.items()})
            if gpus[0] is not None:
                env["CUDA_VISIBLE_DEVICES"] = gpus[i % len(gpus)]
            lf = open(log_dir / f"job{i:03d}.log", "a")
            running.append((i, subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=ROOT), lf))
        time.sleep(2)
        for item in list(running):
            i, p, lf = item
            if p.poll() is not None:
                lf.close()
                running.remove(item)
                if p.returncode != 0:
                    failed.append(i)
                    log(f"[run] FAILED job {i} (exit {p.returncode}); log {log_dir / f'job{i:03d}.log'}")
        if progress and time.time() - last > 60:
            last = time.time()
            done = progress()
            el = time.time() - t0
            log(f"[run] progress {done}/{total} ({el / 60:.1f} min elapsed)")
    if failed:
        tails = []
        for i in failed[:3]:
            tails.append("".join(open(log_dir / f"job{i:03d}.log").readlines()[-15:]))
        raise RuntimeError(f"{len(failed)} jobs failed; first log tails:\n" + "\n---\n".join(tails))


def stage_collect(cfg):
    import pandas as pd
    rows = []
    for fp in sorted((work_dir(cfg) / "seg" / "results").glob("*/*.json")):
        r = json.load(open(fp))
        row = {k: v for k, v in r["job"].items() if k != "pool"}
        row.update(val_dice=r["val"]["dice"], seconds=r["seconds"], train_seconds=r["train_seconds"])
        for ds, m in r["test"].items():
            for k, v in m.items():
                if k != "thr":
                    row[f"{ds}.{k}"] = v
        rows.append(row)
    df = pd.DataFrame(rows)
    out = work_dir(cfg) / "results.csv"
    df.to_csv(out, index=False)
    log(f"[run] collected {len(df)} runs -> {out}")
    return df


def phases(cfg):
    return [str(p) for p in cfg["phases"].keys()]


def stage_phase(cfg, phase):
    stage_generators(cfg, phase)
    stage_adv(cfg, phase)
    stage_iad(cfg, phase)
    stage_sd(cfg, phase)
    stage_pools(cfg, phase)
    stage_seg(cfg, phase)
    stage_collect(cfg)
    from .stats import report
    report(cfg, phase)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage")
    ap.add_argument("--config", required=True)
    ap.add_argument("--phase", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    t0 = time.time()
    st = a.stage
    if st == "splits":
        from .splits import build
        build(cfg)
    elif st == "audit":
        from .audit import run
        run(cfg)
    elif st == "evalsets":
        from .evalsets import build
        build(cfg)
    elif st == "ccic":
        from .ccic_pretrain import train
        for m in cfg["seg"]["models"]:
            train(cfg, m)
    elif st in ("generators", "adv", "iad", "sd", "pools", "seg", "phase"):
        if a.phase is None:
            raise SystemExit(f"--phase is required for '{st}' (phases: {phases(cfg)})")
        dict(generators=stage_generators, adv=stage_adv, iad=stage_iad, sd=stage_sd, pools=stage_pools, seg=stage_seg,
             phase=stage_phase)[st](cfg, a.phase)
    elif st == "collect":
        stage_collect(cfg)
    elif st == "stats":
        from .stats import report
        for p in ([a.phase] if a.phase else phases(cfg)):
            report(cfg, p)
    elif st == "quality":
        from .quality_utility import run
        run(cfg)
    elif st == "plan":
        from .benchmark import plan
        plan(cfg)
    elif st == "all":
        from .audit import run as audit
        from .ccic_pretrain import train
        from .evalsets import build as build_eval
        from .splits import build as build_splits
        build_splits(cfg)
        audit(cfg)
        build_eval(cfg)
        if any(a_["encoder"] == "ccic" for p in phases(cfg) for a_ in grid.phase_arms(cfg, p)):
            for m in cfg["seg"]["models"]:
                train(cfg, m)
        # Gates are human decisions: by default 'all' stops after phase 1 (G1 report).
        for p in [str(x) for x in cfg.get("all_phases", ["1"])]:
            stage_phase(cfg, p)
        audit(cfg)
        if cfg.get("run_quality_in_all", False):
            from .quality_utility import run as quality
            quality(cfg)
    else:
        raise SystemExit(f"unknown stage {st}")
    write_json(work_dir(cfg) / "logs" / f"last_{st}.json",
               dict(stage=st, phase=a.phase, seconds=round(time.time() - t0, 1), finished=time.ctime()))
    log(f"[run] stage '{st}' finished in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()

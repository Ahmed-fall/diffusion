"""Workload planner and day-1 GPU throughput benchmark.

Usage:
  python -m paper.run plan      --config configs/paper/full.yaml    # job counts + time projection
  python -m paper.benchmark     --config configs/paper/full.yaml    # measure this GPU -> <work>/benchmark.json
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from . import grid
from .common import load_config, log, read_json, work_dir, write_json

# Reference timings (seconds per unit) from an RTX 5060 Laptop (8 GB) vs a typical 24 GB
# workstation GPU (e.g. RTX 3090 / 4090 / A5000). Replaced automatically once benchmark.json exists.
DEFAULT_TIMINGS = dict(
    source="default_estimate (run `python -m paper.benchmark --config <cfg>` on the workstation to measure)",
    teacher_4000_s=300.0,       # 1 LoRA teacher run (4000 iters, batch 64)
    student_5000_s=180.0,       # 1 direct-x0 student run (4096 pairs + 5000 iters)
    base_15000_s=420.0,         # 1 noccic base LDM run (15000 steps)
    adv_3000_s=360.0,           # 1 adversarial student run (3000 iters)
    sd_run_s=480.0,             # 1 SD-inpaint LoRA train (1000 steps) + 1500-img gen
    pool_student_1500_s=25.0,   # 1 raw student pool (1500 images)
    pool_control_500_s=4.0,     # 1 control pool (500 images)
    seg_resnet18_25ep_s=14.0,   # 1 ResNet18-UNet 25-epoch run
    seg_mobilenetv3_25ep_s=8.0, # 1 MobileNetV3-UNet 25-epoch run
    ccic_pretrain_s=45.0,       # 1 CCIC encoder pretrain (5 epochs)
)


def _needs_full_gen(cfg, phase, g):
    v, r, n = g
    for a in grid.phase_arms(cfg, phase):
        if a["pool"] and n in a["n_levels"]:
            d = grid.pool_def(cfg, a["pool"])
            if d["source"] in ("student", "sd", "iad") and d.get("gen", "ours") == v:
                return True
    return False


def _phase_counts(cfg: dict, phase: str) -> dict:
    arms = grid.phase_arms(cfg, phase)
    pools = grid.pools_needed(cfg, arms)
    gens_all = grid.generators_needed(cfg, pools)
    gens = [g for g in gens_all if _needs_full_gen(cfg, phase, g)]
    n_base = sum(1 for v, _, _ in gens if cfg["generator"].get("variants", {}).get(v, {}).get("base", v) == "noccic")
    adv_runs = set()
    sd_runs = set()
    student_pools, control_pools = 0, 0
    for name, r, n in pools:
        d = grid.pool_def(cfg, name)
        if d["source"] == "student":
            student_pools += 1
            if d.get("student", "base") != "base":
                adv_runs.add((d.get("gen", "ours"), d["student"], r, n))
        elif d["source"] == "sd":
            sd_runs.add((r, n, d["raw_n"]))
        elif d["source"] == "iad":
            student_pools += 1
        elif d["source"] == "control":
            control_pools += 1
    jobs = grid.jobs_for(cfg, arms)
    seg_ep_units = {}
    for j in jobs:
        seg_ep_units[j["model"]] = seg_ep_units.get(j["model"], 0.0) + (j["epochs"] / 25.0) * (j["samples_per_epoch"] / 200.0)
    return dict(
        phase=phase,
        n_arms=len(arms),
        n_generators=len(gens),
        n_noccic_bases=n_base,
        n_adv=len(adv_runs),
        n_sd=len(sd_runs),
        n_pools=len(pools),
        n_student_pools=student_pools,
        n_control_pools=control_pools,
        n_seg_jobs=len(jobs),
        seg_ep_units=seg_ep_units,
    )


def _estimate_seconds(cfg: dict, c: dict, t: dict) -> dict:
    gp = cfg["generator"]
    gen_workers = max(1, int(gp.get("workers", 1)))
    seg_workers = max(1, int(cfg["seg"].get("workers", 1)))
    t_scale = float(gp.get("teacher_iters", 4000)) / 4000.0
    s_scale = float(gp.get("student_iters", 5000)) / 5000.0
    b_scale = float(gp.get("base_steps", 15000)) / 15000.0
    a_scale = float(cfg.get("adv", {}).get("iters", 3000)) / 3000.0
    sd_scale = (float(cfg.get("sd", {}).get("train_steps", 1000)) / 1000.0 + float(cfg["pools"].get("raw_n", 1500)) / 1500.0) / 2.0

    gen_s = (c["n_generators"] * (t["teacher_4000_s"] * t_scale + t["student_5000_s"] * s_scale)
             + c["n_noccic_bases"] * t["base_15000_s"] * b_scale) / gen_workers
    adv_s = c["n_adv"] * t["adv_3000_s"] * a_scale
    sd_s = c["n_sd"] * t["sd_run_s"] * sd_scale
    pool_s = (c["n_student_pools"] * t["pool_student_1500_s"] * (float(cfg["pools"].get("raw_n", 1500)) / 1500.0)
              + c["n_control_pools"] * t["pool_control_500_s"])
    seg_raw = (c["seg_ep_units"].get("resnet18_unet", 0.0) * t["seg_resnet18_25ep_s"]
               + c["seg_ep_units"].get("mobilenetv3_unet", 0.0) * t["seg_mobilenetv3_25ep_s"])
    # Parallel workers share one GPU with modest contention (~0.8x linear scaling beyond 1 worker)
    eff_seg_w = 1.0 if seg_workers == 1 else 1.0 + 0.75 * (seg_workers - 1)
    seg_s = seg_raw / eff_seg_w
    total_s = gen_s + adv_s + sd_s + pool_s + seg_s
    return dict(gen_h=round(gen_s / 3600, 2), adv_h=round(adv_s / 3600, 2), sd_h=round(sd_s / 3600, 2),
                pool_h=round(pool_s / 3600, 2), seg_h=round(seg_s / 3600, 2), total_h=round(total_s / 3600, 2))


def plan(cfg: dict) -> dict:
    wd = work_dir(cfg)
    bm_fp = wd / "benchmark.json"
    timings = dict(DEFAULT_TIMINGS)
    if bm_fp.exists():
        timings.update(read_json(bm_fp))

    print(f"=== Plan for {cfg['_path']} (work_dir={wd}) ===")
    print(f"Splits: {cfg['splits']['replicates']} rep(s), N={cfg['splits']['n_levels']}, "
          f"val_size={cfg['splits']['val_size']}, primary_eval={cfg['seg'].get('primary_eval', 'crack500_test')}")
    print(f"Timing source: {timings['source']}")
    print()

    summary = dict(config=cfg["_path"], timings_source=timings["source"], phases={})
    grand_h = 0.0
    for ph in [str(p) for p in cfg["phases"].keys()]:
        c = _phase_counts(cfg, ph)
        e = _estimate_seconds(cfg, c, timings)
        grand_h += e["total_h"]
        summary["phases"][ph] = dict(counts=c, hours=e)
        print(f"Phase '{ph}': {c['n_arms']} arms | {c['n_generators']} gen ({c['n_noccic_bases']} noccic) | "
              f"{c['n_adv']} adv | {c['n_sd']} sd | {c['n_pools']} pools | {c['n_seg_jobs']} seg jobs")
        print(f"  est wall-time: {e['total_h']:.2f} h  "
              f"(gen {e['gen_h']:.2f}h, adv {e['adv_h']:.2f}h, sd {e['sd_h']:.2f}h, "
              f"pools {e['pool_h']:.2f}h, seg {e['seg_h']:.2f}h)")
    print(f"\nTotal across listed phases: {grand_h:.2f} h  (default `all` runs phases {cfg.get('all_phases', ['1'])})")
    write_json(wd / "plan.json", summary)
    return summary


def run_benchmark(cfg: dict) -> dict:
    """Measure real GPU throughput on this machine (~1-2 min) and save <work>/benchmark.json."""
    import torch
    import torch.nn.functional as F

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for benchmark")
    dev = "cuda"
    name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    log(f"[bench] measuring throughput on {name} ({vram_gb} GB VRAM)")

    from .common import amp_dtype, load_script, make_grad_scaler
    dt = amp_dtype()
    scaler = make_grad_scaler(dt)
    s28 = load_script("28_seg_shootout.py", "s28_bench")
    s11 = load_script("11_train_inpaint_and_distill.py", "s11_bench")

    # 1) Segmentation training throughput (ResNet18-UNet & MobileNetV3-UNet, synthetic batch=16)
    seg_times = {}
    xb = torch.randn(16, 3, 256, 256, device=dev)
    yb = (torch.rand(16, 1, 256, 256, device=dev) > 0.95).float()
    for model in ("resnet18_unet", "mobilenetv3_unet"):
        net = s28.build_net(model).to(dev).train()
        opt = torch.optim.AdamW(net.parameters(), lr=3e-4)
        for _ in range(5):  # warmup
            with torch.autocast("cuda", dt):
                lg = net(xb)
                loss = F.binary_cross_entropy_with_logits(lg.float(), yb) + s28.dice_loss(lg.float(), yb)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_steps = 40
        for _ in range(n_steps):
            with torch.autocast("cuda", dt):
                lg = net(xb)
                loss = F.binary_cross_entropy_with_logits(lg.float(), yb) + s28.dice_loss(lg.float(), yb)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        torch.cuda.synchronize()
        sec_per_step = (time.perf_counter() - t0) / n_steps
        # 25 epochs * (200/16 = 13 steps) = 325 train steps + ~20% val/eval overhead
        seg_times[model] = round(sec_per_step * 325 * 1.25, 2)
        del net, opt
        torch.cuda.empty_cache()

    # 2) TinyUNet student training throughput (batch 64 -> 5000 iters)
    student = s11.TinyUNet(w=(32, 64, 96), tem=128).to(dev).train()
    opt = torch.optim.AdamW(student.parameters(), lr=2e-4)
    zin = torch.randn(64, 9, 32, 32, device=dev)
    ztgt = torch.randn(64, 4, 32, 32, device=dev)
    ts = torch.full((64,), 999, device=dev, dtype=torch.long)
    for _ in range(5):
        with torch.autocast("cuda", dt):
            loss = F.smooth_l1_loss(student(zin, ts).float(), ztgt)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n_steps = 50
    for _ in range(n_steps):
        with torch.autocast("cuda", dt):
            loss = F.smooth_l1_loss(student(zin, ts).float(), ztgt)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    torch.cuda.synchronize()
    s_per_step = (time.perf_counter() - t0) / n_steps
    # Scale teacher/base/adv/sd conservatively relative to measured student step speed
    scale = s_per_step / 0.025  # ~25 ms/step baseline reference
    student_5000_s = round(s_per_step * 5000 * 1.4, 1)  # +40% for teacher_pairs gen + val
    del student, opt, zin, ztgt
    torch.cuda.empty_cache()

    out = dict(
        source=f"measured on {name} ({vram_gb} GB)",
        gpu_name=name,
        vram_gb=vram_gb,
        seg_resnet18_25ep_s=seg_times["resnet18_unet"],
        seg_mobilenetv3_25ep_s=seg_times["mobilenetv3_unet"],
        student_5000_s=student_5000_s,
        teacher_4000_s=round(DEFAULT_TIMINGS["teacher_4000_s"] * scale, 1),
        base_15000_s=round(DEFAULT_TIMINGS["base_15000_s"] * scale, 1),
        adv_3000_s=round(DEFAULT_TIMINGS["adv_3000_s"] * scale, 1),
        sd_run_s=round(DEFAULT_TIMINGS["sd_run_s"] * scale, 1),
        pool_student_1500_s=round(DEFAULT_TIMINGS["pool_student_1500_s"] * scale, 1),
        pool_control_500_s=DEFAULT_TIMINGS["pool_control_500_s"],
        ccic_pretrain_s=round(DEFAULT_TIMINGS["ccic_pretrain_s"] * scale, 1),
        measured_at=time.ctime(),
    )
    fp = work_dir(cfg) / "benchmark.json"
    write_json(fp, out)
    log(f"[bench] saved {fp}")
    plan(cfg)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--plan-only", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.plan_only:
        plan(cfg)
    else:
        run_benchmark(cfg)


if __name__ == "__main__":
    main()

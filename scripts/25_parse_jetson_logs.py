#!/usr/bin/env python3
"""Parse Jetson Nano trtexec + tegrastats logs into summary metrics and a booktabs LaTeX table."""
import re
import statistics
from pathlib import Path

LOG_DIR = Path("experiments/jetson_nano_logs")
ACCEPT_RATE = 0.3239
TEACHER_STEPS = 20
MODELS = ["exp015_student", "taesd_decoder", "exp014_teacher"]
MODES = ["MAXN", "5W"]


def parse_perf(path: Path):
    txt = path.read_text()
    qps = float(re.search(r"Throughput:\s+([0-9.]+)\s+qps", txt).group(1))
    e2e = re.search(
        r"End-to-End Host Latency:.*mean = ([0-9.]+) ms, median = ([0-9.]+) ms, percentile\(95%\) = ([0-9.]+) ms",
        txt,
    )
    gpu = re.search(
        r"GPU Compute Time:.*mean = ([0-9.]+) ms, median = ([0-9.]+) ms, percentile\(95%\) = ([0-9.]+) ms",
        txt,
    )
    return {
        "qps": qps,
        "mean_ms": float(e2e.group(1)),
        "med_ms": float(e2e.group(2)),
        "p95_ms": float(e2e.group(3)),
        "gpu_med_ms": float(gpu.group(2)),
    }


def parse_tegra(path: Path, active_only: bool = True):
    ram_mb, gr3d, gpu_c, p_in, p_gpu, p_cpu = [], [], [], [], [], []
    for line in path.read_text().splitlines():
        m_ram = re.search(r"RAM\s+(\d+)/(\d+)MB", line)
        m_gr3d = re.search(r"GR3D_FREQ\s+(\d+)%", line)
        m_gpu = re.search(r"GPU@([0-9.]+)C", line)
        m_pin = re.search(r"POM_5V_IN\s+(\d+)/(\d+)", line)
        m_pgpu = re.search(r"POM_5V_GPU\s+(\d+)/(\d+)", line)
        m_pcpu = re.search(r"POM_5V_CPU\s+(\d+)/(\d+)", line)
        if not (m_ram and m_gr3d and m_pin):
            continue
        g = int(m_gr3d.group(1))
        if active_only and g == 0:
            continue
        ram_mb.append(int(m_ram.group(1)))
        gr3d.append(g)
        if m_gpu:
            gpu_c.append(float(m_gpu.group(1)))
        p_in.append(int(m_pin.group(1)))
        if m_pgpu:
            p_gpu.append(int(m_pgpu.group(1)))
        if m_pcpu:
            p_cpu.append(int(m_pcpu.group(1)))
    if not p_in:
        return parse_tegra(path, active_only=False)
    return {
        "n_samples": len(p_in),
        "ram_peak_mb": max(ram_mb),
        "ram_med_mb": statistics.median(ram_mb),
        "gr3d_mean_pct": statistics.mean(gr3d),
        "gpu_max_c": max(gpu_c) if gpu_c else float("nan"),
        "power_in_mw": statistics.mean(p_in),
        "power_gpu_mw": statistics.mean(p_gpu) if p_gpu else float("nan"),
        "power_cpu_mw": statistics.mean(p_cpu) if p_cpu else float("nan"),
    }


def main():
    print("=== IDLE BASELINES ===")
    for mode in MODES:
        p = LOG_DIR / f"idle_{mode}_tegrastats.log"
        if p.exists():
            t = parse_tegra(p, active_only=False)
            print(
                f"Idle {mode:4s}: POM_5V_IN={t['power_in_mw']/1000:.2f} W | "
                f"RAM={t['ram_peak_mb']} MB | GPU={t['gpu_max_c']:.1f} C"
            )

    data = {}
    print("\n=== PER-COMPONENT TELEMETRY (ACTIVE STEADY-STATE) ===")
    for mode in MODES:
        data[mode] = {}
        for m in MODELS:
            perf = parse_perf(LOG_DIR / f"{m}_fp16_{mode}_perf.log")
            tegra = parse_tegra(LOG_DIR / f"{m}_fp16_{mode}_tegrastats.log", active_only=True)
            energy_mj = tegra["power_in_mw"] * (perf["med_ms"] / 1000.0)
            data[mode][m] = {**perf, **tegra, "energy_mj": energy_mj}
            print(
                f"{mode:4s} | {m:15s} | med={perf['med_ms']:6.2f} ms (p95={perf['p95_ms']:6.2f}) | "
                f"P_in={tegra['power_in_mw']/1000:4.2f} W | E={energy_mj:7.1f} mJ | "
                f"RAM_pk={tegra['ram_peak_mb']:4d} MB | GPU_max={tegra['gpu_max_c']:4.1f} C (n={tegra['n_samples']})"
            )

    print("\n=== END-TO-END PIPELINES & LATEX TABLE ===")
    rows = []
    for mode in MODES:
        st, dec, tc = data[mode]["exp015_student"], data[mode]["taesd_decoder"], data[mode]["exp014_teacher"]

        t_e2e_ms = TEACHER_STEPS * tc["med_ms"] + dec["med_ms"]
        t_e2e_mj = TEACHER_STEPS * tc["energy_mj"] + dec["energy_mj"]
        t_avg_w = t_e2e_mj / t_e2e_ms  # mJ / ms == W
        t_ram = max(tc["ram_peak_mb"], dec["ram_peak_mb"])

        s_raw_ms = st["med_ms"] + dec["med_ms"]
        s_raw_mj = st["energy_mj"] + dec["energy_mj"]
        s_avg_w = s_raw_mj / s_raw_ms
        s_ram = max(st["ram_peak_mb"], dec["ram_peak_mb"])

        s_amo_ms = s_raw_ms / ACCEPT_RATE
        s_amo_mj = s_raw_mj / ACCEPT_RATE

        rows.append((mode, "Teacher (20-step + TAESD)", t_e2e_ms, 1000.0 / t_e2e_ms, t_avg_w, t_e2e_mj / 1000.0, t_ram))
        rows.append((mode, "Student (1-step + TAESD, raw)", s_raw_ms, 1000.0 / s_raw_ms, s_avg_w, s_raw_mj / 1000.0, s_ram))
        rows.append((mode, "Student (gated, 32.39\\% acc.)", s_amo_ms, 1000.0 / s_amo_ms, s_avg_w, s_amo_mj / 1000.0, s_ram))

    print(r"\begin{table}[t]")
    print(r"\centering")
    print(r"\caption{Physical Jetson Nano 4GB (TensorRT 8.2.1 FP16) End-to-End Profiling.}")
    print(r"\label{tab:jetson_fp16}")
    print(r"\begin{tabular}{llrrrrr}")
    print(r"\toprule")
    print(r"Mode & Pipeline & Latency (ms) & FPS & Power (W) & Energy (J/img) & Peak RAM (MB) \\")
    print(r"\midrule")
    for idx, (mode, label, ms, fps, w, j, ram) in enumerate(rows):
        if idx == 3:
            print(r"\midrule")
        print(f"{mode} & {label} & {ms:.2f} & {fps:.2f} & {w:.2f} & {j:.3f} & {ram} \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")


if __name__ == "__main__":
    main()

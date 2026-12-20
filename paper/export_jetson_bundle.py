"""Stage D: Export TensorRT 8.2.1 (Jetson Nano 4GB, Maxwell sm_53) ONNX bundle & benchmark kit.

Exports static batch-1 ONNX models (opset 13, IR <= 7, single-file weights, ORT CPU parity < 1e-4):
  1. iad_student.onnx      (1.05M params, 2.00 MB fp16, 0 B VAE; single-engine generator)
  2. tinyunet_student.onnx (1.22M params, 1-step latent CoRe-Edge student, fixed t=999)
  3. taesd_lite_ccic.onnx  (0.32M params, CCIC-only distilled lightweight decoder)
  4. taesd_encoder.onnx    (1.22M params, TAESD encoder used by CoRe-Edge on target patches)
  5. mobilenetv3_unet.onnx (1.70M params, MobileNetV3-Small edge crack segmenter; Hardswish/Hardsigmoid decomposed)
  6. resnet18_unet.onnx    (14.32M params, stronger crack segmenter / veto scorer)

Packages ONNX models, 20 sample 256x256 patches, and a 100% Python-3.6-compatible trtexec +
tegrastats + ARM CPU post-processing benchmark kit into:
  exports/jetson_nano_bundle.tar.gz

Usage (workstation, ~1-2 min):
  python -m paper.export_jetson_bundle --config configs/paper/iad.yaml
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ROOT, TAESD_LITE_CCIC_CKPT, hf_cache_has, load_config, load_script, log, work_dir, write_json
from .generator import gen_dir
from .iad_student import load_iad_student
from .pools import load_decoder, load_student
from .seg import build_net

ONNX_OPSET = 13
ONNX_MAX_IR = 7
PARITY_TOL = 1e-4


# --------------------------------------------------------- TRT 8.2.1 wrappers
class _DecomposedHardswish(nn.Module):
    """Exact Hardswish using Add + Clip + Mul + Div (avoids native HardSwish op in TRT 8.2.1)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * (torch.clamp(x + 3.0, 0.0, 6.0) / 6.0)


class _DecomposedHardsigmoid(nn.Module):
    """Exact Hardsigmoid using Add + Clip + Div (100% TRT 8.2.1 compatible)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x + 3.0, 0.0, 6.0) / 6.0


def replace_hard_activations_for_trt82(module: nn.Module) -> nn.Module:
    """Return a deep copy with Hardswish/Hardsigmoid decomposed to basic ops for TRT 8.2.1."""
    m = copy.deepcopy(module)

    def _rec(mod: nn.Module):
        for name, child in list(mod.named_children()):
            if isinstance(child, nn.Hardswish):
                setattr(mod, name, _DecomposedHardswish())
            elif isinstance(child, nn.Hardsigmoid):
                setattr(mod, name, _DecomposedHardsigmoid())
            else:
                _rec(child)

    _rec(m)
    return m


class FixedTimestepStudent(nn.Module):
    def __init__(self, student: nn.Module, t: int = 999):
        super().__init__()
        self.student = student
        self.register_buffer("t", torch.tensor([t], dtype=torch.long))

    def forward(self, cond: torch.Tensor) -> torch.Tensor:
        return self.student(cond, self.t)


class TAESDEncoderWrapper(nn.Module):
    def __init__(self, taesd: nn.Module, scaling: float = 1.0):
        super().__init__()
        self.taesd = taesd
        self.scaling = float(scaling)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.taesd.encode(image, return_dict=False)[0] * self.scaling


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def export_trt82_onnx(
    model: nn.Module,
    dummy_inputs: tuple[torch.Tensor, ...],
    input_names: list[str],
    output_names: list[str],
    out_path: Path,
    parity_tol: float = PARITY_TOL,
) -> dict:
    """Export static batch-1 ONNX (opset 13, IR <= 7, inline weights) and verify ORT parity."""
    import onnx
    import onnxruntime as ort

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for stale in (out_path, Path(str(out_path) + ".data")):
        if stale.exists():
            stale.unlink()

    model = model.cpu().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    inputs_cpu = tuple(t.detach().cpu() for t in dummy_inputs)
    with torch.no_grad():
        pt_out = model(*inputs_cpu)
    refs = tuple(pt_out) if isinstance(pt_out, (tuple, list)) else (pt_out,)

    export_kw = dict(
        input_names=input_names,
        output_names=output_names,
        opset_version=ONNX_OPSET,
        do_constant_folding=True,
        export_params=True,
        dynamic_axes=None,
    )
    try:
        torch.onnx.export(model, inputs_cpu, str(out_path), dynamo=False, **export_kw)
    except TypeError:
        torch.onnx.export(model, inputs_cpu, str(out_path), **export_kw)

    proto = onnx.load(str(out_path))
    if any(t.data_location == onnx.TensorProto.EXTERNAL for t in proto.graph.initializer):
        raise RuntimeError(f"{out_path.name}: refusing external initializers")
    proto.ir_version = min(proto.ir_version, ONNX_MAX_IR)
    onnx.checker.check_model(proto)
    onnx.save_model(proto, str(out_path), save_as_external_data=False)
    if Path(str(out_path) + ".data").exists():
        raise RuntimeError(f"{out_path.name}: unexpected .data sidecar written")

    m = onnx.load(str(out_path))
    onnx.checker.check_model(str(out_path))
    bad_ops = sorted({n.op_type for n in m.graph.node
                      if n.op_type in ("Attention", "ScaledDotProductAttention", "HardSwish", "GroupNormalization")})
    if bad_ops:
        raise RuntimeError(f"{out_path.name}: TRT 8.2.1-unsafe ops detected: {bad_ops}")
    for val in list(m.graph.input) + list(m.graph.output):
        dims = [d.dim_value for d in val.type.tensor_type.shape.dim]
        if any(d <= 0 for d in dims):
            raise RuntimeError(f"{out_path.name}: non-static tensor {val.name} dims={dims}")

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    feed = {name: t.numpy() for name, t in zip(input_names, inputs_cpu)}
    outs = sess.run(None, feed)
    max_diff = max(
        float(np.max(np.abs(o.astype(np.float64) - r.numpy().astype(np.float64))))
        for o, r in zip(outs, refs)
    )
    if max_diff >= parity_tol:
        raise RuntimeError(f"{out_path.name}: ORT parity {max_diff:.3e} >= {parity_tol}")

    n_params = count_params(model)
    info = dict(
        file=out_path.name,
        params=n_params,
        fp16_mb=round(n_params * 2 / (1024 * 1024), 3),
        onnx_mb=round(out_path.stat().st_size / (1024 * 1024), 3),
        opset=ONNX_OPSET,
        ir_version=int(m.ir_version),
        nodes=len(m.graph.node),
        ops=sorted({n.op_type for n in m.graph.node}),
        ort_max_diff=float(f"{max_diff:.3e}"),
        inputs={n: list(t.shape) for n, t in zip(input_names, inputs_cpu)},
        outputs={n: list(r.shape) for n, r in zip(output_names, refs)},
    )
    log(f"[jetson-export] OK {out_path.name}: {n_params:,} params ({info['fp16_mb']:.2f} MB fp16, "
        f"{info['onnx_mb']:.2f} MB onnx), nodes={info['nodes']}, ORT diff={max_diff:.2e}")
    return info


# -------------------------------------------- Python 3.6 Jetson Nano kit text
NANO_RUN_SH = """#!/bin/bash
# Stage D Jetson Nano 4GB (Maxwell sm_53, TensorRT 8.2.1) Benchmark Suite
# Run from inside the extracted jetson_nano_bundle/ directory:
#   sudo bash run_nano_bench.sh
set -euo pipefail

TRTEXEC="${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}"
BASE_DIR="$(cd "$(dirname "$0")" && pwd)"
ONNX_DIR="${BASE_DIR}/onnx"
ENG_DIR="${BASE_DIR}/engines"
LOG_DIR="${BASE_DIR}/logs"
mkdir -p "${ENG_DIR}" "${LOG_DIR}"

MODELS="iad_student tinyunet_student taesd_lite_ccic taesd_encoder mobilenetv3_unet resnet18_unet"

if [ ! -x "${TRTEXEC}" ]; then
  echo "ERROR: trtexec not found at ${TRTEXEC}"
  exit 1
fi

echo "=== [1/4] Building TensorRT 8.2.1 FP16 engines (workspace=512 MiB) ==="
for M in ${MODELS}; do
  ENG="${ENG_DIR}/${M}_fp16.engine"
  if [ ! -f "${ENG}" ]; then
    echo "  Building ${M}..."
    "${TRTEXEC}" --onnx="${ONNX_DIR}/${M}.onnx" --workspace=512 --fp16 --buildOnly --saveEngine="${ENG}" \\
      > "${LOG_DIR}/${M}_fp16_build.log" 2>&1
  else
    echo "  Cached ${ENG}"
  fi
done

run_mode() {
  local MODE_NAME="$1"
  local NVP_ID="$2"
  echo "=== Profiling Power Mode: ${MODE_NAME} (nvpmodel -m ${NVP_ID}) ==="
  if command -v nvpmodel >/dev/null 2>&1; then
    nvpmodel -m "${NVP_ID}" || true
  fi
  if [ "${MODE_NAME}" = "MAXN" ] && command -v jetson_clocks >/dev/null 2>&1; then
    jetson_clocks || true
  fi
  sleep 3

  # 10s idle baseline
  echo "  Recording 10s idle tegrastats (${MODE_NAME})..."
  tegrastats --interval 200 --logfile "${LOG_DIR}/idle_${MODE_NAME}_tegrastats.log" &
  TPID=$!
  sleep 10
  kill "${TPID}" 2>/dev/null || true
  wait "${TPID}" 2>/dev/null || true

  for M in ${MODELS}; do
    echo "  Benchmarking ${M} (${MODE_NAME})..."
    ENG="${ENG_DIR}/${M}_fp16.engine"
    tegrastats --interval 200 --logfile "${LOG_DIR}/${M}_fp16_${MODE_NAME}_tegrastats.log" &
    TPID=$!
    sleep 1
    "${TRTEXEC}" --loadEngine="${ENG}" --warmUp=2000 --duration=10 --percentile=95 \\
      > "${LOG_DIR}/${M}_fp16_${MODE_NAME}_perf.log" 2>&1
    sleep 1
    kill "${TPID}" 2>/dev/null || true
    wait "${TPID}" 2>/dev/null || true
    sleep 2
  done
}

echo "=== [2/4] Profiling MAXN (10W) and 5W modes ==="
run_mode "MAXN" "0"
run_mode "5W" "1"

# Restore MAXN before CPU post-processing benchmark
if command -v nvpmodel >/dev/null 2>&1; then
  nvpmodel -m 0 || true
fi
if command -v jetson_clocks >/dev/null 2>&1; then
  jetson_clocks || true
fi

echo "=== [3/4] Benchmarking ARM CPU photometric render + veto mask post-processing ==="
python3 "${BASE_DIR}/bench_cpu_postproc.py" --samples "${BASE_DIR}/samples/nano_samples.npz" --out "${LOG_DIR}/cpu_postproc.json"

echo "=== [4/4] Parsing telemetry and packing results ==="
python3 "${BASE_DIR}/parse_nano_stageD.py" --log-dir "${LOG_DIR}" --manifest "${BASE_DIR}/export_manifest.json" --out-dir "${BASE_DIR}/results"

tar -czf "${BASE_DIR}/nano_stageD_results.tar.gz" -C "${BASE_DIR}" logs results
echo "DONE! Please send back: ${BASE_DIR}/nano_stageD_results.tar.gz"
"""


NANO_CPU_BENCH_PY = """#!/usr/bin/env python3
\"\"\"Pure-NumPy Python 3.6+ benchmark of ARM CPU photometric render + veto mask supervision.\"\"\"
import argparse
import json
import time
import numpy as np


def otsu_1d(vals):
    v = vals[np.isfinite(vals)]
    if v.size < 2:
        return 0.06
    lo = float(v.min())
    hi = float(v.max())
    if hi - lo < 1e-12:
        return lo
    hist, edges = np.histogram(v, bins=64, range=(lo, hi))
    hist = hist.astype(np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    w1 = np.cumsum(hist)
    w2 = w1[-1] - w1
    m1 = np.cumsum(hist * centers)
    total = m1[-1]
    valid = (w1[:-1] > 0) & (w2[:-1] > 0)
    if not np.any(valid):
        return lo
    mu1 = m1[:-1][valid] / w1[:-1][valid]
    mu2 = (total - m1[:-1][valid]) / w2[:-1][valid]
    sigma = w1[:-1][valid] * w2[:-1][valid] * ((mu1 - mu2) ** 2)
    return float(centers[:-1][valid][int(np.argmax(sigma))])


def dilate_4px_numpy(mask_bool):
    \"\"\"Fast 4-pixel box/cross binary dilation in pure NumPy (zero SciPy dependency).\"\"\"
    m = mask_bool
    for _ in range(4):
        p = np.pad(m, ((1, 1), (1, 1)), mode="constant", constant_values=False)
        m = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    return m


def iad_postproc_once(bg_u8, r_map, hole, w_corr, p_src, tau_veto):
    r = np.clip(r_map, 0.0, 0.85) * hole * w_corr
    syn_u8 = np.clip(np.rint(bg_u8.astype(np.float32) * (1.0 - r[:, :, None])), 0.0, 255.0).astype(np.uint8)
    inside = hole > 0.5
    vals = r[inside]
    tau = max(0.06, otsu_1d(vals)) if vals.size >= 16 else 0.06
    soft = np.clip((r - 0.25 * tau) / max(0.75 * tau, 1e-6), 0.0, 1.0) * inside
    eff_tau = max(tau_veto, float(np.percentile(p_src, 90)))
    veto = dilate_4px_numpy(p_src > eff_tau)
    active = (~veto) | (soft > 0.02)
    return syn_u8, (soft * 255.0).astype(np.uint8), (active.astype(np.uint8) * 255)


def core_edge_postproc_once(bg_u8, bg_rt, dec, hole, w_spatial, p_src, tau_veto):
    lw = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    l_bg = np.tensordot(bg_rt, lw, axes=([-1], [0]))
    l_gen = np.tensordot(dec, lw, axes=([-1], [0]))
    r = np.clip((l_bg - l_gen) / (l_bg + 0.05), 0.0, 0.85) * hole
    syn_u8 = np.clip(np.rint(bg_u8.astype(np.float32) * (1.0 - r[:, :, None])), 0.0, 255.0).astype(np.uint8)
    inside = hole > 0.5
    vals = r[inside]
    tau = max(0.06, otsu_1d(vals)) if vals.size >= 16 else 0.06
    soft = np.clip(r / (2.0 * tau), 0.0, 1.0) * w_spatial * inside
    eff_tau = max(tau_veto, float(np.percentile(p_src, 90)))
    veto = dilate_4px_numpy(p_src > eff_tau)
    active = (~veto) | (soft > 0.02)
    return syn_u8, (soft * 255.0).astype(np.uint8), (active.astype(np.uint8) * 255)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()

    z = np.load(args.samples)
    bgs = z["bgs"]
    holes = z["holes"].astype(np.float32)
    w_corr = z["w_corr"].astype(np.float32)
    w_spat = z["w_spatial"].astype(np.float32)
    psrc = z["p_src"].astype(np.float32)
    n = len(bgs)

    rng = np.random.RandomState(0)
    r_dummy = (rng.uniform(0.0, 0.6, size=(n, 256, 256)).astype(np.float32)) * holes
    bg_rt = bgs.astype(np.float32) / 255.0
    dec = np.clip(bg_rt * (1.0 - r_dummy[:, :, :, None]), 0.0, 1.0)

    # Warmup
    iad_postproc_once(bgs[0], r_dummy[0], holes[0], w_corr[0], psrc[0], 0.24)
    core_edge_postproc_once(bgs[0], bg_rt[0], dec[0], holes[0], w_spat[0], psrc[0], 0.24)

    t_iad = []
    for _ in range(args.repeats):
        for i in range(n):
            t0 = time.time()
            iad_postproc_once(bgs[i], r_dummy[i], holes[i], w_corr[i], psrc[i], 0.24)
            t_iad.append((time.time() - t0) * 1000.0)

    t_ce = []
    for _ in range(args.repeats):
        for i in range(n):
            t0 = time.time()
            core_edge_postproc_once(bgs[i], bg_rt[i], dec[i], holes[i], w_spat[i], psrc[i], 0.24)
            t_ce.append((time.time() - t0) * 1000.0)

    out = {
        "n_samples": int(n),
        "repeats": int(args.repeats),
        "iad_postproc_med_ms": round(float(np.median(t_iad)), 3),
        "iad_postproc_p95_ms": round(float(np.percentile(t_iad, 95)), 3),
        "core_edge_postproc_med_ms": round(float(np.median(t_ce)), 3),
        "core_edge_postproc_p95_ms": round(float(np.percentile(t_ce, 95)), 3),
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print("CPU post-proc summary:", json.dumps(out))


if __name__ == "__main__":
    main()
"""


NANO_PARSE_PY = """#!/usr/bin/env python3
\"\"\"Python 3.6+ parser for Stage D Jetson Nano 4GB trtexec + tegrastats logs.\"\"\"
import argparse
import json
import os
import re
import statistics

MODELS = [
    "iad_student",
    "tinyunet_student",
    "taesd_lite_ccic",
    "taesd_encoder",
    "mobilenetv3_unet",
    "resnet18_unet",
]
MODES = ["MAXN", "5W"]


def parse_perf(path):
    with open(path, "r") as f:
        txt = f.read()
    m_qps = re.search(r"Throughput:\\s+([0-9.]+)\\s+qps", txt)
    m_e2e = re.search(
        r"End-to-End Host Latency:.*mean = ([0-9.]+) ms, median = ([0-9.]+) ms, percentile\\(95%\\) = ([0-9.]+) ms",
        txt,
    )
    m_gpu = re.search(
        r"GPU Compute Time:.*mean = ([0-9.]+) ms, median = ([0-9.]+) ms, percentile\\(95%\\) = ([0-9.]+) ms",
        txt,
    )
    if not (m_qps and m_e2e and m_gpu):
        raise RuntimeError("Could not parse trtexec perf output: %s" % path)
    return {
        "qps": float(m_qps.group(1)),
        "mean_ms": float(m_e2e.group(1)),
        "med_ms": float(m_e2e.group(2)),
        "p95_ms": float(m_e2e.group(3)),
        "gpu_med_ms": float(m_gpu.group(2)),
    }


def parse_tegra(path, active_only=True):
    ram_mb, gr3d, gpu_c, p_in, p_gpu, p_cpu = [], [], [], [], [], []
    with open(path, "r") as f:
        lines = f.read().splitlines()
    for line in lines:
        m_ram = re.search(r"RAM\\s+(\\d+)/(\\d+)MB", line)
        m_gr3d = re.search(r"GR3D_FREQ\\s+(\\d+)%", line)
        m_gpu = re.search(r"GPU@([0-9.]+)C", line)
        m_pin = re.search(r"POM_5V_IN\\s+(\\d+)/(\\d+)", line)
        m_pgpu = re.search(r"POM_5V_GPU\\s+(\\d+)/(\\d+)", line)
        m_pcpu = re.search(r"POM_5V_CPU\\s+(\\d+)/(\\d+)", line)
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
    if not p_in and active_only:
        return parse_tegra(path, active_only=False)
    return {
        "n_samples": len(p_in),
        "ram_peak_mb": max(ram_mb) if ram_mb else 0,
        "ram_med_mb": float(statistics.median(ram_mb)) if ram_mb else 0.0,
        "gr3d_mean_pct": float(statistics.mean(gr3d)) if gr3d else 0.0,
        "gpu_max_c": max(gpu_c) if gpu_c else 0.0,
        "power_in_mw": float(statistics.mean(p_in)) if p_in else 0.0,
        "power_gpu_mw": float(statistics.mean(p_gpu)) if p_gpu else 0.0,
        "power_cpu_mw": float(statistics.mean(p_cpu)) if p_cpu else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--manifest", default="")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    if not os.path.isdir(args.out_dir):
        os.makedirs(args.out_dir)

    manifest = {}
    if args.manifest and os.path.isfile(args.manifest):
        with open(args.manifest, "r") as f:
            manifest = json.load(f)

    cpu_fp = os.path.join(args.log_dir, "cpu_postproc.json")
    cpu_pp = {}
    if os.path.isfile(cpu_fp):
        with open(cpu_fp, "r") as f:
            cpu_pp = json.load(f)

    summary = {"idle": {}, "components": {}, "pipelines": {}, "cpu_postproc": cpu_pp}
    for mode in MODES:
        ip = os.path.join(args.log_dir, "idle_%s_tegrastats.log" % mode)
        if os.path.isfile(ip):
            summary["idle"][mode] = parse_tegra(ip, active_only=False)

        summary["components"][mode] = {}
        for m in MODELS:
            pf = os.path.join(args.log_dir, "%s_fp16_%s_perf.log" % (m, mode))
            tf = os.path.join(args.log_dir, "%s_fp16_%s_tegrastats.log" % (m, mode))
            if not (os.path.isfile(pf) and os.path.isfile(tf)):
                continue
            perf = parse_perf(pf)
            tegra = parse_tegra(tf, active_only=True)
            energy_mj = tegra["power_in_mw"] * (perf["med_ms"] / 1000.0)
            entry = {}
            entry.update(perf)
            entry.update(tegra)
            entry["energy_mj"] = round(energy_mj, 3)
            summary["components"][mode][m] = entry

        c = summary["components"][mode]
        pipes = []
        if "tinyunet_student" in c and "taesd_lite_ccic" in c:
            # CoRe-Edge per-sample synthesis (amortized over 500 samples / 80 target bgs -> +0.16x enc+dec_bg)
            amort = 80.0 / 500.0
            enc_ms = c["taesd_encoder"]["med_ms"] if "taesd_encoder" in c else 0.0
            enc_mj = c["taesd_encoder"]["energy_mj"] if "taesd_encoder" in c else 0.0
            ce_ms = c["tinyunet_student"]["med_ms"] + (1.0 + amort) * c["taesd_lite_ccic"]["med_ms"] + amort * enc_ms
            ce_mj = c["tinyunet_student"]["energy_mj"] + (1.0 + amort) * c["taesd_lite_ccic"]["energy_mj"] + amort * enc_mj
            ce_ram = max(c["tinyunet_student"]["ram_peak_mb"], c["taesd_lite_ccic"]["ram_peak_mb"])
            pipes.append({
                "name": "CoRe-Edge (TinyUNet + TAESD-Lite)",
                "gpu_ms": round(ce_ms, 2),
                "cpu_post_ms": cpu_pp.get("core_edge_postproc_med_ms", 0.0),
                "fps_gpu": round(1000.0 / max(ce_ms, 1e-6), 2),
                "power_w": round(ce_mj / max(ce_ms, 1e-6), 2),
                "energy_j": round(ce_mj / 1000.0, 4),
                "ram_peak_mb": ce_ram,
            })
        if "iad_student" in c:
            ia = c["iad_student"]
            pipes.append({
                "name": "IAD (Single-Engine, 0 B VAE)",
                "gpu_ms": round(ia["med_ms"], 2),
                "cpu_post_ms": cpu_pp.get("iad_postproc_med_ms", 0.0),
                "fps_gpu": round(1000.0 / max(ia["med_ms"], 1e-6), 2),
                "power_w": round(ia["power_in_mw"] / 1000.0, 2),
                "energy_j": round(ia["energy_mj"] / 1000.0, 4),
                "ram_peak_mb": ia["ram_peak_mb"],
            })
        for seg_name, label in [("mobilenetv3_unet", "MobileNetV3-UNet (Segmenter)"),
                                ("resnet18_unet", "ResNet18-UNet (Segmenter)")]:
            if seg_name in c:
                sg = c[seg_name]
                pipes.append({
                    "name": label,
                    "gpu_ms": round(sg["med_ms"], 2),
                    "cpu_post_ms": 0.0,
                    "fps_gpu": round(1000.0 / max(sg["med_ms"], 1e-6), 2),
                    "power_w": round(sg["power_in_mw"] / 1000.0, 2),
                    "energy_j": round(sg["energy_mj"] / 1000.0, 4),
                    "ram_peak_mb": sg["ram_peak_mb"],
                })
        summary["pipelines"][mode] = pipes

    with open(os.path.join(args.out_dir, "nano_stageD_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    lines = [
        r"\\begin{table}[t]",
        r"\\centering",
        r"\\caption{Physical Jetson Nano 4GB (TensorRT 8.2.1 FP16) Stage D Profiling.}",
        r"\\label{tab:jetson_stageD}",
        r"\\begin{tabular}{llrrrrr}",
        r"\\toprule",
        r"Mode & Engine / Pipeline & GPU ms & FPS & Power (W) & Energy (J/img) & Peak RAM (MB) \\\\",
        r"\\midrule",
    ]
    for m_idx, mode in enumerate(MODES):
        if m_idx > 0:
            lines.append(r"\\midrule")
        for p in summary["pipelines"].get(mode, []):
            lines.append("%s & %s & %.2f & %.2f & %.2f & %.4f & %d \\\\\\\\" % (
                mode, p["name"], p["gpu_ms"], p["fps_gpu"], p["power_w"], p["energy_j"], p["ram_peak_mb"]
            ))
    lines += [r"\\bottomrule", r"\\end{tabular}", r"\\end{table}"]
    tex_fp = os.path.join(args.out_dir, "tab_jetson_stageD.tex")
    with open(tex_fp, "w") as f:
        f.write("\\n".join(lines) + "\\n")
    print("Wrote:", os.path.join(args.out_dir, "nano_stageD_summary.json"))
    print("Wrote:", tex_fp)


if __name__ == "__main__":
    main()
"""


NANO_README_MD = """# Stage D — Jetson Nano 4GB Benchmark Bundle

Target device: **NVIDIA Jetson Nano 4GB** (Maxwell `sm_53`, JetPack 4.6, TensorRT `8.2.1`, Python `3.6`).

## Contents
- `onnx/`: 6 static batch-1 TensorRT 8.2.1-compatible ONNX models (opset 13, IR <= 7, verified ORT CPU parity `< 1e-4`):
  - `iad_student.onnx` (`1.05M` params, `2.00 MB` FP16, `0 B` VAE)
  - `tinyunet_student.onnx` (`1.22M` params, 1-step CoRe-Edge latent student)
  - `taesd_lite_ccic.onnx` (`0.32M` params, CCIC-only lightweight decoder)
  - `taesd_encoder.onnx` (`1.22M` params, TAESD encoder for target patches)
  - `mobilenetv3_unet.onnx` (`1.70M` params, MobileNetV3-Small edge crack segmenter; Hardswish decomposed for TRT 8.2.1)
  - `resnet18_unet.onnx` (`14.32M` params, stronger crack segmenter / veto scorer)
- `samples/nano_samples.npz`: 20 `256x256` target patches + masks for ARM CPU post-processing timing.
- `run_nano_bench.sh`, `bench_cpu_postproc.py`, `parse_nano_stageD.py`: zero-PyTorch, Python 3.6-safe benchmark suite.

## Run on Jetson Nano 4GB (~10–12 minutes total)
```bash
tar -xzf jetson_nano_bundle.tar.gz
cd jetson_nano_bundle
sudo bash run_nano_bench.sh
```

When finished, send back `jetson_nano_bundle/nano_stageD_results.tar.gz` (contains `logs/` + `results/nano_stageD_summary.json` + `results/tab_jetson_stageD.tex`).
"""


def _build_sample_payload(cfg: dict, gdir: Path, out_fp: Path, n_samples: int = 20):
    """Save 20 real 256x256 background patches + masks + dummy/real P_src for CPU post-proc timing."""
    from scipy.ndimage import distance_transform_edt
    from .common import read_manifest_csv, read_square_256

    s11g = load_script("11g_train_direct_x0_student.py", "s11g_export")
    s12 = load_script("12_rejection_gate_and_dsyn.py", "s12_export")
    raw_masks = np.load(gdir / "masks.npy").astype(np.float32)[:n_samples]
    _, holes_all = s11g.build_mask_bank(s12.M11, str(gdir / "masks.npy"))
    holes = np.stack(holes_all[:n_samples]).astype(np.float32)
    dists = [distance_transform_edt(~(m > 0.5)).astype(np.float32) for m in raw_masks]
    sigma_d = 4.0
    w_spatial = np.stack([np.exp(-0.5 * (d / sigma_d) ** 2).astype(np.float32) for d in dists])
    w_corr = np.stack([np.exp(-0.5 * (np.maximum(d - 2.0, 0.0) / (sigma_d * 0.65)) ** 2).astype(np.float32) for d in dists])

    # Prefer harvested target patches with real P_src if available, else generator bg.csv
    veto_npz = work_dir(cfg) / "vm_uda" / "veto_bgs" / "rep0" / "veto_v2_bgs_deepcrack.npz"
    if veto_npz.exists():
        zv = np.load(veto_npz)
        k = min(n_samples, len(zv["imgs"]))
        bgs = zv["imgs"][:k].astype(np.uint8)
        psrc = zv["p_src"][:k].astype(np.float16)
        holes, w_corr, w_spatial = holes[:k], w_corr[:k], w_spatial[:k]
    else:
        bg_df = read_manifest_csv(gdir / "bg.csv")
        paths = bg_df["filepath"].tolist()[:n_samples]
        bgs = np.stack([read_square_256(p) for p in paths]).astype(np.uint8)
        rng = np.random.default_rng(0)
        psrc = rng.uniform(0.05, 0.35, size=(len(bgs), 256, 256)).astype(np.float16)
        k = len(bgs)
        holes, w_corr, w_spatial = holes[:k], w_corr[:k], w_spatial[:k]

    out_fp.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_fp, bgs=bgs, holes=holes, w_corr=w_corr, w_spatial=w_spatial, p_src=psrc)
    log(f"[jetson-export] wrote {len(bgs)} sample patches -> {out_fp} ({out_fp.stat().st_size / 1e6:.2f} MB)")


def export_bundle(cfg: dict, rep: int = 0, n: int = 50, out_dir: Path | None = None) -> Path:
    t0 = time.perf_counter()
    stage_dir = Path(out_dir) if out_dir is not None else (ROOT / "exports" / "jetson_nano_bundle")
    onnx_dir = stage_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    gdir = gen_dir(cfg, "ours", rep, n)
    if not gdir.exists():
        raise FileNotFoundError(f"Generator directory missing: {gdir}")

    if "HF_HUB_OFFLINE" not in os.environ and hf_cache_has("madebyollin/taesd"):
        os.environ["HF_HUB_OFFLINE"] = "1"

    exports = {}

    # 1. IADStudent (single-engine, 0 B VAE)
    iad_ck = gdir / "iad" / "ckpt_iad_student.pt"
    iad_net, _ = load_iad_student(iad_ck)
    exports["iad_student"] = export_trt82_onnx(
        iad_net,
        (torch.rand(1, 6, 256, 256), torch.randn(1, 4, 32, 32)),
        ["x_256", "noise_32"],
        ["r_map"],
        onnx_dir / "iad_student.onnx",
    )
    del iad_net

    # 2. TinyUNet 1-step student (CoRe-Edge)
    s12 = load_script("12_rejection_gate_and_dsyn.py", "s12_export")
    m11, e04b = s12.M11, s12.E04B
    student, ck = load_student(gdir / "student" / "ckpt_student_direct_x0.pt", m11)
    exports["tinyunet_student"] = export_trt82_onnx(
        FixedTimestepStudent(student, t=999),
        (torch.randn(1, 9, 32, 32),),
        ["cond"],
        ["z0_hat"],
        onnx_dir / "tinyunet_student.onnx",
    )
    del student

    # 3. TAESD-Lite CCIC-only decoder
    lite_ck = cfg.get("pools", {}).get("taesd_lite_ckpt") or TAESD_LITE_CCIC_CKPT
    lite = load_decoder("taesd_lite", None, lite_ckpt=lite_ck)
    exports["taesd_lite_ccic"] = export_trt82_onnx(
        lite,
        (torch.randn(1, 4, 32, 32),),
        ["latent"],
        ["image"],
        onnx_dir / "taesd_lite_ccic.onnx",
    )
    del lite

    # 4. TAESD Encoder (needed by CoRe-Edge on unlabelled target patches)
    from diffusers import AutoencoderTiny
    vae = AutoencoderTiny.from_pretrained("madebyollin/taesd", torch_dtype=torch.float32).cpu().eval()
    scaling = float(getattr(vae.config, "scaling_factor", 1.0))
    exports["taesd_encoder"] = export_trt82_onnx(
        TAESDEncoderWrapper(vae, scaling),
        (torch.randn(1, 3, 256, 256),),
        ["image"],
        ["latent"],
        onnx_dir / "taesd_encoder.onnx",
    )
    del vae

    # 5 & 6. Edge Crack Segmenters (MobileNetV3-UNet + ResNet18-UNet, CCIC-pretrained)
    for seg_name in ("mobilenetv3_unet", "resnet18_unet"):
        enc = "ccic" if (work_dir(cfg) / "ccic_pretrain" / f"{seg_name}.pt").exists() else "imagenet"
        net = build_net(seg_name, enc, cfg)
        net_trt = replace_hard_activations_for_trt82(net)
        exports[seg_name] = export_trt82_onnx(
            net_trt,
            (torch.randn(1, 3, 256, 256),),
            ["image"],
            ["logits"],
            onnx_dir / f"{seg_name}.onnx",
        )
        del net, net_trt

    # Sample patches for ARM CPU post-proc benchmark
    _build_sample_payload(cfg, gdir, stage_dir / "samples" / "nano_samples.npz", n_samples=20)

    # Write Python-3.6-compatible benchmark kit
    (stage_dir / "run_nano_bench.sh").write_text(NANO_RUN_SH)
    os.chmod(stage_dir / "run_nano_bench.sh", 0o755)
    (stage_dir / "bench_cpu_postproc.py").write_text(NANO_CPU_BENCH_PY)
    (stage_dir / "parse_nano_stageD.py").write_text(NANO_PARSE_PY)
    (stage_dir / "README_JETSON_NANO.md").write_text(NANO_README_MD)

    manifest = dict(
        created=time.ctime(),
        target_device="NVIDIA Jetson Nano 4GB (Maxwell sm_53, TensorRT 8.2.1)",
        source_rep=rep,
        source_n=n,
        onnx_opset=ONNX_OPSET,
        onnx_max_ir=ONNX_MAX_IR,
        exports=exports,
        seconds=round(time.perf_counter() - t0, 1),
    )
    write_json(stage_dir / "export_manifest.json", manifest)

    tar_fp = stage_dir.parent / "jetson_nano_bundle.tar.gz"
    with tarfile.open(tar_fp, "w:gz") as tf:
        tf.add(stage_dir, arcname="jetson_nano_bundle")
    log(f"[jetson-export] PACKED {tar_fp} ({tar_fp.stat().st_size / (1024 * 1024):.2f} MB) in {manifest['seconds']}s")
    return tar_fp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/paper/iad.yaml")
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()
    export_bundle(load_config(a.config), rep=a.rep, n=a.n, out_dir=Path(a.out_dir) if a.out_dir else None)


if __name__ == "__main__":
    main()

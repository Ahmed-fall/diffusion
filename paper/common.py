"""Shared paths, IO and helpers for the paper pipeline."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
CRACK500 = ROOT / "data/raw/crack500"
CCIC_MASTER = ROOT / "data/manifests/ccic_master_manifest.csv"
CCIC_BASE_SUBSET = ROOT / "data/manifests/subset_seed_1000_balanced.csv"
CCIC_SCARCITY = ROOT / "data/manifests/subset_scarcity_50_pos.csv"
CCIC_VAL_LOCKED = ROOT / "data/manifests/val_locked_1000_balanced.csv"
BASE_LDM_CKPT = ROOT / "experiments/EXP_003_latent_tiny_ldm/checkpoints/ckpt_step_015000.pt"
TAESD_LITE_CCIC_CKPT = ROOT / "experiments/EXP_020_taesd_lite/taesd_lite_ccic.pt"
TAESD_LITE_LEGACY_CKPT = ROOT / "experiments/EXP_020_taesd_lite/taesd_lite_decoder.pt"
PAVEMENT_ZIPS = ROOT / "data/raw/pavement_crack_datasets/pavement crack datasets"
_REPO_ANCHORS = ("data/", "experiments/", "records/", "configs/", "scripts/", "exports/")

_MODULES: dict[str, object] = {}


def resolve_repo_path(p) -> str:
    """Relocate stale absolute paths from another host (e.g. /home/ahmed/projects/diffRes/...) onto ROOT."""
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return ""
    s = str(p).strip()
    if not s:
        return ""
    fp = Path(s)
    if fp.exists():
        return str(fp.resolve())
    posix = s.replace("\\", "/")
    for anc in _REPO_ANCHORS:
        idx = posix.find(anc)
        if idx != -1:
            cand = ROOT / posix[idx:]
            if cand.exists():
                return str(cand.resolve())
    return s


def read_manifest_csv(csv_path, path_cols=("filepath", "mask_filepath", "source_image")):
    """Read a manifest CSV and relocate any stale repo paths to the current ROOT."""
    import pandas as pd
    df = pd.read_csv(csv_path)
    for col in path_cols:
        if col in df.columns:
            df[col] = df[col].map(resolve_repo_path)
    return df


def hf_cache_has(repo_id: str) -> bool:
    """Return True if the local Hugging Face hub cache already holds a snapshot of repo_id."""
    hub = Path(os.environ.get("HF_HUB_CACHE", Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"))
    snaps = hub / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    return snaps.is_dir() and any(snaps.iterdir())


def amp_dtype():
    """bfloat16 on Ampere+ (sm_80+); float16 on older CUDA GPUs such as Turing sm_75."""
    import torch
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float16


def make_grad_scaler(dtype=None):
    """GradScaler enabled only when training in float16 (no-op for bfloat16/CPU)."""
    import torch
    if dtype is None:
        dtype = amp_dtype()
    enabled = (dtype == torch.float16) and torch.cuda.is_available()
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def visible_gpus() -> list[str | None]:
    """GPU IDs for worker sharding: PAPER_GPUS env var if set, else all CUDA devices automatically."""
    env = os.environ.get("PAPER_GPUS", "").strip()
    if env:
        return [g.strip() for g in env.split(",") if g.strip()]
    try:
        import torch
        n = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if n > 0:
            return [str(i) for i in range(n)]
    except Exception:
        pass
    return [None]


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and not v.get("_replace", False):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = {kk: vv for kk, vv in v.items() if kk != "_replace"} if isinstance(v, dict) else v
    return out


def load_config(path: str | Path) -> dict:
    """YAML config; ``inherit: other.yaml`` deep-merges this file over another (lists replace)."""
    path = Path(path)
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if cfg.get("inherit"):
        parent = load_config(path.parent / cfg.pop("inherit"))
        parent.pop("_path", None)
        cfg = _deep_merge(parent, cfg)
    cfg["_path"] = str(path)
    cfg.setdefault("work_dir", "experiments/paper")
    cfg["work_dir"] = str((ROOT / cfg["work_dir"]).resolve())
    return cfg


def work_dir(cfg: dict) -> Path:
    p = Path(cfg["work_dir"])
    p.mkdir(parents=True, exist_ok=True)
    return p


def manifests_dir(cfg: dict) -> Path:
    p = Path(cfg.get("manifests_dir", ROOT / "data/manifests/paper"))
    if not p.is_absolute():
        p = ROOT / p
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_script(fname: str, modname: str | None = None):
    """Import a numbered script from scripts/ once (cached)."""
    modname = modname or "s_" + Path(fname).stem.replace("-", "_")
    if modname in _MODULES:
        return _MODULES[modname]
    spec = importlib.util.spec_from_file_location(modname, str(SCRIPTS / fname))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    _MODULES[modname] = mod
    return mod


def set_seed(s: int):
    import torch
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def read_rgb_256(p) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB").resize((256, 256), Image.BILINEAR), np.uint8)


def read_mask_256(p) -> np.ndarray:
    return (np.asarray(Image.open(p).convert("L").resize((256, 256), Image.NEAREST), np.uint8) > 127).astype(np.uint8)


def read_square_256(p) -> np.ndarray:
    im = Image.open(p).convert("RGB")
    s = min(im.size)
    im = im.crop(((im.width - s) // 2, (im.height - s) // 2, (im.width + s) // 2, (im.height + s) // 2))
    return np.asarray(im.resize((256, 256), Image.BILINEAR), np.uint8)


def md5_file(p) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def crack500_parent(path_or_name) -> str:
    """CRACK500 crops are named <date>_<time>_<x>_<y>; the first two fields name the source photo."""
    return "_".join(Path(str(path_or_name)).stem.split("_")[:2])


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def read_json(path):
    with open(path) as f:
        return json.load(f)


@contextmanager
def timed(record: dict, key: str):
    t0 = time.perf_counter()
    yield
    record[key] = round(time.perf_counter() - t0, 2)


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save_npz_atomic(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


class PowerMeter:
    """Samples GPU board power with nvidia-smi (100 ms) and integrates energy in joules.

    Use as a context manager around a GPU workload; read .joules and .seconds after.
    Readings include anything else running on the GPU, so measure on an idle device.
    """

    def __init__(self, gpu_index: int | None = None, period_ms: int = 100):
        if gpu_index is None:
            cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
            gpu_index = int(cvd) if cvd.isdigit() else 0
        self.gpu, self.period = gpu_index, period_ms
        self.samples: list[tuple[float, float]] = []
        self.joules = self.seconds = 0.0

    def __enter__(self):
        import subprocess
        import threading
        self.t0 = time.perf_counter()
        try:
            self.proc = subprocess.Popen(
                ["nvidia-smi", "-i", str(self.gpu), "--query-gpu=power.draw", "--format=csv,noheader,nounits",
                 "-lms", str(self.period)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except FileNotFoundError:
            self.proc = None
            return self

        def reader():
            for line in self.proc.stdout:
                try:
                    self.samples.append((time.perf_counter(), float(line.strip())))
                except ValueError:
                    pass
        self.th = threading.Thread(target=reader, daemon=True)
        self.th.start()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.t0
        if self.proc is not None:
            self.proc.terminate()
            self.proc.wait(timeout=5)
            self.th.join(timeout=2)
        if len(self.samples) >= 2:
            ts = np.array([s[0] for s in self.samples])
            ps = np.array([s[1] for s in self.samples])
            self.joules = float(np.trapezoid(ps, ts) if hasattr(np, "trapezoid") else np.trapz(ps, ts))
            self.mean_watts = float(ps.mean())
        return False

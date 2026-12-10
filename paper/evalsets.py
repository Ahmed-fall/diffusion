"""Evaluation sets cached as 256x256 uint8 arrays (one .npz each).

  crack500_test           official CRACK500 test (1,124)
  val_rep<r>              replicate validation set (<= 50 images, primary)
  val_full                official val minus test-shared photos (sensitivity only)
  cfd, cracktree200, ael, gaps384   cross-dataset tests from the local FPHBN archive
  deepcrack               cross-dataset test, downloaded from the DeepCrack GitHub release

Cross-dataset images are resized to 256x256 exactly like CRACK500 (the training
convention). Masks use nearest-neighbour resizing; thin-crack datasets are also
scored with a 2-pixel tolerance F1 in paper/seg.py.
"""
from __future__ import annotations

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .common import PAVEMENT_ZIPS, ROOT, load_config, log, manifests_dir, read_mask_256, read_rgb_256, save_npz_atomic, work_dir

DEEPCRACK_URL = "https://github.com/yhlleo/DeepCrack/raw/master/dataset/DeepCrack.zip"
ARCHIVES = {
    "cfd": ("CFD/cfd_image.zip", "CFD/cfd_gt.zip"),
    "cracktree200": ("cracktree200/cracktree200rgb.zip", "cracktree200/cracktree200_gt.zip"),
    "ael": ("AEL/img.zip", "AEL/gt.zip"),
    "gaps384": ("GAPS384/croppedimg.zip", "GAPS384/croppedgt.zip"),
}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif"}


def cache_dir(cfg) -> Path:
    p = work_dir(cfg) / "cache" / "evalsets"
    p.mkdir(parents=True, exist_ok=True)
    return p


def safe_extract(zip_fp: Path, dest: Path):
    """Extract an archive into its own directory, refusing paths that escape it."""
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_fp) as z:
        for m in z.infolist():
            target = (dest / m.filename).resolve()
            if not str(target).startswith(str(dest.resolve())):
                raise RuntimeError(f"unsafe path in {zip_fp}: {m.filename}")
        z.extractall(dest)


def norm_stem(stem: str) -> str:
    s = stem
    if s.startswith("Im_"):
        s = s[3:]
    if s.endswith("or"):
        s = s[:-2]
    return s


def pair_dirs(img_root: Path, gt_root: Path) -> list[tuple[Path, Path]]:
    gts = {norm_stem(p.stem): p for p in gt_root.rglob("*") if p.suffix.lower() in IMG_EXT}
    pairs = []
    for p in sorted(img_root.rglob("*")):
        if p.suffix.lower() in IMG_EXT and norm_stem(p.stem) in gts:
            pairs.append((p, gts[norm_stem(p.stem)]))
    return pairs


def read_gt_256(p) -> np.ndarray:
    """Binary GT at 256x256 for masks stored as 0/255, 0/1 or with crack = dark on white."""
    a = np.asarray(Image.open(p).convert("L").resize((256, 256), Image.NEAREST))
    m = a > (127 if a.max() > 1 else 0)
    if m.mean() > 0.5:  # inverted convention (white background, black cracks)
        m = ~m
    return m.astype(np.uint8)


def to_npz(pairs, out_fp: Path, name: str):
    xs = np.stack([read_rgb_256(a) for a, _ in pairs])
    ys = np.stack([read_gt_256(b) for _, b in pairs])
    save_npz_atomic(out_fp, imgs=xs, masks=ys, names=np.array([str(a.name) for a, _ in pairs]))
    log(f"[evalsets] {name}: {len(pairs)} pairs, crack pixels {ys.mean() * 100:.2f}%")


def from_manifest(csv: Path, out_fp: Path, name: str):
    df = pd.read_csv(csv)
    to_npz([(Path(a), Path(b)) for a, b in zip(df["filepath"], df["mask_filepath"])], out_fp, name)


def prepare_archive(name: str, cfg: dict, out_fp: Path):
    img_zip, gt_zip = (PAVEMENT_ZIPS / a for a in ARCHIVES[name])
    raw = work_dir(cfg) / "cache" / "raw_ext" / name
    if not raw.exists():
        safe_extract(img_zip, raw / "img")
        safe_extract(gt_zip, raw / "gt")
    pairs = pair_dirs(raw / "img", raw / "gt")
    if not pairs:
        raise RuntimeError(f"no image/mask pairs found for {name}")
    to_npz(pairs, out_fp, name)


def download_resumable(url: str, dest: Path, attempts: int = 8):
    """GitHub raw downloads can stall; resume the .part file with HTTP Range requests."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = Path(str(dest) + ".part")
    for k in range(attempts):
        have = part.stat().st_size if part.exists() else 0
        log(f"[evalsets] downloading {url} (attempt {k + 1}, resume at {have / 1e6:.1f} MB)")
        headers = {"User-Agent": "python-urllib"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                total = r.headers.get("Content-Range", "").split("/")[-1] or r.headers.get("Content-Length")
                if have and r.status != 206:  # server ignored Range: restart
                    part.unlink()
                    have = 0
                with open(part, "ab") as f:
                    shutil.copyfileobj(r, f)
            if total and part.stat().st_size >= int(total):
                part.rename(dest)
                return
        except (TimeoutError, OSError) as e:
            log(f"[evalsets] download interrupted ({type(e).__name__}); retrying")
    raise TimeoutError(f"could not download {url} after {attempts} attempts")


def prepare_deepcrack(cfg: dict, out_fp: Path) -> bool:
    raw = work_dir(cfg) / "cache" / "raw_ext" / "deepcrack"
    shared_zip = ROOT / "data" / "raw" / "DeepCrack.zip"
    zip_fp = shared_zip if shared_zip.exists() else (raw.parent / "DeepCrack.zip")
    try:
        if not zip_fp.exists():
            download_resumable(DEEPCRACK_URL, zip_fp)
        if not raw.exists():
            safe_extract(zip_fp, raw)
    except Exception as e:  # network may be unavailable; the stage stays re-runnable
        log(f"[evalsets] WARNING DeepCrack unavailable ({type(e).__name__}: {e}); skipping")
        return False
    img_dirs = [p for p in raw.rglob("test_img") if p.is_dir()]
    lab_dirs = [p for p in raw.rglob("test_lab") if p.is_dir()]
    if not img_dirs or not lab_dirs:
        log("[evalsets] WARNING DeepCrack archive layout not recognised (expected test_img/test_lab)")
        return False
    to_npz(pair_dirs(img_dirs[0], lab_dirs[0]), out_fp, "deepcrack")
    return True


def build(cfg: dict) -> dict:
    out = cache_dir(cfg)
    md = manifests_dir(cfg)
    done = {}
    jobs = {"crack500_test": md / "test.csv", "val_full": md / "val_full.csv"}
    if (md / "val_holdout.csv").exists():
        jobs["val_holdout"] = md / "val_holdout.csv"
    for r in range(int(cfg["splits"]["replicates"])):
        jobs[f"val_rep{r}"] = md / f"rep{r}" / "val.csv"
    for name, csv in jobs.items():
        fp = out / f"{name}.npz"
        if not fp.exists():
            from_manifest(csv, fp, name)
        done[name] = str(fp)
    for name in cfg.get("cross_datasets", []):
        fp = out / f"{name}.npz"
        if not fp.exists():
            if name == "deepcrack":
                if not prepare_deepcrack(cfg, fp):
                    continue
            else:
                prepare_archive(name, cfg, fp)
        done[name] = str(fp)
    return done


def load(cfg: dict, name: str):
    z = np.load(cache_dir(cfg) / f"{name}.npz")
    return z["imgs"], z["masks"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    build(load_config(ap.parse_args().config))


if __name__ == "__main__":
    main()

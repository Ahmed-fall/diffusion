"""Crack-free background pools per replicate and label budget.

Sources (both cheap, no pixel labels needed beyond the N labelled images):
  * CCIC negatives (image-level "no crack" label), train split only.
  * Certified crack-free 256x256 windows cut from the N labelled CRACK500
    training images (window contains zero GT-mask pixels).
Every row records ``source_image`` so the leakage audit can trace it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .common import CCIC_MASTER, CCIC_SCARCITY, CCIC_VAL_LOCKED, log, read_manifest_csv


def ccic_negatives(n: int, seed: int) -> list[str]:
    """The 50 legacy scarcity negatives first (continuity), then more train negatives."""
    legacy = read_manifest_csv(CCIC_SCARCITY)
    legacy = [str(Path(p).resolve()) for p in legacy.loc[legacy["label"] == 0, "filepath"]]
    if n <= len(legacy):
        return legacy[:n]
    master = read_manifest_csv(CCIC_MASTER)
    val_locked = set(str(Path(p).resolve()) for p in read_manifest_csv(CCIC_VAL_LOCKED)["filepath"])
    pool = master[(master["label"] == 0) & (master["split"] == "train") & (~master["is_near_duplicate"])]
    pool = [str(Path(p).resolve()) for p in pool["filepath"]]
    pool = [p for p in pool if p not in val_locked and p not in set(legacy)]
    rng = np.random.default_rng(seed)
    extra = rng.choice(pool, size=min(n - len(legacy), len(pool)), replace=False).tolist()
    return legacy + extra


def crack_free_windows(img_path, mask_path, k, rng, crop=256, tries=60):
    img = Image.open(img_path).convert("RGB")
    mk = np.asarray(Image.open(mask_path).convert("L")) > 127
    iw, ih = img.size
    if iw < crop or ih < crop:
        return []
    out, seen = [], set()
    for _ in range(tries):
        if len(out) >= k:
            break
        x0 = int(rng.integers(0, iw - crop + 1))
        y0 = int(rng.integers(0, ih - crop + 1))
        key = (x0 // 32, y0 // 32)  # avoid near-identical windows
        if key in seen:
            continue
        if not mk[y0:y0 + crop, x0:x0 + crop].any():
            seen.add(key)
            out.append((img.crop((x0, y0, x0 + crop, y0 + crop)), x0, y0))
    return out


def build_pool(train_csv, out_csv, crop_dir, n_ccic=50, crops_per_image=1, seed=42, tries=60) -> pd.DataFrame:
    out_csv, crop_dir = Path(out_csv), Path(crop_dir)
    if out_csv.exists():
        return pd.read_csv(out_csv)
    crop_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in ccic_negatives(n_ccic, seed):
        rows.append(dict(filepath=p, source="ccic_negative", box_x0=-1, box_y0=-1, size=256,
                         mask_path="", source_image=p))
    rng = np.random.default_rng(seed)
    tr = read_manifest_csv(train_csv)
    for i, r in enumerate(tr.itertuples()):
        for j, (im, x0, y0) in enumerate(crack_free_windows(r.filepath, r.mask_filepath, crops_per_image, rng, tries=tries)):
            fp = crop_dir / f"bg_c5_{i:04d}_{j:02d}.png"
            im.save(fp)
            rows.append(dict(filepath=str(fp.resolve()), source="crack500_nocrack", box_x0=x0, box_y0=y0,
                             size=256, mask_path=r.mask_filepath, source_image=r.filepath))
    df = pd.DataFrame(rows)
    n_c5 = int((df["source"] == "crack500_nocrack").sum())
    if n_c5 == 0:
        raise RuntimeError(f"no crack-free CRACK500 windows found for {train_csv}")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    log(f"[bg] {out_csv.name}: {len(df)} backgrounds (ccic {len(df) - n_c5}, crack500 {n_c5})")
    return df

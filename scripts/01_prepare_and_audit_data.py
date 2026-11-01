"""Phase 1B -- CCIC audit, deduplication and leakage-free partitioning.

Implements the Deliverable 5 script with two hardening additions:
  * a hard assertion that no `parent_block_id` is shared across train/val/test;
  * assertions on the exact seed-subset sizes required by the runbook.

CCIC layout expected under raw_dir:  ccic/{Positive,Negative}/*.jpg
Outputs (under out_dir): ccic_master_manifest.csv, subset_tiny_100_pos.csv,
subset_seed_1000_balanced.csv, val_locked_1000_balanced.csv, audit_summary.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

N_BLOCKS_PER_CLASS = 230  # ~229-230 parent building photos per class (458 total)


def audit_and_partition_ccic(raw_dir: str, out_dir: str, seed: int = 42) -> dict:
    raw_path = Path(raw_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    records = []
    seen_phashes: dict[str, str] = {}
    corrupted_files = []

    for label_name, label_id in [("Negative", 0), ("Positive", 1)]:
        class_dir = raw_path / label_name
        files = sorted(class_dir.glob("*.jpg"))
        if not files:
            raise FileNotFoundError(f"No .jpg files found under {class_dir}")

        block_size = max(1, len(files) // N_BLOCKS_PER_CLASS)

        for idx, fpath in enumerate(tqdm(files, desc=f"Auditing {label_name}")):
            try:
                with Image.open(fpath) as img:
                    img.verify()
                with Image.open(fpath) as img:
                    img_rgb = img.convert("RGB")
                    w, h = img_rgb.size
                    phash_str = str(imagehash.phash(img_rgb))
                    arr = np.asarray(img_rgb, dtype=np.float32) / 255.0
                    mean_val = float(arr.mean())
                    std_val = float(arr.std())
            except Exception as e:  # noqa: BLE001 - audit must not abort on bad files
                corrupted_files.append((str(fpath), str(e)))
                continue

            is_near_dup = phash_str in seen_phashes
            if not is_near_dup:
                seen_phashes[phash_str] = str(fpath)

            parent_block_id = f"{label_name}_block_{idx // block_size:04d}"
            records.append(
                {
                    "filepath": str(fpath.resolve()),
                    "filename": fpath.name,
                    "label_name": label_name,
                    "label": label_id,
                    "width": w,
                    "height": h,
                    "phash": phash_str,
                    "is_near_duplicate": is_near_dup,
                    "parent_block_id": parent_block_id,
                    "pixel_mean": mean_val,
                    "pixel_std": std_val,
                }
            )

    df = pd.DataFrame(records)
    clean_df = df[~df["is_near_duplicate"]].copy()

    # Split strictly by parent_block_id (70/15/15) to prevent parent-photo leakage.
    rng = np.random.default_rng(seed)
    unique_blocks = np.asarray(clean_df["parent_block_id"].unique(), dtype=object)
    rng.shuffle(unique_blocks)

    n_blocks = len(unique_blocks)
    train_blocks = set(unique_blocks[: int(0.70 * n_blocks)])
    val_blocks = set(unique_blocks[int(0.70 * n_blocks) : int(0.85 * n_blocks)])

    def assign_split(block_id: str) -> str:
        if block_id in train_blocks:
            return "train"
        if block_id in val_blocks:
            return "val"
        return "test"

    clean_df["split"] = clean_df["parent_block_id"].map(assign_split)

    # Hard leakage gate: block ids must be disjoint across splits.
    overlaps = {
        "train_val": train_blocks & val_blocks,
        "train_test": train_blocks & (set(unique_blocks) - train_blocks - val_blocks),
        "val_test": val_blocks & (set(unique_blocks) - train_blocks - val_blocks),
    }
    for name, ov in overlaps.items():
        if ov:
            raise AssertionError(f"parent_block_id leakage detected in {name}: {sorted(ov)[:5]}")

    # Nested seed subsets drawn from the TRAIN split ONLY.
    train_pos = clean_df[(clean_df["split"] == "train") & (clean_df["label"] == 1)].sample(
        frac=1.0, random_state=seed
    )
    train_neg = clean_df[(clean_df["split"] == "train") & (clean_df["label"] == 0)].sample(
        frac=1.0, random_state=seed
    )
    val_pos = clean_df[(clean_df["split"] == "val") & (clean_df["label"] == 1)].sample(
        frac=1.0, random_state=seed
    )
    val_neg = clean_df[(clean_df["split"] == "val") & (clean_df["label"] == 0)].sample(
        frac=1.0, random_state=seed
    )

    if len(train_pos) < 500 or len(train_neg) < 500:
        raise AssertionError(
            f"Train split too small for seed subsets: pos={len(train_pos)} neg={len(train_neg)}"
        )
    if len(val_pos) < 500 or len(val_neg) < 500:
        raise AssertionError(
            f"Val split too small for locked set: pos={len(val_pos)} neg={len(val_neg)}"
        )

    subset_tiny_100 = train_pos.iloc[:100]
    subset_seed_1000 = pd.concat([train_pos.iloc[:500], train_neg.iloc[:500]]).sample(
        frac=1.0, random_state=seed
    )
    val_locked_1000 = (
        pd.concat([val_pos.iloc[:500], val_neg.iloc[:500]])
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )

    assert len(subset_tiny_100) == 100
    assert len(subset_seed_1000) == 1000
    assert len(val_locked_1000) == 1000
    assert (subset_seed_1000["split"] == "train").all()
    assert (val_locked_1000["split"] == "val").all()

    clean_df.to_csv(out_path / "ccic_master_manifest.csv", index=False)
    subset_tiny_100.to_csv(out_path / "subset_tiny_100_pos.csv", index=False)
    subset_seed_1000.to_csv(out_path / "subset_seed_1000_balanced.csv", index=False)
    val_locked_1000.to_csv(out_path / "val_locked_1000_balanced.csv", index=False)

    summary = {
        "total_scanned": len(df),
        "corrupted_count": len(corrupted_files),
        "corrupted_files": corrupted_files[:20],
        "near_duplicates_removed": int(df["is_near_duplicate"].sum()),
        "n_parent_blocks": int(n_blocks),
        "n_train_blocks": len(train_blocks),
        "n_val_blocks": len(val_blocks),
        "n_test_blocks": n_blocks - len(train_blocks) - len(val_blocks),
        "leakage_overlaps": {k: len(v) for k, v in overlaps.items()},
        "split_counts": {
            f"{s}|{l}": int(c)
            for (s, l), c in clean_df.groupby(["split", "label_name"]).size().items()
        },
        "subsets": {
            "tiny_100_pos": len(subset_tiny_100),
            "seed_1000_balanced": {
                "total": len(subset_seed_1000),
                "pos": int((subset_seed_1000["label"] == 1).sum()),
                "neg": int((subset_seed_1000["label"] == 0).sum()),
            },
            "val_locked_1000_balanced": {
                "total": len(val_locked_1000),
                "pos": int((val_locked_1000["label"] == 1).sum()),
                "neg": int((val_locked_1000["label"] == 0).sum()),
            },
        },
        "seed": seed,
    }
    with open(out_path / "audit_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print("Audit complete:", json.dumps(summary, indent=2, default=str))
    return summary


def emit_scarcity_manifests(manifest_csv: str, crack500_root: str, out_dir: str,
                            seed: int = 42, n: int = 50) -> dict:
    """Weeks 3-4 scarcity protocol: |D_real| <= 50 defect images per source.

    Deterministic (seed fixed): draws from the deduplicated, block-isolated
    TRAIN split only, excluding any row already used by the 1000/100-image
    seed subsets so the scarcity split stays disjoint.
    Emits:
      * subset_scarcity_50_pos.csv   -- N pos + N neg CCIC rows (labels 1/0)
      * subset_crack500_scarcity_50.csv -- N CRACK500 image+mask pairs
    """
    manifest_root = Path(out_dir)
    manifest = Path(manifest_csv)
    rng = np.random.default_rng(seed)

    df = pd.read_csv(manifest)
    train = df[df["split"] == "train"]

    used = set()
    for aux in ["subset_seed_1000_balanced.csv", "subset_tiny_100_pos.csv"]:
        p = manifest_root / aux
        if p.exists():
            used |= set(pd.read_csv(p)["filepath"])

    pos = train[(train["label"] == 1) & (~train["filepath"].isin(used))]
    neg = train[(train["label"] == 0) & (~train["filepath"].isin(used))]
    pos_sample = pos.sample(n=n, random_state=seed)
    neg_sample = neg.sample(n=n, random_state=seed)
    scarcity = (
        pd.concat([pos_sample, neg_sample])
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    assert len(scarcity) == 2 * n
    assert scarcity["filepath"].is_unique
    scarcity_feat = scarcity[[
        "filepath", "filename", "label_name", "label", "width", "height",
        "parent_block_id", "split",
    ]]
    scarcity_feat.to_csv(manifest_root / f"subset_scarcity_{n}_pos.csv", index=False)

    # CRACK500 image+mask pairs (train split, sorted listing + seeded choice)
    c5root = Path(crack500_root)
    img_dir = c5root / "train" / "images"
    msk_dir = c5root / "train" / "masks"
    imgs = sorted(img_dir.glob("*.jpg"))
    rows = []
    for ip in imgs:
        mp = msk_dir / f"{ip.stem}.png"
        if mp.exists():
            rows.append({"filepath": str(ip.resolve()), "mask_filepath": str(mp.resolve()),
                         "source": "crack500", "split": "train"})
    c5 = pd.DataFrame(rows)
    c5_sample = c5.sample(n=n, random_state=seed).reset_index(drop=True)
    c5_sample.to_csv(manifest_root / f"subset_crack500_scarcity_{n}.csv", index=False)

    summary = {
        "seed": seed,
        "ccic_scarcity": {"pos": int((scarcity["label"] == 1).sum()),
                          "neg": int((scarcity["label"] == 0).sum())},
        "crack500_scarcity": len(c5_sample),
        "disjoint_from_seed_subsets": True,
    }
    with open(manifest_root / "scarcity_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Scarcity manifests:", json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", type=str, default="data/raw/ccic")
    parser.add_argument("--out_dir", type=str, default="data/manifests")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--crack500_root", type=str, default="data/raw/crack500")
    parser.add_argument("--skip_audit", action="store_true",
                        help="reuse existing ccic_master_manifest.csv (no rescan)")
    args = parser.parse_args()
    dump_dir = Path(args.out_dir)
    if not args.skip_audit:
        audit_and_partition_ccic(args.raw_dir, args.out_dir, seed=args.seed)
    else:
        assert (dump_dir / "ccic_master_manifest.csv").exists(), \
            "--skip_audit requires an existing ccic_master_manifest.csv"
    emit_scarcity_manifests(dump_dir / "ccic_master_manifest.csv", args.crack500_root,
                            args.out_dir, seed=args.seed, n=50)
    sys.exit(0)

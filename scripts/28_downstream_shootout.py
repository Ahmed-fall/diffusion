#!/usr/bin/env python3
"""Downstream 7-arm crack-classifier shootout on the CCIC test split.

Arms: real_only, EXP-003b base LDM, EXP-014 teacher, EXP-015 student,
EXP-016 D_syn, CutPaste, and cv2.seamlessClone (NORMAL_CLONE).

The script audits source/test zero overlap, builds matched 500-sample pools from
the exact training sources, trains ImageNet-pretrained ResNet-18 and
MobileNetV3-Small for 5 seeds with a class-balanced fixed-size sampler,
selects thresholds only on the real validation split, and reports per-seed and
mean+/-std test AUROC / PR-AUC / F1 / Recall@95%Precision with paired
t-test and Wilcoxon p-values versus real_only.
"""
import argparse
import gc
import hashlib
import importlib.util
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

DEV = os.environ.get("EDGE_DEV", "cuda")
SEED = int(os.environ.get("EDGE_SEED", "42"))
DEFAULT_OUT = "experiments/downstream_shootout"
EXP003B = "experiments/EXP_003b_snredge_latent/checkpoints/ckpt_step_020000.pt"
EXP016_DIR = "data/synthetic/dsyn_500_accepted_v2"
STUDENT = "experiments/EXP_015_student_direct_x0/ckpt_student_direct_x0.pt"
TEACHER = "experiments/EXP_014_masked_inpaint_teacher_geomaug/ckpt_inpaint_teacher.pt"
TEACHER_BASE = "experiments/EXP_003_latent_tiny_ldm/checkpoints/ckpt_step_015000.pt"
EXPECT_COND = "clean_bg_hardlatent_geomaug_local_v1"
ARMS = ["real_only", "exp003b", "exp014_teacher", "exp015_student",
        "exp016_dsyn", "cutpaste", "seamless_clone"]
POOL_ARMS = ["exp003b", "exp014_teacher", "exp015_student", "cutpaste", "seamless_clone"]
MODELS = ["resnet18", "mobilenet_v3_small"]
IMAGE_CACHE = {}


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


S12 = load_module("scripts/12_rejection_gate_and_dsyn.py", "m12_downstream")
S11G = load_module("scripts/11g_train_direct_x0_student.py", "m11g_downstream")
M11 = S12.M11
E04B = S12.E04B


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_256(path, mode=Image.BICUBIC):
    img = Image.open(path).convert("RGB")
    return np.asarray(img.resize((256, 256), mode), np.uint8)


def read_bg_256(path):
    img = Image.open(path).convert("RGB")
    s = min(img.size)
    img = img.crop(((img.width - s) // 2, (img.height - s) // 2,
                    (img.width + s) // 2, (img.height + s) // 2)).resize(
        (256, 256), Image.BILINEAR)
    return np.asarray(img, np.uint8)


def cached_256(path):
    key = str(path)
    if key not in IMAGE_CACHE:
        IMAGE_CACHE[key] = read_256(path)
    return IMAGE_CACHE[key]


def save_grid(imgs, path, cols=4):
    n = min(len(imgs), cols * cols)
    rows = []
    for i in range(0, n, cols):
        row = imgs[i:min(i + cols, n)]
        while len(row) < cols:
            row.append(np.zeros_like(imgs[0]))
        rows.append(np.concatenate(row, axis=1))
    Image.fromarray(np.concatenate(rows, axis=0)).save(path)


def md5_file(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def balanced_rows(df, n_per_class, rng, label_col="label"):
    pos = df[df[label_col] == 1].reset_index(drop=True)
    neg = df[df[label_col] == 0].reset_index(drop=True)
    if len(pos) < n_per_class or len(neg) < n_per_class:
        raise ValueError(f"need {n_per_class}/class, have {len(pos)} pos {len(neg)} neg")
    pi = rng.choice(len(pos), n_per_class, replace=False)
    ni = rng.choice(len(neg), n_per_class, replace=False)
    return pd.concat([pos.iloc[pi], neg.iloc[ni]], ignore_index=True)


def audit(args, out):
    master = pd.read_csv("data/manifests/ccic_master_manifest.csv")
    seed_df = pd.read_csv("data/manifests/subset_seed_1000_balanced.csv")
    val_df = pd.read_csv("data/manifests/val_locked_1000_balanced.csv")
    scarcity = pd.read_csv("data/manifests/subset_scarcity_50_pos.csv")
    c5 = pd.read_csv("data/manifests/subset_crack500_scarcity_50.csv")
    bg = pd.read_csv("data/manifests/background_manifest.csv")
    dsyn = pd.read_csv(Path(args.exp016_dir) / "dsyn_manifest.csv")

    rng = np.random.default_rng(2026)
    test = balanced_rows(master[master["split"] == "test"], args.test_per_class, rng)

    used = {}
    def add(paths, tag):
        for p in paths:
            used.setdefault(str(Path(p).resolve()), set()).add(tag)

    add(seed_df["filepath"], "subset_seed")
    add(val_df["filepath"], "val_locked")
    add(scarcity.loc[scarcity["label"] == 1, "filepath"], "scarcity_pos")
    add(c5["filepath"], "crack500_image")
    add(c5["mask_filepath"], "crack500_mask")
    add(bg["filepath"], "background")
    add(dsyn["bg_source"], "exp016_bg_source")
    used = {k: sorted(v) for k, v in used.items()}

    master_map = {str(Path(r.filepath).resolve()): (r.split, r.parent_block_id)
                  for r in master.itertuples()}
    used_blocks = {master_map[p][1] for p in used if p in master_map}
    test_paths = {str(Path(p).resolve()) for p in test["filepath"]}
    test_blocks = {str(b) for b in test["parent_block_id"]}
    test_master = {str(Path(p).resolve()) for p in master[master["split"] == "test"]["filepath"]}

    overlap = test_paths & set(used)
    block_overlap = test_blocks & {str(b) for b in used_blocks}
    not_master_test = test_paths - test_master

    used_hashes = {md5_file(p) for p in used if Path(p).exists()}
    test_hashes = {md5_file(p) for p in test_paths}
    hash_overlap = test_hashes & used_hashes

    teacher_pairs = torch.load("experiments/EXP_015_student_direct_x0/teacher_pairs.pt",
                               map_location="cpu", weights_only=False)
    train_masks = set(np.asarray(teacher_pairs["train_mask_ids"]).tolist())
    val_masks = set(np.asarray(teacher_pairs["val_mask_ids"]).tolist())
    eval_masks = set(np.asarray(teacher_pairs["eval_mask_ids"]).tolist())
    dsyn_masks = set(dsyn["hole_source_idx"].astype(int).tolist())
    bank = np.load("experiments/EXP_005_mask_synthesis/synthetic_masks_fp16.npy")

    checks = []
    def check(name, ok, detail):
        checks.append({"name": name, "pass": bool(ok), "detail": detail})

    check("test_paths_vs_used_zero", len(overlap) == 0, sorted(overlap)[:10])
    check("test_blocks_vs_used_zero", len(block_overlap) == 0, sorted(block_overlap)[:10])
    check("test_all_in_master_test", len(not_master_test) == 0, sorted(not_master_test)[:10])
    check("test_md5_vs_used_zero", len(hash_overlap) == 0, list(hash_overlap)[:10])
    check("background_vs_test_zero",
          len({str(Path(p).resolve()) for p in bg["filepath"]} & test_paths) == 0,
          "background manifest paths are train-only")
    check("val_vs_test_zero",
          len({str(Path(p).resolve()) for p in val_df["filepath"]} & test_paths) == 0,
          "val_locked is disjoint from test")
    check("seed_vs_test_zero",
          len({str(Path(p).resolve()) for p in seed_df["filepath"]} & test_paths) == 0,
          "subset_seed is train-only")
    check("student_mask_splits_disjoint",
          len(train_masks & val_masks) == len(train_masks & eval_masks) ==
          len(val_masks & eval_masks) == 0,
          f"train {len(train_masks)} val {len(val_masks)} eval {len(eval_masks)}")
    check("mask_bank_512", len(bank) == 512, f"n={len(bank)}")
    check("exp016_pool_500", len(dsyn) == 500, f"n={len(dsyn)}")
    check("exp016_mask_ids_in_bank", max(dsyn_masks) < len(bank), f"max={max(dsyn_masks)}")
    check("exp016_images_exist",
          all(Path(p).exists() for p in dsyn["syn_path"]),
          "all 500 syn_path exist")

    if not all(c["pass"] for c in checks):
        json.dump(dict(checks=checks), open(out / "audit.json", "w"), indent=2)
        raise RuntimeError("downstream audit failed; see audit.json")

    test_out = test[["filepath", "label", "parent_block_id"]].copy()
    test_out.to_csv(out / "test_manifest.csv", index=False)
    meta = dict(
        n_test=len(test), test_pos=int((test["label"] == 1).sum()),
        test_neg=int((test["label"] == 0).sum()),
        n_train_real=int(len(seed_df)), n_val_real=int(len(val_df)),
        n_background=len(bg), n_teacher_bases_ccic=int((scarcity["label"] == 1).sum()),
        n_teacher_bases_crack500=len(c5),
        n_used_paths=len(used), n_test_hashes=len(test_hashes),
        checks=checks,
        used_tags={k: int(v) for k, v in
                   pd.Series([t for v in used.values() for t in v]).value_counts().items()},
        exp016_pool=str(Path(args.exp016_dir)),
        mask_bank="experiments/EXP_005_mask_synthesis/synthetic_masks_fp16.npy",
        student_mask_ids=dict(train=len(train_masks), val=len(val_masks), eval=len(eval_masks)),
        exp016_unique_mask_ids=len(dsyn_masks),
    )
    json.dump(meta, open(out / "audit.json", "w"), indent=2)
    print(f"[audit] test {meta['test_pos']} pos / {meta['test_neg']} neg; "
          f"used paths {len(used)}; overlap 0; block overlap 0; md5 overlap 0", flush=True)
    return meta


def build_bases():
    pos = pd.read_csv("data/manifests/subset_scarcity_50_pos.csv")
    pos = pos[pos["label"] == 1]
    c5 = pd.read_csv("data/manifests/subset_crack500_scarcity_50.csv")
    bases = []
    for row in pos.itertuples():
        img = read_256(row.filepath, Image.BILINEAR)
        mask = M11.pseudo_mask_from_img(row.filepath).astype(np.float32)
        bases.append(dict(img=img, mask=mask, source_image=row.filepath,
                          source_mask="", family="ccic", tag=f"ccic:{row.filepath}"))
    for row in c5.itertuples():
        img = read_256(row.filepath, Image.BILINEAR)
        m = Image.open(row.mask_filepath).convert("L").resize((256, 256), Image.BILINEAR)
        mask = np.asarray(m, np.float32) / 255.0
        bases.append(dict(img=img, mask=mask, source_image=row.filepath,
                          source_mask=row.mask_filepath, family="crack500",
                          tag=f"c5:{row.filepath}"))
    return bases


def build_variants(bases):
    import cv2
    from skimage.morphology import dilation, disk
    variants = []
    for b in bases:
        img, mask = b["img"], b["mask"]
        hole = M11.make_hole(mask, dilate_px=6, feather=4.0)
        orig = dict(img=img, mask=mask, hole=hole, family=b["family"],
                    source_image=b["source_image"], source_mask=b["source_mask"],
                    variant="orig")
        aug_img, aug_mask = M11.augment_crack_geometry(
            Image.fromarray(img), mask, 1.5, 0.85)
        src_np = np.asarray(Image.fromarray(img).convert("RGB"), dtype=np.uint8)
        inpaint_mask = dilation(mask > 0.5, disk(2)).astype(np.uint8) * 255
        clean_src = cv2.inpaint(src_np, inpaint_mask, 5, cv2.INPAINT_TELEA)
        aug_hole = M11.make_hole(aug_mask, dilate_px=4)
        aug_np = np.asarray(aug_img.convert("RGB"), dtype=np.float32)
        aug_target = (aug_hole[..., None] * aug_np
                      + (1 - aug_hole[..., None]) * clean_src.astype(np.float32))
        aug_u8 = np.clip(np.rint(aug_target), 0, 255).astype(np.uint8)
        aug = dict(img=aug_u8, mask=aug_mask.astype(np.float32), hole=aug_hole,
                   family=b["family"], source_image=b["source_image"],
                   source_mask=b["source_mask"], variant="geom_aug")
        variants.append([orig, aug])
    return variants


def sample_triple(variants, bg_ccic, bg_c5, rng):
    bi = int(rng.integers(len(variants)))
    vi = int(rng.integers(2))
    v = variants[bi][vi]
    pool = bg_ccic if v["family"] == "ccic" else bg_c5
    bg_fp = pool[int(rng.integers(len(pool)))]
    bg = read_bg_256(bg_fp)
    flip = bool(rng.random() < 0.5)
    img, mask, hole = v["img"], v["mask"], v["hole"]
    if flip:
        img = img[:, ::-1].copy()
        mask = mask[:, ::-1].copy()
        hole = hole[:, ::-1].copy()
        bg = bg[:, ::-1].copy()
    return dict(img=img, mask=mask, hole=hole, bg=bg, bg_source=bg_fp,
                source_image=v["source_image"], source_mask=v["source_mask"],
                variant=v["variant"], flip=flip)


def cutpaste(img, mask, bg):
    ys, xs = np.nonzero(mask > 0.5)
    if len(ys) == 0:
        return bg.copy()
    m = 8
    y0, y1 = max(0, ys.min() - m), min(256, ys.max() + m + 1)
    x0, x1 = max(0, xs.min() - m), min(256, xs.max() + m + 1)
    patch = img[y0:y1, x0:x1].astype(np.float32)
    out = bg.astype(np.float32).copy()
    h, w = patch.shape[:2]
    ramp = min(4, max(1, min(h, w) // 4))
    ay = np.ones(h, np.float32)
    ax = np.ones(w, np.float32)
    ay[:ramp] = np.linspace(0, 1, ramp + 2)[1:-1]
    ay[-ramp:] = np.linspace(1, 0, ramp + 2)[1:-1]
    ax[:ramp] = np.linspace(0, 1, ramp + 2)[1:-1]
    ax[-ramp:] = np.linspace(1, 0, ramp + 2)[1:-1]
    a = (ay[:, None] * ax[None, :])[..., None]
    out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1 - a) + patch * a
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def seamless_clone(img, mask, bg):
    import cv2
    pad = 32
    src = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    dst = cv2.copyMakeBorder(bg, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    m = np.zeros((256 + 2 * pad, 256 + 2 * pad), np.uint8)
    m[pad:pad + 256, pad:pad + 256] = ((mask > 0.5).astype(np.uint8) * 255)
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return bg.copy()
    center = (int(xs.mean()), int(ys.mean()))
    out = cv2.seamlessClone(src, dst, m, center, cv2.NORMAL_CLONE)
    return out[pad:pad + 256, pad:pad + 256].copy()


def encode_bg_bf16(vae, scaling, bg_u8):
    x = torch.from_numpy(bg_u8).permute(0, 3, 1, 2).float() / 127.5 - 1.0
    zs = []
    for i in range(0, len(x), 16):
        with torch.autocast("cuda", torch.bfloat16):
            zb = vae.encode(x[i:i + 16].to(DEV)).latents
        zs.append((zb.float() * scaling).cpu())
    return torch.cat(zs)


def pool_ready(out, arm, n):
    fp = out / "pools" / arm / "manifest.csv"
    if not fp.exists():
        return False
    try:
        df = pd.read_csv(fp)
        return len(df) == n and all(Path(p).exists() for p in df["syn_path"])
    except Exception:
        return False


def all_pools_ready(out, n):
    return all(pool_ready(out, a, n) for a in POOL_ARMS)


def write_pool(out, arm, rows, n, cols=4):
    d = out / "pools" / arm
    d.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(d / "manifest.csv", index=False)
    imgs = [np.asarray(Image.open(p).convert("RGB")) for p in df["syn_path"].head(cols * cols)]
    save_grid(imgs, d / "grid.png", cols=cols)
    print(f"[pool] {arm}: {len(df)} images -> {d}", flush=True)


def generate_pools(args, out):
    n = args.n_pool
    if all_pools_ready(out, n) and not args.force:
        print("[pool] all five pools ready; skipping generation", flush=True)
        return
    pools = out / "pools"
    pools.mkdir(parents=True, exist_ok=True)
    bg = pd.read_csv("data/manifests/background_manifest.csv")
    bg_ccic = bg[bg["source"] == "ccic_negative"]["filepath"].tolist()
    bg_c5 = bg[bg["source"] == "crack500_nocrack"]["filepath"].tolist()
    bases = build_bases()
    variants = build_variants(bases)
    print(f"[pool] {len(bases)} bases, {len(variants)} base variants, "
          f"bg ccic {len(bg_ccic)} c5 {len(bg_c5)}", flush=True)

    teacher, vae, scaling = S12.build_teacher(args.teacher_ckpt, args.teacher_base,
                                              args.expect_cond, DEV)
    abar = M11.ab1000()
    ts = M11.ts_grid_teacher(20, DEV)
    rng = np.random.default_rng(args.pool_seed)
    rows_t, rows_c, rows_s = [], [], []
    for i0 in range(0, n, args.pool_chunk):
        i1 = min(i0 + args.pool_chunk, n)
        triples = [sample_triple(variants, bg_ccic, bg_c5, rng) for _ in range(i1 - i0)]
        bg_u8 = np.stack([t["bg"] for t in triples])
        m_np = np.stack([t["mask"] for t in triples])
        holes = np.stack([t["hole"] for t in triples])
        z_inp = encode_bg_bf16(vae, scaling, bg_u8).to(DEV)
        m_lat = (F.interpolate(torch.from_numpy(m_np)[:, None], size=(32, 32),
                               mode="area") > 0.5).float().to(DEV)
        z0 = M11.sample_inpaint(teacher, z_inp, m_lat, abar, ts,
                                seed=args.pool_seed + 90000 + i0)
        dec = M11.decode_basis(vae, z0, scaling)
        hole_t = torch.from_numpy(holes)[:, None].float()
        bg01 = torch.from_numpy(bg_u8).permute(0, 3, 1, 2).float() / 255.0
        pre = (hole_t * dec + (1 - hole_t) * bg01).clamp(0, 1)
        for j in range(i1 - i0):
            k = i0 + j
            t = triples[j]
            d = pools / "exp014_teacher"
            d.mkdir(parents=True, exist_ok=True)
            fp = d / f"syn_{k:04d}.png"
            Image.fromarray((pre[j].permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8)).save(fp)
            rows_t.append(dict(arm="exp014_teacher", syn_path=str(fp),
                               source_image=t["source_image"], source_mask=t["source_mask"],
                               bg_source=t["bg_source"], variant=t["variant"],
                               flip=bool(t["flip"]), seed=int(args.pool_seed + 90000 + i0)))
            d = pools / "cutpaste"
            d.mkdir(parents=True, exist_ok=True)
            fp = d / f"syn_{k:04d}.png"
            Image.fromarray(cutpaste(t["img"], t["mask"], t["bg"])).save(fp)
            rows_c.append(dict(arm="cutpaste", syn_path=str(fp),
                               source_image=t["source_image"], source_mask=t["source_mask"],
                               bg_source=t["bg_source"], variant=t["variant"],
                               flip=bool(t["flip"]), seed=-1))
            d = pools / "seamless_clone"
            d.mkdir(parents=True, exist_ok=True)
            fp = d / f"syn_{k:04d}.png"
            Image.fromarray(seamless_clone(t["img"], t["mask"], t["bg"])).save(fp)
            rows_s.append(dict(arm="seamless_clone", syn_path=str(fp),
                               source_image=t["source_image"], source_mask=t["source_mask"],
                               bg_source=t["bg_source"], variant=t["variant"],
                               flip=bool(t["flip"]), seed=-1))
        print(f"[pool] teacher/cutpaste/seamless {i1}/{n}", flush=True)
    write_pool(out, "exp014_teacher", rows_t, n)
    write_pool(out, "cutpaste", rows_c, n)
    write_pool(out, "seamless_clone", rows_s, n)
    del teacher, vae
    torch.cuda.empty_cache()

    student, base = load_student(args.student_ckpt)
    vae, scaling, _ = load_taesd(base)
    student = student.to(DEV)
    bank_path = "experiments/EXP_005_mask_synthesis/synthetic_masks_fp16.npy"
    hard_bank, holes_all = S11G.build_mask_bank(M11, bank_path)
    pairs = torch.load("experiments/EXP_015_student_direct_x0/teacher_pairs.pt",
                       map_location="cpu", weights_only=False)
    train_masks = np.asarray(pairs["train_mask_ids"])
    train_bgs = np.asarray(pairs["train_bg_ids"])
    del pairs
    bg_df = pd.read_csv("data/manifests/background_manifest.csv")
    bg_paths = bg_df["filepath"].tolist()
    bg_u8_all = np.stack([read_bg_256(bg_paths[int(k)]) for k in train_bgs])
    z_bg_all = encode_bg_bf16(vae, scaling, bg_u8_all)
    rng = np.random.default_rng(args.pool_seed + 1)
    rows = []
    for i0 in range(0, n, args.pool_chunk):
        i1 = min(i0 + args.pool_chunk, n)
        mi = rng.choice(train_masks, i1 - i0, replace=True)
        bi = rng.choice(np.arange(len(train_bgs)), i1 - i0, replace=True)
        sel_m = torch.as_tensor(mi, dtype=torch.long)
        z_inp = z_bg_all[torch.as_tensor(bi, dtype=torch.long)].float().to(DEV)
        m = hard_bank[sel_m].float().to(DEV)
        chunk_seed = args.pool_seed + 70000 + i0
        z0 = S11G.sample_student(student, z_inp, m, chunk_seed, DEV)
        dec = M11.decode_basis(vae, z0, scaling)
        bg01 = torch.from_numpy(bg_u8_all[bi]).permute(0, 3, 1, 2).float() / 255.0
        mpx = torch.stack([torch.from_numpy(holes_all[int(k)]) for k in sel_m])[:, None].float()
        pre = (mpx * dec + (1 - mpx) * bg01).clamp(0, 1)
        d = pools / "exp015_student"
        d.mkdir(parents=True, exist_ok=True)
        for j in range(i1 - i0):
            k = i0 + j
            fp = d / f"syn_{k:04d}.png"
            Image.fromarray((pre[j].permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8)).save(fp)
            rows.append(dict(arm="exp015_student", syn_path=str(fp), source_image="",
                             source_mask="", bg_source=bg_paths[int(train_bgs[bi[j]])],
                             variant="student", flip=False, seed=int(chunk_seed + j)))
        print(f"[pool] student {i1}/{n}", flush=True)
    write_pool(out, "exp015_student", rows, n)
    del student, vae
    torch.cuda.empty_cache()

    unet, ck, vae, latent_size, scaling = E04B.build_latent_stack(args.exp003b_ckpt, DEV)
    sched = E04B.make_latent_scheduler("ddim", 20, DEV)
    rows = []
    d = pools / "exp003b"
    d.mkdir(parents=True, exist_ok=True)
    for i0 in range(0, n, 64):
        b = min(64, n - i0)
        z = E04B.sample_latent_batch(unet, sched, latent_size, 1, b,
                                     args.pool_seed + 80000 + i0, DEV, batch=b)
        imgs = M11.decode_basis(vae, z, scaling)
        for j in range(b):
            k = i0 + j
            fp = d / f"syn_{k:04d}.png"
            Image.fromarray((imgs[j].permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8)).save(fp)
            rows.append(dict(arm="exp003b", syn_path=str(fp), source_image="",
                             source_mask="", bg_source="", variant="base_ldm",
                             flip=False, seed=int(args.pool_seed + 80000 + i0 + j)))
        print(f"[pool] exp003b {min(i0 + b, n)}/{n}", flush=True)
    write_pool(out, "exp003b", rows, n)
    del unet, vae
    torch.cuda.empty_cache()

    summary = {a: sum(1 for _ in (out / "pools" / a).glob("syn_*.png")) for a in POOL_ARMS}
    summary["exp016_dsyn"] = len(pd.read_csv(Path(args.exp016_dir) / "dsyn_manifest.csv"))
    json.dump(summary, open(out / "pool_summary.json", "w"), indent=2)
    print(f"[pool] counts {summary}", flush=True)


def load_student(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("ema_state", "student_state"):
        state = ck.get(key)
        if isinstance(state, dict) and state:
            break
    else:
        raise KeyError(f"{path}: no student state")
    model = M11.TinyUNet(w=(32, 64, 96), tem=128)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, ck.get("args", {}).get("base_ckpt", TEACHER_BASE)


def load_taesd(base_ckpt):
    unet, ckpt, vae, latent_size, scaling = E04B.build_latent_stack(str(base_ckpt), DEV)
    del unet
    torch.cuda.empty_cache()
    vae.eval()
    return vae, float(scaling), int(latent_size)


def arm_items(out, arm, args):
    base = pd.read_csv("data/manifests/subset_seed_1000_balanced.csv")
    items = [(p, int(l)) for p, l in zip(base["filepath"], base["label"])]
    if arm == "real_only":
        return items
    if arm == "exp016_dsyn":
        df = pd.read_csv(Path(args.exp016_dir) / "dsyn_manifest.csv")
        paths = df["syn_path"].tolist()
    else:
        df = pd.read_csv(out / "pools" / arm / "manifest.csv")
        paths = df["syn_path"].tolist()
    items += [(p, 1) for p in paths]
    return items


class TrainDS(torch.utils.data.Dataset):
    def __init__(self, items, tf):
        self.items = items
        self.tf = tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        arr = cached_256(path)
        img = Image.fromarray(arr)
        return self.tf(img), label


class BalancedSampler(torch.utils.data.Sampler):
    def __init__(self, labels, per_class, seed):
        self.labels = np.asarray(labels)
        self.pos = np.where(self.labels == 1)[0]
        self.neg = np.where(self.labels == 0)[0]
        self.per_class = per_class
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        pos = rng.choice(self.pos, self.per_class,
                         replace=self.per_class > len(self.pos))
        neg = rng.choice(self.neg, self.per_class,
                         replace=self.per_class > len(self.neg))
        idx = np.concatenate([pos, neg])
        rng.shuffle(idx)
        return iter(idx.tolist())

    def __len__(self):
        return 2 * self.per_class


def build_model(name):
    import torchvision
    if name == "resnet18":
        net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
        head_prefix = "fc"
        net.fc = nn.Linear(net.fc.in_features, 2)
    elif name == "mobilenet_v3_small":
        net = torchvision.models.mobilenet_v3_small(
            weights=torchvision.models.MobileNet_V3_Small_Weights.DEFAULT)
        head_prefix = "classifier.3"
        net.classifier[3] = nn.Linear(net.classifier[3].in_features, 2)
    else:
        raise ValueError(name)
    return net, head_prefix


def eval_uint8_batches():
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)
    return mean, std


@torch.no_grad()
def predict(model, X, batch=128):
    mean, std = eval_uint8_batches()
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        x = X[i:i + batch].to(DEV, non_blocking=True).float() / 255.0
        x = (x - mean) / std
        with torch.autocast("cuda", torch.bfloat16):
            logits = model(x)
        out.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu())
    return torch.cat(out).numpy()


def precompute_eval(df, limit, mode):
    if limit and limit > 0:
        n = max(1, limit // 2)
        pos = df[df["label"] == 1].head(n)
        neg = df[df["label"] == 0].head(n)
        df = pd.concat([pos, neg], ignore_index=True)
    X = np.stack([np.asarray(Image.fromarray(cached_256(p)).resize((224, 224), mode), np.uint8)
                  for p in df["filepath"]])
    y = df["label"].to_numpy(np.int64)
    return torch.from_numpy(X), y


def f1_threshold(y, p):
    from sklearn.metrics import precision_recall_curve
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    if len(th) == 0:
        return 0.5
    return float(th[int(np.nanargmax(f1[:-1]))])


def recall95_threshold(y, p):
    from sklearn.metrics import precision_recall_curve
    pr, rc, th = precision_recall_curve(y, p)
    valid = pr[:-1] >= 0.95
    if not valid.any() or len(th) == 0:
        return None
    idx = np.where(valid)[0]
    i = int(idx[np.argmax(rc[:-1][idx])])
    return float(th[i])


def metrics_at(y, p, thr):
    pred = (p >= thr).astype(np.int64)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return dict(threshold=float(thr), precision=float(prec), recall=float(rec),
                f1=float(f1), accuracy=float((tp + tn) / max(len(y), 1)),
                tp=tp, fp=fp, fn=fn, tn=tn)


def train_one(args, out, model_name, arm, seed, val_X, val_y, test_X, test_y):
    run_dir = out / "runs" / model_name / arm
    run_dir.mkdir(parents=True, exist_ok=True)
    fp = run_dir / f"seed{seed}.json"
    if fp.exists() and not args.force:
        print(f"[train] skip existing {fp}", flush=True)
        return json.load(open(fp))

    import torchvision.transforms as T
    from sklearn.metrics import average_precision_score, roc_auc_score
    set_all_seeds(seed)
    torch.backends.cudnn.benchmark = True
    items = arm_items(out, arm, args)
    labels = np.asarray([l for _, l in items])
    if args.train_limit:
        rng = np.random.default_rng(seed)
        pos = [i for i, l in enumerate(labels) if l == 1]
        neg = [i for i, l in enumerate(labels) if l == 0]
        k = max(1, args.train_limit // 2)
        keep = rng.choice(pos, min(k, len(pos)), replace=False).tolist() + \
               rng.choice(neg, min(k, len(neg)), replace=False).tolist()
        items = [items[i] for i in keep]
        labels = labels[keep]
    per_class = args.per_class
    train_tf = T.Compose([
        T.RandomResizedCrop(args.img, scale=(0.65, 1.0), ratio=(0.8, 1.25), antialias=True),
        T.RandomHorizontalFlip(),
        T.RandomApply([T.ColorJitter(0.10, 0.10, 0.10, 0.02)], p=0.5),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    ds = TrainDS(items, train_tf)
    sampler = BalancedSampler(labels, per_class, seed + 100)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=args.batch, sampler=sampler, num_workers=args.num_workers,
        pin_memory=True, persistent_workers=args.num_workers > 0)
    net, head_prefix = build_model(model_name)
    net = net.to(DEV)
    head = [p for n, p in net.named_parameters() if n.startswith(head_prefix)]
    back = [p for n, p in net.named_parameters() if not n.startswith(head_prefix)]
    opt = torch.optim.AdamW([
        {"params": back, "lr": args.lr},
        {"params": head, "lr": args.head_lr},
    ], weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    best_auc, best_epoch, best_state = -1.0, -1, None
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        sampler.set_epoch(epoch)
        net.train()
        losses = []
        for x, y in loader:
            x = x.to(DEV, non_blocking=True)
            y = y.to(DEV, non_blocking=True)
            with torch.autocast("cuda", torch.bfloat16):
                logits = net(x)
                loss = crit(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.detach()))
        sched.step()
        pv = predict(net, val_X)
        auc = float(roc_auc_score(val_y, pv))
        if auc > best_auc:
            best_auc, best_epoch = auc, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        print(f"[{model_name} {arm} s{seed}] ep {epoch}/{args.epochs} "
              f"loss {np.mean(losses):.4f} val_auc {auc:.4f} best {best_auc:.4f}", flush=True)
    net.load_state_dict(best_state)
    pv = predict(net, val_X)
    pt = predict(net, test_X)
    thr_f1 = f1_threshold(val_y, pv)
    thr95 = recall95_threshold(val_y, pv)
    m = dict(
        model=model_name, arm=arm, seed=int(seed),
        n_train=len(items), n_train_pos=int((labels == 1).sum()),
        n_train_neg=int((labels == 0).sum()), per_class=int(per_class),
        epochs=int(args.epochs), best_epoch=int(best_epoch),
        best_val_auroc=float(best_auc), train_seconds=round(time.perf_counter() - started, 2),
        lr=args.lr, head_lr=args.head_lr, wd=args.wd, img=args.img,
        val=dict(auroc=float(roc_auc_score(val_y, pv)),
                 auprc=float(average_precision_score(val_y, pv)),
                 **metrics_at(val_y, pv, thr_f1)),
        test=dict(auroc=float(roc_auc_score(test_y, pt)),
                  auprc=float(average_precision_score(test_y, pt)),
                  **metrics_at(test_y, pt, thr_f1)),
        threshold_f1=float(thr_f1),
        threshold_recall95=(None if thr95 is None else float(thr95)),
        recall_at_95p=(None if thr95 is None else
                       float(metrics_at(test_y, pt, thr95)["recall"])),
        precision_at_95p=(None if thr95 is None else
                          float(metrics_at(test_y, pt, thr95)["precision"])),
        test_f1_at_95p=(None if thr95 is None else
                        float(metrics_at(test_y, pt, thr95)["f1"])),
    )
    json.dump(m, open(fp, "w"), indent=2)
    del net, loader, best_state
    gc.collect()
    torch.cuda.empty_cache()
    return m


def load_runs(out, models, arms, seeds):
    rows = []
    for model in models:
        for arm in arms:
            for seed in seeds:
                fp = out / "runs" / model / arm / f"seed{seed}.json"
                if fp.exists():
                    rows.append(json.load(open(fp)))
    return rows


def summarize(args, out):
    from scipy.stats import ttest_rel, wilcoxon
    models = args.models
    arms = ARMS
    seeds = args.seeds
    runs = load_runs(out, models, arms, seeds)
    if not runs:
        raise RuntimeError("no run JSONs found")
    metric_keys = ["test.auroc", "test.auprc", "test.f1", "recall_at_95p"]
    summary, csv_rows = {}, []
    for model in models:
        summary[model] = {}
        for arm in arms:
            rr = [r for r in runs if r["model"] == model and r["arm"] == arm]
            if not rr:
                continue
            summary[model][arm] = {}
            for key in metric_keys:
                vals = []
                for r in rr:
                    if key == "recall_at_95p":
                        v = r.get("recall_at_95p")
                    else:
                        a, b = key.split(".")
                        v = r[a][b]
                    if v is not None and np.isfinite(v):
                        vals.append(float(v))
                if not vals:
                    continue
                summary[model][arm][key] = dict(
                    mean=float(np.mean(vals)), std=float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    n=len(vals), values=vals)
                csv_rows.append(dict(model=model, arm=arm, metric=key,
                                     mean=float(np.mean(vals)),
                                     std=float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                                     n=len(vals)))
    def vals_for(model, arm, key):
        rr = [r for r in runs if r["model"] == model and r["arm"] == arm]
        rr.sort(key=lambda r: r["seed"])
        outv = []
        for r in rr:
            v = r.get("recall_at_95p") if key == "recall_at_95p" else (
                r[key.split(".")[0]][key.split(".")[1]] if "." in key else r[key])
            outv.append(None if v is None else float(v))
        return rr, outv

    paired = {}
    for model in models:
        paired[model] = {}
        for key in metric_keys:
            _, base = vals_for(model, "real_only", key)
            base_map = {r["seed"]: v for r, v in zip(
                sorted([r for r in runs if r["model"] == model and r["arm"] == "real_only"],
                       key=lambda r: r["seed"]), base)}
            for arm in arms:
                if arm == "real_only":
                    continue
                rr, av = vals_for(model, arm, key)
                amap = {r["seed"]: v for r, v in zip(rr, av)}
                common = sorted(set(base_map) & set(amap))
                a = np.asarray([amap[s] for s in common], float)
                b = np.asarray([base_map[s] for s in common], float)
                ok = np.isfinite(a) & np.isfinite(b)
                a, b = a[ok], b[ok]
                rec = dict(n=int(len(a)), mean_diff=None, ttest_p=None, wilcoxon_p=None)
                if len(a) >= 2:
                    rec["mean_diff"] = float(np.mean(a - b))
                    try:
                        rec["ttest_p"] = float(ttest_rel(a, b).pvalue)
                    except Exception:
                        pass
                    try:
                        if np.allclose(a, b):
                            rec["wilcoxon_p"] = 1.0
                        else:
                            rec["wilcoxon_p"] = float(wilcoxon(a, b, alternative="two-sided").pvalue)
                    except Exception:
                        pass
                paired[model].setdefault(arm, {})[key] = rec
                if arm != "real_only":
                    for row in csv_rows:
                        if row["model"] == model and row["arm"] == arm and row["metric"] == key:
                            row["vs_real_only_mean_diff"] = rec["mean_diff"]
                            row["p_ttest"] = rec["ttest_p"]
                            row["p_wilcoxon"] = rec["wilcoxon_p"]

    pairwise = {}
    for model in models:
        pairwise[model] = {}
        for key in metric_keys:
            maps = {}
            for arm in arms:
                rr, av = vals_for(model, arm, key)
                maps[arm] = {r["seed"]: v for r, v in zip(rr, av)}
            for i, a in enumerate(arms):
                for b in arms[i + 1:]:
                    common = sorted(set(maps[a]) & set(maps[b]))
                    av = np.asarray([maps[a][s] for s in common], float)
                    bv = np.asarray([maps[b][s] for s in common], float)
                    ok = np.isfinite(av) & np.isfinite(bv)
                    av, bv = av[ok], bv[ok]
                    rec = dict(n=int(len(av)), mean_diff=None, ttest_p=None, wilcoxon_p=None)
                    if len(av) >= 2:
                        rec["mean_diff"] = float(np.mean(av - bv))
                        try:
                            rec["ttest_p"] = float(ttest_rel(av, bv).pvalue)
                        except Exception:
                            pass
                        try:
                            if np.allclose(av, bv):
                                rec["wilcoxon_p"] = 1.0
                            else:
                                rec["wilcoxon_p"] = float(
                                    wilcoxon(av, bv, alternative="two-sided").pvalue)
                        except Exception:
                            pass
                    pairwise[model].setdefault(a, {}).setdefault(b, {})[key] = rec

    pd.DataFrame(csv_rows).to_csv(out / "summary.csv", index=False)
    json.dump(dict(summary=summary, paired=paired, pairwise=pairwise,
                   models=models, arms=arms, seeds=seeds),
              open(out / "summary.json", "w"), indent=2)
    for model in models:
        print(f"\n=== {model} ===", flush=True)
        print(f"{'arm':16s} {'AUROC':>16s} {'PR-AUC':>16s} {'F1':>16s} {'R@95P':>16s}", flush=True)
        for arm in arms:
            s = summary.get(model, {}).get(arm, {})
            cells = []
            for key in metric_keys:
                if key in s:
                    cells.append(f"{s[key]['mean']:.4f}+-{s[key]['std']:.4f}")
                else:
                    cells.append("n/a")
            print(f"{arm:16s} {cells[0]:>16s} {cells[1]:>16s} {cells[2]:>16s} {cells[3]:>16s}",
                  flush=True)
    return dict(summary=summary, paired=paired)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out_dir", default=DEFAULT_OUT)
    p.add_argument("--audit", action="store_true")
    p.add_argument("--pools", action="store_true")
    p.add_argument("--train", action="store_true")
    p.add_argument("--summary", action="store_true")
    p.add_argument("--all", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--n_pool", type=int, default=500)
    p.add_argument("--pool_seed", type=int, default=2026)
    p.add_argument("--pool_chunk", type=int, default=16)
    p.add_argument("--test_per_class", type=int, default=500)
    p.add_argument("--student_ckpt", default=STUDENT)
    p.add_argument("--teacher_ckpt", default=TEACHER)
    p.add_argument("--teacher_base", default=TEACHER_BASE)
    p.add_argument("--exp003b_ckpt", default=EXP003B)
    p.add_argument("--expect_cond", default=EXPECT_COND)
    p.add_argument("--exp016_dir", default=EXP016_DIR)
    p.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--per_class", type=int, default=500)
    p.add_argument("--img", type=int, default=224)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--head_lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--train_limit", type=int, default=0)
    p.add_argument("--eval_limit", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.out_dir = "experiments/downstream_shootout_smoke"
        args.n_pool, args.pool_chunk, args.test_per_class = 24, 8, 100
        args.seeds, args.epochs, args.batch, args.per_class = [0], 1, 32, 60
        args.train_limit, args.eval_limit, args.num_workers = 160, 100, 0
        args.models = ["resnet18", "mobilenet_v3_small"]
    if not any([args.audit, args.pools, args.train, args.summary, args.all]):
        args.all = True
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not DEV.startswith("cuda"):
        raise SystemExit("CUDA required")

    if args.all or args.audit or args.pools:
        if not (out / "audit.json").exists() or args.force:
            audit(args, out)
        else:
            print("[audit] existing audit.json (use --force to rerun)", flush=True)
    if args.all or args.pools:
        generate_pools(args, out)
    if args.all or args.train:
        test_df = pd.read_csv(out / "test_manifest.csv")
        val_df = pd.read_csv("data/manifests/val_locked_1000_balanced.csv")
        val_X, val_y = precompute_eval(val_df, args.eval_limit, Image.BICUBIC)
        test_X, test_y = precompute_eval(test_df, args.eval_limit, Image.BICUBIC)
        print(f"[train] val {len(val_y)} test {len(test_y)}", flush=True)
        for model in args.models:
            for arm in ARMS:
                for seed in args.seeds:
                    train_one(args, out, model, arm, seed, val_X, val_y, test_X, test_y)
    if args.all or args.summary:
        summarize(args, out)


if __name__ == "__main__":
    main()

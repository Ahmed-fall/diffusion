#!/usr/bin/env python3
"""7-arm few-shot CRACK500 pixel segmentation shootout (50 real train, 348 val, 1124 test)."""
import argparse
import gc
import importlib.util
import json
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision as tv
from PIL import Image
from scipy.stats import ttest_rel, wilcoxon
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)

DEV = os.environ.get("EDGE_DEV", "cuda")
SEED = int(os.environ.get("EDGE_SEED", "42"))
TAU_BLUR = 2.5468677236519603
TAU_UPPER = 25.491836401845898
TEX_LAM, TEX_ALPHA = 1.0, 0.1
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

ARMS = [
    "real_only",
    "real_strong_aug",
    "cutpaste",
    "poisson_clone",
    "student_ungated",
    "student_gated",
    "teacher_gated_dsyn",
    "student_ungated_strong_aug",
    "student_gated_strong_aug",
]
MODELS = ["resnet18_unet", "mobilenetv3_unet"]


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def read_rgb_256(p):
    return np.asarray(Image.open(p).convert("RGB").resize((256, 256), Image.BILINEAR), np.uint8)


def read_mask_256(p):
    return (np.asarray(Image.open(p).convert("L").resize((256, 256), Image.NEAREST), np.uint8) > 127).astype(np.uint8)


def read_bg_256(p):
    im = Image.open(p).convert("RGB")
    s = min(im.size)
    im = im.crop(((im.width - s) // 2, (im.height - s) // 2, (im.width + s) // 2, (im.height + s) // 2))
    return np.asarray(im.resize((256, 256), Image.BILINEAR), np.uint8)


def cutpaste_pair(img, msk, bg):
    ys, xs = np.nonzero(msk > 0)
    if len(ys) < 5:
        return bg.copy(), np.zeros_like(msk)
    pad = 8
    y0, y1 = max(0, int(ys.min()) - pad), min(256, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(256, int(xs.max()) + pad + 1)
    out = bg.astype(np.float32).copy()
    patch = img[y0:y1, x0:x1].astype(np.float32)
    h, w = patch.shape[:2]
    r = min(4, max(1, min(h, w) // 4))
    ay, ax = np.ones(h, np.float32), np.ones(w, np.float32)
    ay[:r] = np.linspace(0, 1, r + 2)[1:-1]
    ay[-r:] = np.linspace(1, 0, r + 2)[1:-1]
    ax[:r] = np.linspace(0, 1, r + 2)[1:-1]
    ax[-r:] = np.linspace(1, 0, r + 2)[1:-1]
    a = (ay[:, None] * ax[None, :])[..., None]
    out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1.0 - a) + patch * a
    return np.clip(np.rint(out), 0, 255).astype(np.uint8), msk.copy()


def poisson_pair(img, msk, bg):
    ys, xs = np.nonzero(msk > 0)
    if len(ys) < 5:
        return bg.copy(), np.zeros_like(msk)
    pad = 32
    src = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    dst = cv2.copyMakeBorder(bg, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m_dil = cv2.dilate((msk > 0).astype(np.uint8) * 255, k, iterations=1)
    m_pad = np.zeros((256 + 2 * pad, 256 + 2 * pad), np.uint8)
    m_pad[pad:pad + 256, pad:pad + 256] = m_dil
    py, px = np.nonzero(m_pad)
    # Bounding-box center prevents OpenCV ROI assertion crashes on curved cracks
    cx = (int(px.min()) + int(px.max())) // 2
    cy = (int(py.min()) + int(py.max())) // 2
    out = cv2.seamlessClone(src, dst, m_pad, (cx, cy), cv2.NORMAL_CLONE)
    return out[pad:pad + 256, pad:pad + 256].copy(), msk.copy()


def build_pools(out_dir: Path, n_syn: int = 500, force: bool = False):
    pool_dir = out_dir / "pools"
    pool_dir.mkdir(parents=True, exist_ok=True)
    needed = ["cutpaste", "poisson_clone", "student_ungated", "student_gated"]
    if not force and all((pool_dir / f"{a}.npz").exists() for a in needed):
        print("[pools] All 4 generated pools already cached.", flush=True)
        return

    c50 = pd.read_csv("data/manifests/subset_crack500_scarcity_50.csv")
    bg_df = pd.read_csv("data/manifests/background_manifest.csv")
    bg_ccic = bg_df[bg_df["source"] == "ccic_negative"]["filepath"].tolist()
    bg_c5 = bg_df[bg_df["source"] == "crack500_nocrack"]["filepath"].tolist()
    bg_all = bg_df["filepath"].tolist()

    # 1. CutPaste & Poisson Clone (matched 53% CCIC / 47% CRACK500 bg mix)
    if force or not ((pool_dir / "cutpaste.npz").exists() and (pool_dir / "poisson_clone.npz").exists()):
        print(f"[pools] Generating {n_syn} CutPaste & Poisson Clone pairs...", flush=True)
        real_imgs = [read_rgb_256(p) for p in c50["filepath"]]
        real_msks = [read_mask_256(p) for p in c50["mask_filepath"]]
        bg_ccic_imgs = [read_bg_256(p) for p in bg_ccic]
        bg_c5_imgs = [read_bg_256(p) for p in bg_c5]
        rng = np.random.default_rng(2026)
        cp_x, cp_y, po_x, po_y = [], [], [], []
        for _ in range(n_syn):
            idx = int(rng.integers(len(real_imgs)))
            im, mk = real_imgs[idx], real_msks[idx]
            bg = bg_ccic_imgs[int(rng.integers(len(bg_ccic_imgs)))] if rng.random() < 0.53 else bg_c5_imgs[int(rng.integers(len(bg_c5_imgs)))]
            if rng.random() < 0.5:
                im, mk = im[:, ::-1].copy(), mk[:, ::-1].copy()
            if rng.random() < 0.5:
                bg = bg[:, ::-1].copy()
            cx, cy = cutpaste_pair(im, mk, bg)
            px, py = poisson_pair(im, mk, bg)
            cp_x.append(cx); cp_y.append(cy)
            po_x.append(px); po_y.append(py)
        np.savez_compressed(pool_dir / "cutpaste.npz", imgs=np.stack(cp_x), masks=np.stack(cp_y))
        np.savez_compressed(pool_dir / "poisson_clone.npz", imgs=np.stack(po_x), masks=np.stack(po_y))
        print("[pools] Saved cutpaste.npz and poisson_clone.npz", flush=True)

    # 2. EXP-015 Student (Ungated & Blur-Gated deployed edge pipeline)
    if force or not ((pool_dir / "student_ungated.npz").exists() and (pool_dir / "student_gated.npz").exists()):
        print(f"[pools] Generating {n_syn} EXP-015 student_ungated & student_gated pairs...", flush=True)
        S12 = load_module("scripts/12_rejection_gate_and_dsyn.py", "m12_seg")
        S11G = load_module("scripts/11g_train_direct_x0_student.py", "m11g_seg")
        M11, E04B = S12.M11, S12.E04B

        ck = torch.load("experiments/EXP_015_student_direct_x0/ckpt_student_direct_x0.pt",
                        map_location="cpu", weights_only=False)
        student = M11.TinyUNet(w=(32, 64, 96), tem=128)
        student.load_state_dict(ck["ema_state"], strict=True)
        student = student.to(DEV).eval()
        base_ckpt = ck["args"]["base_ckpt"]
        unet, _, vae, _, scaling = E04B.build_latent_stack(str(base_ckpt), DEV)
        del unet
        torch.cuda.empty_cache()
        vae.eval()

        bank_path = "experiments/EXP_005_mask_synthesis/synthetic_masks_fp16.npy"
        raw_masks = np.load(bank_path).astype(np.float32)
        hard_bank, holes_all = S11G.build_mask_bank(M11, bank_path)
        bg_latents, bg_imgs = M11.build_eval_bg_latents(vae, float(scaling), len(bg_all), DEV)

        rng = np.random.default_rng(2026 + 15)
        ung_x, ung_y, gat_x, gat_y = [], [], [], []
        n_total, n_pass = 0, 0
        chunk = 16
        while len(gat_x) < n_syn:
            mi = rng.integers(len(raw_masks), size=chunk)
            bi = rng.integers(len(bg_all), size=chunk)
            sel_m = torch.as_tensor(mi, dtype=torch.long)
            sel_b = torch.as_tensor(bi, dtype=torch.long)
            m = hard_bank[sel_m].float().to(DEV)
            z_inp = bg_latents[sel_b].float().to(DEV)
            z0 = S11G.sample_student(student, z_inp, m, SEED + 80000 + n_total, DEV)
            dec = M11.decode_basis(vae, z0, float(scaling))
            bg01 = bg_imgs[sel_b].float() / 255.0
            mpx = torch.stack([torch.from_numpy(holes_all[int(k)]) for k in sel_m])[:, None].float()
            pre = (mpx * dec + (1.0 - mpx) * bg01).clamp(0, 1)
            grain = torch.randn(*pre.shape, generator=torch.Generator().manual_seed(SEED + 90000 + n_total))
            tex = S12.texture_pass(pre, mpx, TEX_LAM, TEX_ALPHA, grain=grain)
            tex_u8 = (tex * 255.0).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
            tex_f = tex.permute(0, 2, 3, 1).float().cpu().numpy()

            for j in range(chunk):
                mk_u8 = (raw_masks[int(mi[j])] > 0.5).astype(np.uint8)
                if len(ung_x) < n_syn:
                    ung_x.append(tex_u8[j])
                    ung_y.append(mk_u8)
                lv = S12.lapvar_128(S12.crop_square(tex_f[j], holes_all[int(mi[j])]))
                n_total += 1
                if TAU_BLUR <= lv <= TAU_UPPER:
                    n_pass += 1
                    if len(gat_x) < n_syn:
                        gat_x.append(tex_u8[j])
                        gat_y.append(mk_u8)
            if n_total % 256 == 0:
                print(f"[pools] student_gated: {len(gat_x)}/{n_syn} (yield {n_pass}/{n_total} = {n_pass/n_total*100:.1f}%)", flush=True)

        np.savez_compressed(pool_dir / "student_ungated.npz", imgs=np.stack(ung_x), masks=np.stack(ung_y))
        np.savez_compressed(pool_dir / "student_gated.npz", imgs=np.stack(gat_x), masks=np.stack(gat_y))
        meta = dict(n_total_generated=n_total, n_blur_pass=n_pass, blur_pass_rate=n_pass / n_total)
        json.dump(meta, open(pool_dir / "student_gate_yield.json", "w"), indent=2)
        print(f"[pools] Student blur-gate yield: {n_pass}/{n_total} ({n_pass/n_total*100:.2f}%)", flush=True)
        del student, vae
        gc.collect()
        torch.cuda.empty_cache()


class ResNet18UNet(nn.Module):
    def __init__(self):
        super().__init__()
        enc = tv.models.resnet18(weights=tv.models.ResNet18_Weights.DEFAULT)
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)
        self.pool = enc.maxpool
        self.e1, self.e2, self.e3, self.e4 = enc.layer1, enc.layer2, enc.layer3, enc.layer4
        self.d3 = self._up(512 + 256, 256)
        self.d2 = self._up(256 + 128, 128)
        self.d1 = self._up(128 + 64, 64)
        self.d0 = self._up(64 + 64, 32)
        self.head = nn.Conv2d(32, 1, 1)

    @staticmethod
    def _up(cin, cout):
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(True),
            nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(True),
        )

    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.e1(self.pool(s0))
        s2 = self.e2(s1)
        s3 = self.e3(s2)
        s4 = self.e4(s3)
        u = self.d3(torch.cat([F.interpolate(s4, s3.shape[2:], mode="bilinear", align_corners=False), s3], 1))
        u = self.d2(torch.cat([F.interpolate(u, s2.shape[2:], mode="bilinear", align_corners=False), s2], 1))
        u = self.d1(torch.cat([F.interpolate(u, s1.shape[2:], mode="bilinear", align_corners=False), s1], 1))
        u = self.d0(torch.cat([F.interpolate(u, s0.shape[2:], mode="bilinear", align_corners=False), s0], 1))
        return F.interpolate(self.head(u), x.shape[2:], mode="bilinear", align_corners=False)


class MobileNetV3UNet(nn.Module):
    def __init__(self):
        super().__init__()
        feats = tv.models.mobilenet_v3_small(weights=tv.models.MobileNet_V3_Small_Weights.DEFAULT).features
        self.s0 = feats[0]      # /2, 16ch
        self.s1 = feats[1]      # /4, 16ch
        self.s2 = feats[2:4]    # /8, 24ch
        self.s3 = feats[4:9]    # /16, 48ch
        self.s4 = feats[9:]     # /32, 576ch
        self.d3 = self._up(576 + 48, 96)
        self.d2 = self._up(96 + 24, 64)
        self.d1 = self._up(64 + 16, 32)
        self.d0 = self._up(32 + 16, 24)
        self.head = nn.Conv2d(24, 1, 1)

    @staticmethod
    def _up(cin, cout):
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(True),
            nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(True),
        )

    def forward(self, x):
        f0 = self.s0(x)
        f1 = self.s1(f0)
        f2 = self.s2(f1)
        f3 = self.s3(f2)
        f4 = self.s4(f3)
        u = self.d3(torch.cat([F.interpolate(f4, f3.shape[2:], mode="bilinear", align_corners=False), f3], 1))
        u = self.d2(torch.cat([F.interpolate(u, f2.shape[2:], mode="bilinear", align_corners=False), f2], 1))
        u = self.d1(torch.cat([F.interpolate(u, f1.shape[2:], mode="bilinear", align_corners=False), f1], 1))
        u = self.d0(torch.cat([F.interpolate(u, f0.shape[2:], mode="bilinear", align_corners=False), f0], 1))
        return F.interpolate(self.head(u), x.shape[2:], mode="bilinear", align_corners=False)


def build_net(name):
    return ResNet18UNet() if name == "resnet18_unet" else MobileNetV3UNet()


def augment_batch(x, y, strong=False):
    # x: [B,3,256,256] float in [0,1], y: [B,1,256,256] float in {0,1}
    if torch.rand(1).item() < 0.5:
        x, y = x.flip(3), y.flip(3)
    if torch.rand(1).item() < 0.5:
        x, y = x.flip(2), y.flip(2)
    k = int(torch.randint(0, 4, (1,)).item())
    if k > 0:
        x, y = torch.rot90(x, k, (2, 3)), torch.rot90(y, k, (2, 3))
    if strong:
        # Random brightness/contrast + scale-crop + cutout
        b_fac = 0.8 + 0.4 * torch.rand((x.shape[0], 1, 1, 1), device=x.device)
        c_fac = 0.8 + 0.4 * torch.rand((x.shape[0], 1, 1, 1), device=x.device)
        m = x.mean(dim=(2, 3), keepdim=True)
        x = ((x - m) * c_fac + m * b_fac).clamp(0, 1)
        if torch.rand(1).item() < 0.5:
            scale = float(0.75 + 0.25 * torch.rand(1).item())
            sz = int(round(256 * scale))
            y0 = int(torch.randint(0, 256 - sz + 1, (1,)).item())
            x0 = int(torch.randint(0, 256 - sz + 1, (1,)).item())
            x = F.interpolate(x[:, :, y0:y0 + sz, x0:x0 + sz], size=(256, 256), mode="bilinear", align_corners=False)
            y = F.interpolate(y[:, :, y0:y0 + sz, x0:x0 + sz], size=(256, 256), mode="nearest")
        if torch.rand(1).item() < 0.3:
            ch, cw = int(torch.randint(16, 48, (1,)).item()), int(torch.randint(16, 48, (1,)).item())
            cy, cx = int(torch.randint(0, 256 - ch, (1,)).item()), int(torch.randint(0, 256 - cw, (1,)).item())
            x[:, :, cy:cy + ch, cx:cx + cw] = 0.5
    return x, y


def dice_loss(logits, y):
    p = torch.sigmoid(logits)
    inter = (p * y).sum((1, 2, 3))
    return 1.0 - ((2.0 * inter + 1.0) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1.0)).mean()


@torch.no_grad()
def eval_split(net, X_u8, Y_u8, thr=None, compute_ap=False):
    net.eval()
    mean_d, std_d = MEAN.to(DEV), STD.to(DEV)
    probs = []
    for i in range(0, len(X_u8), 64):
        xb = X_u8[i:i + 64].to(DEV).permute(0, 3, 1, 2).float() / 255.0
        xb = (xb - mean_d) / std_d
        with torch.autocast("cuda", torch.bfloat16):
            probs.append(torch.sigmoid(net(xb).float()).cpu())
    P = torch.cat(probs)  # [N,1,256,256]
    Y = Y_u8[:, None].float()
    if thr is None:
        best_t, best_d = 0.5, -1.0
        for t in np.linspace(0.20, 0.80, 13):
            pred = (P >= t).float()
            inter = (pred * Y).sum().item()
            d = (2.0 * inter) / max((pred.sum() + Y.sum()).item(), 1.0)
            if d > best_d:
                best_d, best_t = d, float(t)
        thr = best_t
    pred = (P >= thr).float()
    inter = (pred * Y).sum().item()
    union = ((pred + Y) > 0).float().sum().item()
    dice = (2.0 * inter) / max((pred.sum() + Y.sum()).item(), 1.0)
    iou = inter / max(union, 1.0)
    ap = None
    if compute_ap:
        # Stride-4 subsample for fast, exact-ranking pixel PR-AUC (~4.6M pixels on test)
        ap = float(average_precision_score(
            Y[:, :, ::4, ::4].numpy().ravel().astype(np.uint8),
            P[:, :, ::4, ::4].numpy().ravel().astype(np.float32),
        ))
    return dict(dice=float(dice), iou=float(iou), ap=ap, thr=float(thr))


def load_real_splits():
    c50 = pd.read_csv("data/manifests/subset_crack500_scarcity_50.csv")
    tr_x = torch.from_numpy(np.stack([read_rgb_256(p) for p in c50["filepath"]]))
    tr_y = torch.from_numpy(np.stack([read_mask_256(p) for p in c50["mask_filepath"]]))

    def load_dir(split):
        imgs = sorted((Path("data/raw/crack500") / split / "images").glob("*"))
        msks = [Path("data/raw/crack500") / split / "masks" / (p.stem + ".png") for p in imgs]
        return (
            torch.from_numpy(np.stack([read_rgb_256(p) for p in imgs])),
            torch.from_numpy(np.stack([read_mask_256(p) for p in msks])),
        )

    va_x, va_y = load_dir("val")
    te_x, te_y = load_dir("test")
    return (tr_x, tr_y), (va_x, va_y), (te_x, te_y)


def load_syn_pool(out_dir: Path, arm: str):
    if arm in ("real_only", "real_strong_aug"):
        return None, None
    if arm == "teacher_gated_dsyn":
        raw_masks = np.load("experiments/EXP_005_mask_synthesis/synthetic_masks_fp16.npy").astype(np.float32)
        df = pd.read_csv("data/synthetic/dsyn_500_accepted_v2/dsyn_manifest.csv")
        xs = np.stack([read_rgb_256(p) for p in df["syn_path"]])
        ys = np.stack([(raw_masks[int(k)] > 0.5).astype(np.uint8) for k in df["hole_source_idx"]])
        return torch.from_numpy(xs), torch.from_numpy(ys)
    pool_name = arm.replace("_strong_aug", "")
    z = np.load(out_dir / "pools" / f"{pool_name}.npz")
    return torch.from_numpy(z["imgs"]), torch.from_numpy(z["masks"])


def train_one(model_name, arm, seed, tr_real, va, te, syn_pair, out_dir: Path, epochs=25, force=False):
    run_fp = out_dir / "runs" / model_name / arm / f"seed{seed}.json"
    run_fp.parent.mkdir(parents=True, exist_ok=True)
    if run_fp.exists() and not force:
        return json.load(open(run_fp))

    set_seed(seed)
    net = build_net(model_name).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    mean_d, std_d = MEAN.to(DEV), STD.to(DEV)

    rx, ry = tr_real
    sx, sy = syn_pair
    strong = arm.endswith("_strong_aug")
    best_vd, best_thr, best_st = -1.0, 0.5, None
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        net.train()
        if sx is None:
            r_idx = torch.randint(0, len(rx), (200,))
            bx_all, by_all = rx[r_idx], ry[r_idx]
        else:
            # Strict 50/50 real-to-synthetic mix, matched 200 samples/epoch
            r_idx = torch.randint(0, len(rx), (100,))
            s_idx = torch.randint(0, len(sx), (100,))
            bx_all = torch.cat([rx[r_idx], sx[s_idx]], dim=0)
            by_all = torch.cat([ry[r_idx], sy[s_idx]], dim=0)
            perm = torch.randperm(200)
            bx_all, by_all = bx_all[perm], by_all[perm]

        for i in range(0, 200, 16):
            xb = bx_all[i:i + 16].to(DEV).permute(0, 3, 1, 2).float() / 255.0
            yb = by_all[i:i + 16].to(DEV)[:, None].float()
            xb, yb = augment_batch(xb, yb, strong=strong)
            xb = (xb - mean_d) / std_d
            with torch.autocast("cuda", torch.bfloat16):
                lg = net(xb)
                loss = F.binary_cross_entropy_with_logits(lg, yb) + dice_loss(lg, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
        sched.step()

        if ep % 5 == 0 or ep == epochs:
            vm = eval_split(net, va[0], va[1], thr=None, compute_ap=False)
            if vm["dice"] > best_vd:
                best_vd, best_thr = vm["dice"], vm["thr"]
                best_st = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_st)
    vm = eval_split(net, va[0], va[1], thr=best_thr, compute_ap=False)
    tm = eval_split(net, te[0], te[1], thr=best_thr, compute_ap=True)
    res = dict(
        model=model_name, arm=arm, seed=seed, epochs=epochs,
        seconds=round(time.perf_counter() - t0, 2),
        val=vm, test=tm,
    )
    json.dump(res, open(run_fp, "w"), indent=2)
    print(f"[{model_name:16s} | {arm:18s} | s{seed}] "
          f"val_dice={vm['dice']:.4f} | test_dice={tm['dice']:.4f} "
          f"iou={tm['iou']:.4f} ap={tm['ap']:.4f} ({res['seconds']:.1f}s)", flush=True)
    del net, best_st
    torch.cuda.empty_cache()
    return res


def summarize(out_dir: Path, models, seeds):
    rows = []
    for m in models:
        print(f"\n==================== {m} ====================")
        print(f"{'Arm':20s} | {'Test Dice':15s} | {'Test IoU':15s} | {'Test PR-AUC':15s} | {'vs Real (Dice p)':16s}")
        print("-" * 92)
        base_d = []
        for s in seeds:
            fp = out_dir / "runs" / m / "real_only" / f"seed{s}.json"
            if fp.exists():
                base_d.append(json.load(open(fp))["test"]["dice"])
        base_d = np.array(base_d, float)

        for arm in ARMS:
            d, iou, ap = [], [], []
            for s in seeds:
                fp = out_dir / "runs" / m / arm / f"seed{s}.json"
                if fp.exists():
                    r = json.load(open(fp))["test"]
                    d.append(r["dice"]); iou.append(r["iou"]); ap.append(r["ap"])
            if not d:
                continue
            d, iou, ap = np.array(d), np.array(iou), np.array(ap)
            p_str = "baseline"
            p_t, p_w = None, None
            if arm != "real_only" and len(d) == len(base_d) and len(d) >= 2:
                p_t = float(ttest_rel(d, base_d).pvalue)
                try:
                    p_w = float(wilcoxon(d, base_d).pvalue)
                except Exception:
                    p_w = None
                delta = (d - base_d).mean()
                p_str = f"{delta:+.4f} (p={p_t:.3f})"
            print(f"{arm:20s} | {d.mean():.4f}±{d.std(ddof=1) if len(d)>1 else 0:.4f} | "
                  f"{iou.mean():.4f}±{iou.std(ddof=1) if len(iou)>1 else 0:.4f} | "
                  f"{ap.mean():.4f}±{ap.std(ddof=1) if len(ap)>1 else 0:.4f} | {p_str}")
            rows.append(dict(
                model=m, arm=arm, n=len(d),
                dice_mean=float(d.mean()), dice_std=float(d.std(ddof=1) if len(d) > 1 else 0),
                iou_mean=float(iou.mean()), iou_std=float(iou.std(ddof=1) if len(iou) > 1 else 0),
                ap_mean=float(ap.mean()), ap_std=float(ap.std(ddof=1) if len(ap) > 1 else 0),
                delta_dice_vs_real=(None if arm == "real_only" or len(d) != len(base_d) else float((d - base_d).mean())),
                p_ttest=p_t, p_wilcoxon=p_w,
            ))
    pd.DataFrame(rows).to_csv(out_dir / "summary.csv", index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", default="experiments/EXP_018_seg_shootout")
    p.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--n_syn", type=int, default=500)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    build_pools(out_dir, n_syn=args.n_syn, force=args.force)

    print("[data] Loading CRACK500 splits (50 train / 348 val / 1124 test)...", flush=True)
    tr_real, va, te = load_real_splits()
    syn_cache = {arm: load_syn_pool(out_dir, arm) for arm in ARMS}

    for m in args.models:
        for arm in ARMS:
            for s in args.seeds:
                train_one(m, arm, s, tr_real, va, te, syn_cache[arm], out_dir,
                          epochs=args.epochs, force=args.force)
    summarize(out_dir, args.models, args.seeds)


if __name__ == "__main__":
    main()

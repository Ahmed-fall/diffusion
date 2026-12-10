"""Leakage-free CCIC-only distillation of TAESD-Lite (chs=(64, 48, 32, 16)).

Unlike legacy EXP-020 (which used the legacy EXP-015 student and the old 50-image
CRACK500 subset), this script distills TAESDLiteDecoder using ONLY CCIC training
images (split == 'train', ~is_near_duplicate, excluding val_locked) plus latent
mixup and Gaussian latent jitter so the decoder generalizes to 1-step student
latents without ever touching any CRACK500 image.

Output:
  experiments/EXP_020_taesd_lite/taesd_lite_ccic.pt
  experiments/EXP_020_taesd_lite/taesd_lite_ccic_report.json
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .common import (CCIC_MASTER, CCIC_VAL_LOCKED, TAESD_LITE_CCIC_CKPT, amp_dtype, hf_cache_has, load_script, log,
                     make_grad_scaler, read_manifest_csv, read_rgb_256, set_seed, write_json)


def encode_ccic_subset(vae, paths: list[str], dev: str, batch: int = 16) -> torch.Tensor:
    dt = amp_dtype()
    latents = []
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            imgs = np.stack([read_rgb_256(p) for p in paths[i:i + batch]])
            x = torch.from_numpy(imgs).permute(0, 3, 1, 2).float() / 127.5 - 1.0
            with torch.autocast("cuda", dt):
                z = vae.encode(x.to(dev)).latents.float()
            latents.append(z.cpu())
    return torch.cat(latents, dim=0)


def distill(out_fp: Path = TAESD_LITE_CCIC_CKPT, n_per_class: int = 1000, steps: int = 3000,
            batch: int = 16, lr: float = 2e-3, seed: int = 2026, force: bool = False) -> dict:
    out_fp = Path(out_fp)
    rep_fp = out_fp.with_name(out_fp.stem + "_report.json")
    if out_fp.exists() and rep_fp.exists() and not force:
        log(f"[taesd_lite_ccic] already exists: {out_fp}")
        return {}

    if not torch.cuda.is_available():
        raise SystemExit("CUDA required for TAESD-Lite distillation")
    dev = "cuda"
    set_seed(seed)
    rng = np.random.default_rng(seed)

    import os
    if "HF_HUB_OFFLINE" not in os.environ and hf_cache_has("madebyollin/taesd"):
        os.environ["HF_HUB_OFFLINE"] = "1"
    from diffusers import AutoencoderTiny
    vae = AutoencoderTiny.from_pretrained("madebyollin/taesd", torch_dtype=torch.float32).to(dev).eval()
    vae.requires_grad_(False)
    scaling = float(getattr(vae.config, "scaling_factor", 1.0))

    s31 = load_script("31_optionB_taesd_lite.py", "s31_lite")
    chs = (64, 48, 32, 16)
    lite = s31.TAESDLiteDecoder(chs=chs).to(dev)

    master = read_manifest_csv(CCIC_MASTER)
    val_df = read_manifest_csv(CCIC_VAL_LOCKED)
    val_set = set(str(Path(p).resolve()) for p in val_df["filepath"])
    pool = master[(master["split"] == "train") & (~master["is_near_duplicate"])].copy()
    pool["resolved"] = [str(Path(p).resolve()) for p in pool["filepath"]]
    pool = pool[~pool["resolved"].isin(val_set)]

    pos_paths = pool[pool["label"] == 1]["resolved"].tolist()
    neg_paths = pool[pool["label"] == 0]["resolved"].tolist()
    sel_pos = rng.choice(pos_paths, size=min(n_per_class, len(pos_paths)), replace=False).tolist()
    sel_neg = rng.choice(neg_paths, size=min(n_per_class, len(neg_paths)), replace=False).tolist()
    train_paths = sel_pos + sel_neg
    rng.shuffle(train_paths)

    log(f"[taesd_lite_ccic] encoding {len(train_paths)} CCIC train images ({len(sel_pos)} pos, {len(sel_neg)} neg, 0 CRACK500)")
    t0 = time.perf_counter()
    z_train = encode_ccic_subset(vae, train_paths, dev, batch=16)  # [M,4,32,32] cpu fp32

    # Small CCIC val_locked evaluation set (50 pos + 50 neg)
    v_pos = val_df[val_df["label"] == 1]["filepath"].tolist()[:50]
    v_neg = val_df[val_df["label"] == 0]["filepath"].tolist()[:50]
    z_val = encode_ccic_subset(vae, v_pos + v_neg, dev, batch=16)

    opt = torch.optim.AdamW(lite.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.01)

    dt = amp_dtype()
    scaler = make_grad_scaler(dt)
    lite.train()
    ema_loss = None
    t_train = time.perf_counter()
    n_clean = max(1, batch // 2)
    n_mix = max(1, batch // 4)
    n_jit = max(0, batch - n_clean - n_mix)

    for step in range(1, steps + 1):
        idx_c = torch.from_numpy(rng.integers(len(z_train), size=n_clean))
        zc = z_train[idx_c].to(dev)
        parts = [zc]

        if n_mix > 0:
            ia = torch.from_numpy(rng.integers(len(z_train), size=n_mix))
            ib = torch.from_numpy(rng.integers(len(z_train), size=n_mix))
            alpha = torch.empty((n_mix, 1, 1, 1), device=dev).uniform_(0.15, 0.85)
            parts.append(alpha * z_train[ia].to(dev) + (1.0 - alpha) * z_train[ib].to(dev))

        if n_jit > 0:
            ij = torch.from_numpy(rng.integers(len(z_train), size=n_jit))
            sigma = torch.empty((n_jit, 1, 1, 1), device=dev).uniform_(0.05, 0.25)
            zj = z_train[ij].to(dev)
            parts.append(zj + sigma * torch.randn_like(zj))

        z_all = torch.cat(parts, dim=0)
        if rng.random() < 0.5:
            z_all = z_all.flip(3)
        if rng.random() < 0.5:
            z_all = z_all.flip(2)

        with torch.no_grad():
            with torch.autocast("cuda", dt):
                y_teacher = vae.decode(z_all / scaling).sample.float()
            w = torch.ones((len(z_all), 1, 256, 256), device=dev)

        with torch.autocast("cuda", dt):
            y_pred = lite(z_all)
            loss = s31.edge_losses(y_pred.float(), y_teacher, w)

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(lite.parameters(), 2.0)
        scaler.step(opt)
        scaler.update()
        sched.step()

        lv = float(loss.detach())
        ema_loss = lv if ema_loss is None else 0.95 * ema_loss + 0.05 * lv
        if step % 500 == 0 or step == steps:
            log(f"[taesd_lite_ccic] step {step:4d}/{steps} | ema_loss={ema_loss:.4f} | {time.perf_counter() - t_train:.1f}s")

    # Held-out CCIC val_locked fidelity vs full TAESD
    lite.eval()
    mses, l1s = [], []
    with torch.no_grad():
        for i in range(0, len(z_val), 16):
            zb = z_val[i:i + 16].to(dev)
            with torch.autocast("cuda", dt):
                yt = ((vae.decode(zb / scaling).sample.float() + 1.0) / 2.0).clamp(0, 1)
                yp = ((lite(zb).float() + 1.0) / 2.0).clamp(0, 1)
            mses.append(((yp - yt) ** 2).mean(dim=(1, 2, 3)).cpu())
            l1s.append((yp - yt).abs().mean(dim=(1, 2, 3)).cpu())
    mses = torch.cat(mses).numpy()
    psnr_db = float(np.mean([10.0 * math.log10(1.0 / max(float(m), 1e-12)) for m in mses]))
    l1_mean = float(torch.cat(l1s).mean().item())

    out_fp.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        state_dict={k: v.detach().cpu() for k, v in lite.state_dict().items()},
        chs=chs,
        steps=steps,
        provenance="ccic_train_only_zero_crack500",
        n_ccic_pos=len(sel_pos),
        n_ccic_neg=len(sel_neg),
        seed=seed,
        val_psnr_db=round(psnr_db, 3),
    )
    torch.save(payload, out_fp)
    report = dict(
        ckpt=str(out_fp),
        chs=list(chs),
        params=int(sum(p.numel() for p in lite.parameters())),
        steps=steps,
        batch=batch,
        n_ccic_pos=len(sel_pos),
        n_ccic_neg=len(sel_neg),
        n_crack500=0,
        val_ccic_n=len(z_val),
        val_psnr_db=round(psnr_db, 3),
        val_l1=round(l1_mean, 5),
        final_ema_loss=round(float(ema_loss), 5),
        total_seconds=round(time.perf_counter() - t0, 1),
    )
    write_json(rep_fp, report)
    log(f"[taesd_lite_ccic] saved {out_fp} | val PSNR {psnr_db:.2f} dB, L1 {l1_mean:.5f} ({report['total_seconds']}s)")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(TAESD_LITE_CCIC_CKPT))
    ap.add_argument("--n-per-class", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    distill(Path(a.out), n_per_class=a.n_per_class, steps=a.steps, batch=a.batch,
            lr=a.lr, seed=a.seed, force=a.force)


if __name__ == "__main__":
    main()

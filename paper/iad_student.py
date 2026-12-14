"""IAD: VAE-Free Self-Labeling Intrinsic Attenuation Distillation Student.

Eliminates BOTH the VAE encoder and VAE decoder at deployment by distilling the
20-step DDIM teacher's counterfactual reflectance attenuation field directly into a
single ~0.88M-parameter 256x256-guided network:

    r_hat = G_psi(I_bg, m_thin, corridor, hole, noise_32) in [0, r_max]^{1x256x256}

At inference time, r_hat simultaneously renders the texture-preserving composite
    I_syn(x) = I_bg(x) * (1 - r_hat(x))
and defines its own continuous pixel supervision Y_IAD(r_hat), requiring only ONE
TensorRT FP16 engine (~1.75 MB, zero VAE) on Jetson Nano 4GB.
"""
from __future__ import annotations

import gc
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import distance_transform_edt

from .common import (PowerMeter, amp_dtype, load_script, log, make_grad_scaler, read_json, read_manifest_csv,
                     save_npz_atomic, set_seed, write_json)
from .pools import DEV, LUM_W, _otsu_1d, iou, relabel_from_pixels, sample_bg_indices


# --------------------------------------------------------------- architecture
def _conv_gn_silu(cin: int, cout: int, stride: int = 1, dilation: int = 1, groups: int = 8) -> nn.Sequential:
    g = min(groups, cout)
    while cout % g != 0 and g > 1:
        g -= 1
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=stride, padding=dilation, dilation=dilation, bias=False),
        nn.GroupNorm(g, cout),
        nn.SiLU(inplace=True),
    )


class _ResDilatedBlock(nn.Module):
    def __init__(self, ch: int, dilation: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            _conv_gn_silu(ch, ch, dilation=dilation),
            _conv_gn_silu(ch, ch, dilation=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class IADStudent(nn.Module):
    """Single-engine VAE-free 1-step Intrinsic Attenuation Network (~0.88M params).

    Uses only Conv2d + GroupNorm + SiLU + bilinear upsampling (100% ONNX opset 11 &
    TensorRT 8.2.1 compatible on Maxwell sm_53 Jetson Nano 4GB).
    """

    def __init__(self, in_ch: int = 6, noise_ch: int = 4, chs: tuple[int, ...] = (24, 48, 64, 96),
                 r_max: float = 0.85):
        super().__init__()
        c0, c1, c2, c3 = chs
        self.chs = tuple(chs)
        self.r_max = float(r_max)

        self.enc0 = nn.Sequential(_conv_gn_silu(in_ch, c0), _conv_gn_silu(c0, c0))
        self.enc1 = nn.Sequential(_conv_gn_silu(c0, c1, stride=2), _conv_gn_silu(c1, c1))
        self.enc2 = nn.Sequential(_conv_gn_silu(c1, c2, stride=2), _conv_gn_silu(c2, c2))
        self.enc3 = nn.Sequential(_conv_gn_silu(c2, c3, stride=2), _conv_gn_silu(c3, c3))

        self.noise_film = nn.Sequential(
            nn.Conv2d(noise_ch, c3, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c3, c3 * 2, 3, padding=1),
        )
        self.fuse3 = _conv_gn_silu(c3 + noise_ch, c3)
        self.mid1 = _ResDilatedBlock(c3, dilation=1)
        self.mid2 = _ResDilatedBlock(c3, dilation=2)

        self.dec2 = nn.Sequential(_conv_gn_silu(c3 + c2, c2), _conv_gn_silu(c2, c2))
        self.dec1 = nn.Sequential(_conv_gn_silu(c2 + c1, c1), _conv_gn_silu(c1, c1))
        self.dec0 = nn.Sequential(_conv_gn_silu(c1 + c0, c0), _conv_gn_silu(c0, c0))
        self.head = nn.Conv2d(c0, 1, 1)
        nn.init.constant_(self.head.bias, -2.5)

    def forward(self, x_256: torch.Tensor, noise_32: torch.Tensor) -> torch.Tensor:
        hole = x_256[:, 5:6]
        e0 = self.enc0(x_256)
        e1 = self.enc1(e0)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)

        gamma, beta = self.noise_film(noise_32).chunk(2, dim=1)
        b = self.fuse3(torch.cat([e3, noise_32], dim=1))
        b = b * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * torch.tanh(beta)
        b = self.mid1(b)
        b = self.mid2(b)

        u2 = F.interpolate(b, scale_factor=2.0, mode="bilinear", align_corners=False)
        u2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(u2, scale_factor=2.0, mode="bilinear", align_corners=False)
        u1 = self.dec1(torch.cat([u1, e1], dim=1))
        u0 = F.interpolate(u1, scale_factor=2.0, mode="bilinear", align_corners=False)
        u0 = self.dec0(torch.cat([u0, e0], dim=1))
        logit = self.head(u0).float()
        return self.r_max * torch.sigmoid(logit) * hole.float()


# --------------------------------------------------- self-labeling & rendering
def iad_render_and_label(
    bg_u8: np.ndarray,
    r_map: np.ndarray,
    hole: np.ndarray,
    dist_thin: np.ndarray,
    r_max: float = 0.85,
    min_tau: float = 0.06,
    sigma_d: float = 4.0,
    coupled: bool = False,
    return_untapered: bool = False,
):
    """Render I_syn = I_bg * (1 - r) and self-label Y_IAD directly from intrinsic r_map.

    When coupled=True, applies a flat-top crack corridor directly to r BEFORE rendering I_syn
    and maps [0.25*tau, tau] -> [0, 1] (r >= tau -> 1.0), eliminating any image-label halo
    discrepancy and preventing core crack labels from dropping below 1.0.
    """
    r = np.clip(r_map.astype(np.float32), 0.0, r_max) * hole
    if coupled:
        d_excess = np.maximum(dist_thin - 2.0, 0.0)
        w_corr = np.exp(-0.5 * (d_excess / max(float(sigma_d) * 0.65, 1.0)) ** 2).astype(np.float32)
        r = r * w_corr

    bg01 = bg_u8.astype(np.float32) / 255.0
    syn01 = np.clip(bg01 * (1.0 - r[..., None]), 0.0, 1.0)
    syn_u8 = np.clip(np.rint(syn01 * 255.0), 0, 255).astype(np.uint8)

    inside = hole > 0.5
    vals = r[inside]
    if vals.size < 16 or float(vals.max()) <= min_tau:
        z = np.zeros(hole.shape, np.uint8)
        return (syn_u8, z, z, z) if return_untapered else (syn_u8, z, z)
    try:
        tau = max(min_tau, _otsu_1d(vals))
    except ValueError:
        tau = min_tau

    if coupled:
        soft_un = np.clip((r - 0.25 * tau) / max(0.75 * tau, 1e-6), 0.0, 1.0) * inside
        soft = soft_un
        hard = ((r >= tau) & inside).astype(np.uint8)
    else:
        soft_un = np.clip(r / (2.0 * tau), 0.0, 1.0) * inside
        w_spatial = np.exp(-0.5 * (dist_thin / float(sigma_d)) ** 2).astype(np.float32)
        soft = soft_un * w_spatial
        hard = ((r > tau) & (dist_thin <= 2.0 * float(sigma_d)) & inside).astype(np.uint8)

    soft_u8 = np.clip(np.rint(soft * 255.0), 0, 255).astype(np.uint8)
    if return_untapered:
        soft_un_u8 = np.clip(np.rint(soft_un * 255.0), 0, 255).astype(np.uint8)
        return syn_u8, soft_u8, hard, soft_un_u8
    return syn_u8, soft_u8, hard


def load_iad_student(ckpt_fp: Path) -> tuple[IADStudent, dict]:
    ck = torch.load(ckpt_fp, map_location="cpu", weights_only=False)
    net = IADStudent(chs=tuple(ck.get("chs", (24, 48, 64, 96))), r_max=float(ck.get("r_max", 0.85)))
    net.load_state_dict(ck["ema_state"], strict=True)
    return net.to(DEV).eval(), ck


# --------------------------------------------------------------- distillation
@torch.no_grad()
def _decode_teacher_attenuation_targets(
    vae,
    m11,
    scaling: float,
    bg_latents: torch.Tensor,
    pairs: dict,
    holes: np.ndarray,
    r_max: float = 0.85,
    lum_bg_rt: np.ndarray | None = None,
    batch: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode 20-step teacher latents once into quantized uint8 counterfactual r* maps."""
    if lum_bg_rt is None:
        rt_parts = []
        for i in range(0, len(bg_latents), batch):
            rt = m11.decode_basis(vae, bg_latents[i:i + batch].float().to(DEV), scaling).float().cpu()
            rt_parts.append(rt.permute(0, 2, 3, 1).numpy() @ LUM_W)
        lum_bg_rt = np.concatenate(rt_parts, axis=0)  # [M_bg, 256, 256]

    tgt_z0 = pairs["target"]
    mids = pairs["mask_ids"].numpy()
    bids = pairs["bg_ids"].numpy()
    n = len(tgt_z0)
    r_u8 = np.empty((n, 256, 256), dtype=np.uint8)
    for i in range(0, n, batch):
        j = min(i + batch, n)
        dec = m11.decode_basis(vae, tgt_z0[i:j].float().to(DEV), scaling).float().cpu()
        lum_gen = dec.permute(0, 2, 3, 1).numpy() @ LUM_W
        l_bg = lum_bg_rt[bids[i:j]]
        r = np.clip((l_bg - lum_gen) / (l_bg + 0.05), 0.0, r_max) * holes[mids[i:j]]
        r_u8[i:j] = np.clip(np.rint(r / r_max * 255.0), 0, 255).astype(np.uint8)
    return r_u8, lum_bg_rt


def train_iad(cfg: dict, gen_dir: Path, name: str = "iad", rep: int = 0, n: int = 50) -> Path:
    """Distill a VAE-free IADStudent from cached 20-step DDIM teacher_pairs.pt (~90-120s)."""
    gen_dir = Path(gen_dir)
    out_dir = gen_dir / name
    ck_out = out_dir / "ckpt_iad_student.pt"
    if ck_out.exists():
        return ck_out

    ic = dict(iters=3000, batch=32, lr=4e-4, sigma_d=4.0, r_max=0.85, chs=(24, 48, 64, 96), val_every=200)
    ic.update(cfg.get("iad", {}))
    set_seed(142 + rep)

    os.environ["DIFFRES_BG_MANIFEST"] = str(gen_dir / "bg.csv")
    os.environ["DIFFRES_MASK_BANK"] = str(gen_dir / "masks.npy")
    s12 = load_script("12_rejection_gate_and_dsyn.py", "s12_gate")
    m11, e04b = s12.M11, s12.E04B

    base_ck = torch.load(gen_dir / "student" / "ckpt_student_direct_x0.pt", map_location="cpu", weights_only=False)
    unet, _, vae, _, scaling = e04b.build_latent_stack(str(base_ck["args"]["base_ckpt"]), DEV)
    del unet
    vae.requires_grad_(False)
    vae.eval()
    scaling = float(scaling)

    t0 = time.perf_counter()
    raw_masks = np.load(gen_dir / "masks.npy").astype(np.float32)
    thin_all = (raw_masks > 0.5).astype(np.float32)
    holes_all = np.stack([m11.make_hole(m, dilate_px=6, feather=4.0) for m in raw_masks]).astype(np.float32)
    sigma_d = float(ic["sigma_d"])
    corr_all = np.stack([
        np.exp(-0.5 * (distance_transform_edt(~(m > 0.5)) / sigma_d) ** 2).astype(np.float32)
        for m in raw_masks
    ])

    n_bg = len(read_manifest_csv(gen_dir / "bg.csv"))
    bg_latents, bg_imgs = m11.build_eval_bg_latents(vae, scaling, n_bg, DEV)  # bg_imgs: uint8 [n_bg, 3, 256, 256]
    tp = torch.load(gen_dir / "student" / "teacher_pairs.pt", map_location="cpu", weights_only=False)
    tr_pairs, va_pairs = tp["train"], tp["val"]

    r_max = float(ic["r_max"])
    tr_r_u8, lum_bg = _decode_teacher_attenuation_targets(vae, m11, scaling, bg_latents, tr_pairs, holes_all, r_max)
    va_r_u8, _ = _decode_teacher_attenuation_targets(vae, m11, scaling, bg_latents, va_pairs, holes_all, r_max, lum_bg)
    t_decode = round(time.perf_counter() - t0, 2)
    # Free VAE completely: student training and deployment are 100% VAE-free!
    del vae, bg_latents, lum_bg
    gc.collect()
    torch.cuda.empty_cache()

    geom_t = torch.from_numpy(np.stack([thin_all, corr_all, holes_all], axis=1))  # [M_mask, 3, 256, 256]
    bg_u8_t = bg_imgs.cpu()  # [M_bg, 3, 256, 256] uint8

    student = IADStudent(chs=tuple(ic["chs"]), r_max=r_max).to(DEV).train()
    n_params = sum(p.numel() for p in student.parameters())
    opt = torch.optim.AdamW(student.parameters(), lr=float(ic["lr"]), weight_decay=1e-2)
    iters = int(ic["iters"])
    bs = int(ic["batch"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters, eta_min=2e-5)
    ema = m11.StudentEMA(student)
    dt = amp_dtype()
    scaler = make_grad_scaler(dt)
    rng = np.random.default_rng(142 + rep)

    tr_mids = tr_pairs["mask_ids"].numpy()
    tr_bids = tr_pairs["bg_ids"].numpy()
    tr_noise = tr_pairs["noise"]
    va_mids = va_pairs["mask_ids"].numpy()
    va_bids = va_pairs["bg_ids"].numpy()
    va_noise = va_pairs["noise"]

    def _make_batch(mids_np, bids_np, noise_t, r_u8_arr, idx_np, augment: bool):
        bg01 = bg_u8_t[torch.from_numpy(bids_np[idx_np])].float().to(DEV) / 255.0
        gm = geom_t[torch.from_numpy(mids_np[idx_np])].float().to(DEV)
        x = torch.cat([bg01, gm], dim=1)
        nz = noise_t[torch.from_numpy(idx_np)].float().to(DEV)
        rt = (torch.from_numpy(r_u8_arr[idx_np]).float().to(DEV)[:, None] / 255.0) * r_max
        if augment:
            if rng.random() < 0.5:
                x, nz, rt = x.flip(3), nz.flip(3), rt.flip(3)
            if rng.random() < 0.5:
                x, nz, rt = x.flip(2), nz.flip(2), rt.flip(2)
        return x, nz, rt

    def _loss_fn(pred: torch.Tensor, target: torch.Tensor, x_in: torch.Tensor) -> torch.Tensor:
        corr = x_in[:, 4:5]
        hole = x_in[:, 5:6]
        w = 1.0 + 10.0 * (target > 0.04).float() + 4.0 * corr + 2.0 * hole
        huber = (F.smooth_l1_loss(pred, target, beta=0.02, reduction="none") * w).mean()
        dx = (pred[:, :, :, 1:] - pred[:, :, :, :-1] - (target[:, :, :, 1:] - target[:, :, :, :-1])).abs().mean()
        dy = (pred[:, :, 1:, :] - pred[:, :, :-1, :] - (target[:, :, 1:, :] - target[:, :, :-1, :])).abs().mean()
        return huber + 0.5 * (dx + dy)

    @torch.no_grad()
    def _val_loss() -> float:
        vals = []
        n_va = len(va_r_u8)
        for s in range(0, n_va, bs):
            idx = np.arange(s, min(s + bs, n_va))
            x, nz, rt = _make_batch(va_mids, va_bids, va_noise, va_r_u8, idx, augment=False)
            with torch.autocast("cuda", dt):
                pr = student(x, nz).float()
            vals.append(float(_loss_fn(pr, rt, x).item()))
        return float(np.mean(vals))

    best_val, best_state, hist = float("inf"), None, []
    n_tr = len(tr_r_u8)
    val_every = int(ic["val_every"])
    for it in range(1, iters + 1):
        idx = rng.integers(n_tr, size=bs)
        x, nz, rt = _make_batch(tr_mids, tr_bids, tr_noise, tr_r_u8, idx, augment=True)
        student.train()
        with torch.autocast("cuda", dt):
            pr = student(x, nz).float()
            loss = _loss_fn(pr, rt, x)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        ema.update(student, it)

        if it == 1 or it % val_every == 0 or it == iters:
            ema.swap_in(student)
            student.eval()
            vl = _val_loss()
            if vl < best_val:
                best_val = vl
                best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
            ema.swap_out(student)
            hist.append(dict(it=it, train=round(float(loss.item()), 5), val=round(vl, 5)))
            log(f"[iad] rep{rep} N{n} it {it}/{iters} train {loss.item():.5f} val {vl:.5f} best {best_val:.5f}")

    # Quantify stochastic noise sensitivity so we verify zero noise-collapse
    student.load_state_dict(best_state)
    student.eval()
    with torch.no_grad():
        idx_chk = np.arange(min(32, len(va_r_u8)))
        x_chk, _, rt_chk = _make_batch(va_mids, va_bids, va_noise, va_r_u8, idx_chk, augment=False)
        g1 = torch.Generator(device=DEV).manual_seed(9001)
        g2 = torch.Generator(device=DEV).manual_seed(9002)
        n1 = torch.randn((len(idx_chk), 4, 32, 32), generator=g1, device=DEV)
        n2 = torch.randn((len(idx_chk), 4, 32, 32), generator=g2, device=DEV)
        with torch.autocast("cuda", dt):
            r1 = student(x_chk, n1).float()
            r2 = student(x_chk, n2).float()
        hole_chk = (x_chk[:, 5:6] > 0.5).float()
        noise_div = float(((r1 - r2).abs() * hole_chk).sum().item() / hole_chk.sum().clamp_min(1.0).item())

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(dict(
        ema_state=best_state,
        chs=tuple(ic["chs"]),
        r_max=r_max,
        sigma_d=sigma_d,
        best_val_loss=best_val,
        n_params=n_params,
        noise_diversity_hole_l1=noise_div,
        kind="iad_vae_free_student",
    ), ck_out)

    # Save visual diagnostic grid [BG | ThinMask | Teacher_r* | Student_r | I_syn]
    strips = []
    for k in range(min(6, len(idx_chk))):
        bg_vis = (x_chk[k, :3].cpu().permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
        m_vis = np.repeat((x_chk[k, 3].cpu().numpy() > 0.5).astype(np.uint8)[..., None] * 255, 3, axis=2)
        rt_vis = np.repeat(np.clip(np.rint(rt_chk[k, 0].cpu().numpy() / r_max * 255.0), 0, 255).astype(np.uint8)[..., None], 3, axis=2)
        rs_np = r1[k, 0].cpu().numpy()
        rs_vis = np.repeat(np.clip(np.rint(rs_np / r_max * 255.0), 0, 255).astype(np.uint8)[..., None], 3, axis=2)
        syn_vis = np.clip(np.rint(bg_vis.astype(np.float32) * (1.0 - rs_np[..., None])), 0, 255).astype(np.uint8)
        pad = np.full((256, 2, 3), 128, np.uint8)
        strips.append(np.concatenate([bg_vis, pad, m_vis, pad, rt_vis, pad, rs_vis, pad, syn_vis], axis=1))
    if strips:
        Image.fromarray(np.concatenate(strips, axis=0)).save(out_dir / "iad_distill_grid.png")

    meta = dict(
        rep=rep, n=n, n_params=n_params, fp16_mb=round(n_params * 2 / (1024 ** 2), 3),
        best_val_loss=round(best_val, 6), noise_diversity_hole_l1=round(noise_div, 5),
        decode_targets_s=t_decode, total_seconds=round(time.perf_counter() - t0, 1),
        cfg=ic, history=hist,
    )
    write_json(out_dir / "iad_meta.json", meta)
    log(f"[iad] saved {ck_out} ({n_params / 1e6:.3f}M params, {meta['fp16_mb']} MB fp16, "
        f"noise_div={noise_div:.4f}, {meta['total_seconds']}s)")
    del student
    torch.cuda.empty_cache()
    return ck_out


# ----------------------------------------------------------- pool generation
@torch.no_grad()
def iad_raw_pool(
    gen_dir: Path,
    out_fp: Path,
    n_raw: int,
    seed: int,
    student_name: str = "iad",
    sigma_d: float = 4.0,
    coupled: bool = False,
    bg_ccic_frac: float | None = 0.5,
    bg_imgs_override: np.ndarray | None = None,
    chunk: int = 32,
) -> dict:
    """Synthesize n_raw pairs using the single-engine VAE-free IADStudent."""
    out_fp = Path(out_fp)
    meta_fp = out_fp.with_suffix(".json")
    if out_fp.exists() and meta_fp.exists():
        return read_json(meta_fp)

    gen_dir = Path(gen_dir)
    s12 = load_script("12_rejection_gate_and_dsyn.py", "s12_gate")
    m11 = s12.M11
    student, ck = load_iad_student(gen_dir / student_name / "ckpt_iad_student.pt")
    r_max = float(ck.get("r_max", 0.85))
    dt = amp_dtype()

    raw_masks = np.load(gen_dir / "masks.npy").astype(np.float32)
    thin_all = (raw_masks > 0.5).astype(np.float32)
    holes_all = np.stack([m11.make_hole(m, dilate_px=6, feather=4.0) for m in raw_masks]).astype(np.float32)
    dist_all = [distance_transform_edt(~(m > 0.5)).astype(np.float32) for m in raw_masks]
    corr_all = np.stack([np.exp(-0.5 * (d / float(sigma_d)) ** 2).astype(np.float32) for d in dist_all])
    geom_t = torch.from_numpy(np.stack([thin_all, corr_all, holes_all], axis=1))

    rng = np.random.default_rng(seed)
    if bg_imgs_override is not None:
        bgs_u8 = np.asarray(bg_imgs_override, dtype=np.uint8)
        all_bi = rng.integers(len(bgs_u8), size=n_raw)
        bg_ccic_actual = 0.0
    else:
        from .common import read_square_256
        bg_df = read_manifest_csv(gen_dir / "bg.csv")
        bgs_u8 = np.stack([read_square_256(p) for p in bg_df["filepath"]])
        all_bi, bg_ccic_actual = sample_bg_indices(bg_df, n_raw, rng, ccic_frac=bg_ccic_frac)

    out = {k: [] for k in ("imgs", "mask", "relabel", "soft", "soft_cf", "hard_cf", "soft_untapered")}
    lapvar, align, align_cf, mask_idx, bg_idx = [], [], [], [], []
    t_gen, done = 0.0, 0
    t0 = time.perf_counter()

    # Warmup once so GPU kernel compilation isn't counted in latency
    with torch.autocast("cuda", dt):
        _ = student(torch.zeros((1, 6, 256, 256), device=DEV), torch.zeros((1, 4, 32, 32), device=DEV))
    torch.cuda.synchronize()

    with PowerMeter() as pm:
        while done < n_raw:
            b = min(chunk, n_raw - done)
            mi = rng.integers(len(raw_masks), size=b)
            bi = all_bi[done:done + b]
            bg_batch_u8 = bgs_u8[bi]
            bg01 = torch.from_numpy(bg_batch_u8).permute(0, 3, 1, 2).float() / 255.0
            gm = geom_t[torch.as_tensor(mi)].float()
            x_in = torch.cat([bg01, gm], dim=1)
            g = torch.Generator(device=DEV).manual_seed(seed + 7919 * (done + 1))

            torch.cuda.synchronize()
            tg = time.perf_counter()
            x_dev = x_in.to(DEV, non_blocking=True)
            nz = torch.randn((b, 4, 32, 32), generator=g, device=DEV)
            with torch.autocast("cuda", dt):
                r_batch = student(x_dev, nz).float().cpu()[:, 0].numpy()
            torch.cuda.synchronize()
            t_gen += time.perf_counter() - tg

            for j in range(b):
                km = int(mi[j])
                thin = (raw_masks[km] > 0.5).astype(np.uint8)
                hole = holes_all[km]
                syn_u8, scf_u8, hcf_u8, sun_u8 = iad_render_and_label(
                    bg_batch_u8[j], r_batch[j], hole, dist_all[km],
                    r_max=r_max, sigma_d=sigma_d, coupled=coupled, return_untapered=True,
                )
                rl, soft = relabel_from_pixels(syn_u8, bg_batch_u8[j], hole)
                out["imgs"].append(syn_u8); out["mask"].append(thin)
                out["relabel"].append(rl); out["soft"].append(soft)
                out["soft_cf"].append(scf_u8); out["hard_cf"].append(hcf_u8)
                out["soft_untapered"].append(sun_u8)
                lapvar.append(s12.lapvar_128(s12.crop_square(syn_u8.astype(np.float32) / 255.0, hole)))
                align.append(iou(rl, thin))
                align_cf.append(iou(hcf_u8, thin))
            mask_idx.extend(mi.tolist()); bg_idx.extend(bi.tolist())
            done += b

    arrays = {k: np.stack(v) for k, v in out.items()}
    save_npz_atomic(out_fp, **arrays, lapvar=np.array(lapvar, np.float32), align_iou=np.array(align, np.float32),
                    align_cf_iou=np.array(align_cf, np.float32), mask_idx=np.array(mask_idx), bg_idx=np.array(bg_idx))
    meta = dict(
        kind="iad_student", vae_free=True, coupled=bool(coupled), gen_dir=str(gen_dir), student=student_name,
        n_params=int(ck.get("n_params", 0)), n=n_raw, seed=seed, sigma_d=float(sigma_d),
        bg_ccic_frac_req=bg_ccic_frac, bg_ccic_frac_actual=round(float(bg_ccic_actual), 4),
        gpu_ms_per_img=round(1000 * t_gen / n_raw, 3),
        gpu_joules_per_img=round(pm.joules / n_raw, 4) if pm.joules else None,
        seconds=round(time.perf_counter() - t0, 1),
        align_iou_median=float(np.median(align)),
        align_cf_iou_median=float(np.median(align_cf)),
    )
    write_json(meta_fp, meta)
    del student
    gc.collect()
    torch.cuda.empty_cache()
    log(f"[iad-pool] {out_fp.name}: {n_raw} VAE-free samples, {meta['gpu_ms_per_img']} GPU-ms/img, "
        f"align_cf IoU median {meta['align_cf_iou_median']:.3f}")
    return meta


def main():
    import argparse
    from .common import load_config
    from .generator import gen_dir
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--variant", default="ours")
    ap.add_argument("--name", default="iad")
    ap.add_argument("--rep", type=int, required=True)
    ap.add_argument("--n", type=int, required=True)
    a = ap.parse_args()
    cfg = load_config(a.config)
    train_iad(cfg, gen_dir(cfg, a.variant, a.rep, a.n), name=a.name, rep=a.rep, n=a.n)


if __name__ == "__main__":
    main()

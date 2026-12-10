"""Phase 2.2 (+2.1c): adversarially fine-tuned one-step student.

Starts from the run's distilled student (same TinyUNet, so edge cost is unchanged)
and optimises, on the run's own teacher pairs:

  w_reg * Huber(student, 20-step teacher target)       stay close to the teacher
  w_adv * hinge-GAN on 64x64 crack crops               sharp, realistic crack texture;
          real crops come only from the N labelled images (DiffAugment + R1)
  w_out * |composite - background| on hole \\ dilate(thin mask, 3 px)
                                                     leave non-crack pixels in the hole
                                                     unchanged, so the thin mask stays a
                                                     correct label (Phase 2.1c)

Output: <gen_dir>/<name>/ckpt_student_direct_x0.pt in the same format as scripts/11g
(``ema_state`` + ``args.base_ckpt``), so pools.py can sample from it unchanged.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import binary_dilation

from .common import (amp_dtype, load_script, log, make_grad_scaler, manifests_dir, read_manifest_csv, read_mask_256,
                     read_rgb_256, set_seed, write_json)

DEV = "cuda"


# ---------------------------------------------------------------- DiffAugment
def diff_augment(x: torch.Tensor) -> torch.Tensor:
    """Color + translation + cutout (Zhao et al., 2020), differentiable, per sample."""
    b = x.shape[0]
    x = x + (torch.rand(b, 1, 1, 1, device=x.device) - 0.5) * 0.4
    mean = x.mean(dim=1, keepdim=True)
    x = (x - mean) * (torch.rand(b, 1, 1, 1, device=x.device) * 2) + mean
    mean = x.mean(dim=[1, 2, 3], keepdim=True)
    x = (x - mean) * (torch.rand(b, 1, 1, 1, device=x.device) + 0.5) + mean
    h, w = x.shape[2:]
    s = max(1, h // 8)
    pad = F.pad(x, (s, s, s, s), mode="reflect")
    ty, tx = torch.randint(0, 2 * s + 1, (2,)).tolist()
    x = pad[:, :, ty:ty + h, tx:tx + w]
    cut = h // 4
    cy, cx = torch.randint(0, h - cut + 1, (2,)).tolist()
    mask = torch.ones_like(x[:, :1])
    mask[:, :, cy:cy + cut, cx:cx + cut] = 0
    return x * mask


class CropD(nn.Module):
    """Small spectral-norm patch discriminator for 64x64 crops in [-1, 1]."""

    def __init__(self, ch=64):
        super().__init__()
        sn = nn.utils.spectral_norm
        self.net = nn.Sequential(
            sn(nn.Conv2d(3, ch, 4, 2, 1)), nn.LeakyReLU(0.2, True),
            sn(nn.Conv2d(ch, ch * 2, 4, 2, 1)), nn.LeakyReLU(0.2, True),
            sn(nn.Conv2d(ch * 2, ch * 4, 4, 2, 1)), nn.LeakyReLU(0.2, True),
            sn(nn.Conv2d(ch * 4, 1, 3, 1, 1)))

    def forward(self, x):
        return self.net(x).mean(dim=[1, 2, 3])


def crops_at(img: torch.Tensor, centers: list[tuple[int, int]], size: int) -> torch.Tensor:
    h = img.shape[-1]
    out = []
    for i, (cy, cx) in enumerate(centers):
        y0 = int(min(max(cy - size // 2, 0), h - size))
        x0 = int(min(max(cx - size // 2, 0), h - size))
        out.append(img[i, :, y0:y0 + size, x0:x0 + size])
    return torch.stack(out)


def random_center(coords: np.ndarray, rng) -> tuple[int, int]:
    if len(coords) == 0:
        return 128, 128
    y, x = coords[int(rng.integers(len(coords)))]
    return int(y), int(x)


def train_adv(cfg: dict, gen_dir: Path, name: str, rep: int, n: int) -> Path:
    gen_dir = Path(gen_dir)
    out_dir = gen_dir / name
    ck_out = out_dir / "ckpt_student_direct_x0.pt"
    if ck_out.exists():
        return ck_out
    ac = cfg["adv"]
    set_seed(42 + rep)
    import os
    os.environ["DIFFRES_BG_MANIFEST"] = str(gen_dir / "bg.csv")
    os.environ["DIFFRES_MASK_BANK"] = str(gen_dir / "masks.npy")
    s12 = load_script("12_rejection_gate_and_dsyn.py", "s12_gate")
    m11, e04b = s12.M11, s12.E04B

    base_ck = torch.load(gen_dir / "student" / "ckpt_student_direct_x0.pt", map_location="cpu", weights_only=False)
    student = m11.TinyUNet(w=(32, 64, 96), tem=128)
    student.load_state_dict(base_ck["ema_state"], strict=True)
    student = student.to(DEV).train()
    ema = m11.StudentEMA(student)
    unet, _, vae, _, scaling = e04b.build_latent_stack(str(base_ck["args"]["base_ckpt"]), DEV)
    del unet
    vae.requires_grad_(False)
    vae.eval()
    scaling = float(scaling)

    pairs = torch.load(gen_dir / "student" / "teacher_pairs.pt", map_location="cpu", weights_only=False)["train"]
    raw_masks = np.load(gen_dir / "masks.npy").astype(np.float32)
    holes = np.stack([m11.make_hole(m, dilate_px=6, feather=4.0) for m in raw_masks]).astype(np.float32)
    thin = raw_masks > 0.5
    keep_out = np.stack([(h > 0.5) & ~binary_dilation(t, iterations=3) for h, t in zip(holes, thin)])
    thin_coords = [np.argwhere(t) for t in thin]
    n_bg = len(pd.read_csv(gen_dir / "bg.csv"))
    _, bg_imgs = m11.build_eval_bg_latents(vae, scaling, n_bg, DEV)  # uint8 [n_bg,3,256,256], same order as bg_ids

    tr = read_manifest_csv(manifests_dir(cfg) / f"rep{rep}" / f"train_N{n}.csv")
    real_x = torch.from_numpy(np.stack([read_rgb_256(p) for p in tr["filepath"]])).permute(0, 3, 1, 2).float() / 127.5 - 1
    real_coords = [np.argwhere(read_mask_256(p) > 0) for p in tr["mask_filepath"]]

    D = CropD().to(DEV)
    opt_g = torch.optim.Adam(student.parameters(), lr=float(ac["lr"]), betas=(0.0, 0.99))
    opt_d = torch.optim.Adam(D.parameters(), lr=float(ac["lr_d"]), betas=(0.0, 0.99))
    rng = np.random.default_rng(42 + rep)
    dt = amp_dtype()
    scaler_g = make_grad_scaler(dt)
    bs, size, iters = int(ac["batch"]), int(ac["crop"]), int(ac["iters"])
    n_pairs = len(pairs["target"])
    hist = []
    t0 = time.perf_counter()
    for it in range(1, iters + 1):
        ids = torch.from_numpy(rng.integers(n_pairs, size=bs))
        noise = pairs["noise"][ids].float().to(DEV)
        m_lat = pairs["mask"][ids].float().to(DEV)
        z_bg = pairs["bg"][ids].float().to(DEV)
        target = pairs["target"][ids].float().to(DEV)
        mids = pairs["mask_ids"][ids].numpy()
        bids = pairs["bg_ids"][ids].numpy()
        hole = torch.from_numpy(holes[mids])[:, None].to(DEV)
        region = torch.from_numpy(keep_out[mids])[:, None].float().to(DEV)
        bg01 = bg_imgs[torch.from_numpy(bids)].float().to(DEV) / 255.0

        t = torch.full((bs,), 999, device=DEV, dtype=torch.long)
        with torch.autocast("cuda", dt):
            pred = student(torch.cat([noise, m_lat, z_bg], 1), t).float()
        z0 = m_lat * pred + (1 - m_lat) * z_bg
        with torch.autocast("cuda", dt):
            dec = ((vae.decode(z0 / scaling).sample.float() + 1) / 2).clamp(0, 1)
        comp = hole * dec + (1 - hole) * bg01
        fake = crops_at(comp * 2 - 1, [random_center(thin_coords[k], rng) for k in mids], size)

        # ---- discriminator
        ridx = rng.integers(len(real_x), size=bs)
        real = crops_at(real_x[ridx].to(DEV), [random_center(real_coords[k], rng) for k in ridx], size)
        flip = torch.rand(bs, device=DEV) < 0.5
        real = torch.where(flip[:, None, None, None], real.flip(3), real)
        real.requires_grad_(it % int(ac["r1_every"]) == 0)
        d_real = D(diff_augment(real))
        d_fake = D(diff_augment(fake.detach()))
        loss_d = F.relu(1 - d_real).mean() + F.relu(1 + d_fake).mean()
        if real.requires_grad:
            g, = torch.autograd.grad(d_real.sum(), real, create_graph=True)
            loss_d = loss_d + float(ac["r1"]) * 0.5 * g.pow(2).sum(dim=[1, 2, 3]).mean() * int(ac["r1_every"])
        opt_d.zero_grad(set_to_none=True)
        loss_d.backward()
        opt_d.step()

        # ---- student
        w = 1.0 + 10.0 * m_lat
        loss_reg = (F.smooth_l1_loss(pred, target, beta=0.05, reduction="none") * w).mean()
        loss_out = ((comp - bg01).abs() * region).sum() / (region.sum() * 3).clamp_min(1.0)
        loss_adv = -D(diff_augment(fake)).mean()
        loss_g = float(ac["w_reg"]) * loss_reg + float(ac["w_out"]) * loss_out + float(ac["w_adv"]) * loss_adv
        opt_g.zero_grad(set_to_none=True)
        scaler_g.scale(loss_g).backward()
        scaler_g.unscale_(opt_g)
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        scaler_g.step(opt_g)
        scaler_g.update()
        ema.update(student, it)
        if it == 1 or it % max(1, iters // 20) == 0 or it == iters:
            rec = dict(it=it, reg=float(loss_reg), out=float(loss_out), adv=float(loss_adv), d=float(loss_d))
            hist.append(rec)
            log(f"[adv] rep{rep} N{n} it {it}/{iters} reg {rec['reg']:.4f} out {rec['out']:.4f} "
                f"adv {rec['adv']:+.3f} D {rec['d']:.3f}")

    ema.swap_in(student)
    ema_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
    out_dir.mkdir(parents=True, exist_ok=True)
    args = dict(base_ck["args"])
    args.update(adv=dict(ac), init_from=str(gen_dir / "student" / "ckpt_student_direct_x0.pt"))
    torch.save(dict(ema_state=ema_state, args=args, kind="direct_x0_student_adv"), ck_out)
    write_json(out_dir / "adv_meta.json", dict(history=hist, seconds=round(time.perf_counter() - t0, 1), cfg=ac))
    log(f"[adv] saved {ck_out} ({time.perf_counter() - t0:.0f}s)")
    del student, D, vae
    torch.cuda.empty_cache()
    return ck_out

"""Weeks-3/4 Stage 2, script 11: masked-inpaint LoRA teacher + few-step LCD student.

Teacher: 4x32x32 latent UNet2DModel (EXP-003 arch, base frozen) with LoRA
r=16/alpha=32 on attention and ResNet conv1/conv2/conv_shortcut, plus a
trainable 5-channel-extended conv_in (4+z_mask+4 clean bg). Training pairs
scarcity-50 CCIC/CRACK500 crack tiles and masks with crack-free backgrounds;
the entire input background is clean, matching eval. The target latent selects
cracked-image cells only under a hard latent mask (thresholded area mask).
Input (9ch) = [z_comp_t (4), M_lat_hard (1), z_bg0 (4)]. Sampling uses the same
hard latent mask; feathering is applied only when compositing decoded pixels.
The teacher combines hole-weighted epsilon loss with a direct x0 Huber loss
inside hard-mask cells for moderate noise levels.

Inference uses projected deterministic DDIM: after blending predicted x0 with
z_inp0 outside the hole, epsilon is re-derived from the current latent before
the DDIM update.

Optional legacy student: TinyUNet (~1.4M) consistency-distilled in x0-domain LCD style:
L = smooth_l1_d(f_theta(z_t1,t1), f_theta^-(zhat_t2,t2)), d from --huber_d,
EMA target f_theta^-, warm Phase A = eps-space distill from frozen teacher.
It is opt-in via --run_student; do not run it until the teacher passes the
crack-quality gate and the direct-x0 student plan is ready.

Eval: 256-synth on pristine crack-free bg + EXP_005 synthetic holes vs
locked-val positives (KID/FID @128 heavy convention, subset 100/x50) and
reference @256; ms/img batch-16 e2e latency for teacher-20 and student 1/2/4.
"""
import argparse
import copy
import importlib.util
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

os.environ.setdefault("HF_HUB_OFFLINE", "1")
if not torch.cuda.is_available():
    raise SystemExit("CUDA required")
DEV = os.environ.get("EDGE_DEV", "cuda")
SEED = int(os.environ.get("EDGE_SEED", "42"))

_HELP = {}
COND_VERSION = "clean_bg_hardlatent_x0conv_v1"


def _load(fname, modname):
    spec = importlib.util.spec_from_file_location(modname, Path(__file__).with_name(fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_HELP["04"] = _load("04_evaluate_phase1.py", "eval04")
_HELP["04b"] = _load("04b_evaluate_latent.py", "eval04b")


def gc_cuda():
    import gc
    gc.collect()
    torch.cuda.empty_cache()


# ------------------------------------------------------------ LoRA wrappers

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=16, alpha=32.0):
        super().__init__()
        self.base = base
        self.lA = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.lB = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + self.scale * F.linear(F.linear(x, self.lA), self.lB)


class LoRAConv2d(nn.Module):
    def __init__(self, base: nn.Conv2d, r=16, alpha=32.0):
        super().__init__()
        self.base = base
        self.lA = nn.Conv2d(base.in_channels, r, 1)
        nn.init.normal_(self.lA.weight, std=0.01)
        self.lB = nn.Conv2d(r, base.out_channels, 1)
        nn.init.zeros_(self.lB.weight)
        if self.lA.bias is not None:
            nn.init.zeros_(self.lA.bias)
        if self.lB.bias is not None:
            nn.init.zeros_(self.lB.bias)
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + self.scale * self.lB(self.lA(x))


def replace_module(root, qualname, new_mod):
    parts = qualname.split(".")
    par = root
    for p in parts[:-1]:
        par = par[int(p)] if p.isdigit() else getattr(par, p)
    if parts[-1].isdigit():
        par[int(parts[-1])] = new_mod
    else:
        setattr(par, parts[-1], new_mod)


def add_lora(model, r=16, alpha=32.0, conv_targets=None):
    if conv_targets is None:
        conv_targets = ("conv1", "conv2", "conv_shortcut")
    n_lin = n_conv = 0
    targets = []
    for name, mod in model.named_modules():
        tail = name.split(".")[-2:]
        if isinstance(mod, nn.Linear) and (tail[-1] in ("to_q", "to_k", "to_v")
                                           or tail == ["to_out", "0"]):
            targets.append((name, mod, "lin"))
        if isinstance(mod, nn.Conv2d) and name.split(".")[-1] in conv_targets:
            targets.append((name, mod, "conv"))
    for name, base, kind in targets:
        replace_module(model, name,
                       LoRALinear(base, r, alpha) if kind == "lin" else LoRAConv2d(base, r, alpha))
        n_lin += kind == "lin"
        n_conv += kind == "conv"
    for p in model.parameters():
        p.requires_grad_(False)
    tot = 0
    for m in model.modules():
        if isinstance(m, (LoRALinear, LoRAConv2d)):
            # The wrapped pretrained layer stays frozen; only adapter weights
            # participate in optimization.
            for p in m.base.parameters():
                p.requires_grad_(False)
            for attr in ("lA", "lB"):
                branch = getattr(m, attr)
                branch_params = [branch] if isinstance(branch, nn.Parameter) else branch.parameters()
                for p in branch_params:
                    p.requires_grad_(True)
                    tot += p.numel()
    print(f"[lora] {n_lin} attention linears + {n_conv} ResNet convs patched "
          f"({tot/1e6:.3f}M LoRA params)", flush=True)
    return model, tot


def extend_conv_in(unet, n_new=5):
    old = unet.conv_in
    ci = nn.Conv2d(4 + n_new, old.out_channels, old.kernel_size, old.stride,
                   old.padding, dilation=old.dilation, groups=old.groups,
                   bias=old.bias is not None).to(old.weight.device, old.weight.dtype)
    with torch.no_grad():
        ci.weight.zero_()
        ci.weight[:, :4] = old.weight
        if old.bias is not None:
            ci.bias.copy_(old.bias)
    ci.weight.requires_grad_(True)
    # Preserve the pretrained four latent-channel filters while learning only
    # the newly added mask/background filters.
    grad_mask = torch.ones_like(ci.weight)
    grad_mask[:, :4] = 0
    ci.weight.register_hook(lambda grad: grad * grad_mask)
    if ci.bias is not None:
        ci.bias.requires_grad_(False)
    unet.conv_in = ci
    return unet


def trainable_teacher_params(unet):
    ps = [unet.conv_in.weight]
    for m in unet.modules():
        if isinstance(m, (LoRALinear, LoRAConv2d)):
            ps += [p for p in m.parameters() if p.requires_grad]
    return ps


class TeacherAdapter(nn.Module):
    """Uniform call interface: model(cond, t_ids) -> eps tensor. Class-cond
    EXP-003 UNet always receives class_labels=1 (crack)."""

    def __init__(self, unet, label=1, x0_clip=None):
        super().__init__()
        self.unet = unet
        self.label = label
        self.x0_clip = x0_clip

    def forward(self, cond, t_ids):
        B = cond.shape[0]
        lb = torch.full((B,), self.label, device=cond.device, dtype=torch.long)
        return self.unet(cond, t_ids, class_labels=lb).sample


# ------------------------------------------------------------ data / holes

def make_hole(mask01, dilate_px=6, feather=4.0):
    from skimage.morphology import dilation, disk
    from scipy.ndimage import gaussian_filter
    m = dilation(mask01 > 0.5, disk(dilate_px))
    return gaussian_filter(m.astype(np.float32), feather)


def augment_crack_geometry(img, mask01, scale_long=1.5, scale_short=0.85):
    """Anisotropically warp a crack tile and its mask together along the mask's
    principal axis. This lengthens and narrows the labeled crack while keeping
    image/mask alignment. Image borders reflect; mask borders are empty.
    """
    from scipy.ndimage import affine_transform

    img_np = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w = mask01.shape
    coords = np.argwhere(mask01 > 0.5).astype(np.float32)
    if len(coords) < 4:
        return img, mask01
    coords -= coords.mean(axis=0, keepdims=True)
    cov = np.cov(coords, rowvar=False)
    vals, vecs = np.linalg.eigh(cov)
    axis = vecs[:, int(np.argmax(vals))].astype(np.float32)
    perp = np.array([-axis[1], axis[0]], np.float32)
    forward = (scale_long * np.outer(axis, axis)
               + scale_short * np.outer(perp, perp))
    inverse = np.linalg.inv(forward).astype(np.float32)
    center = np.array([(h - 1) / 2, (w - 1) / 2], np.float32)
    offset = center - inverse @ center

    warped_img = np.stack([
        affine_transform(img_np[..., c], inverse, offset=offset, output_shape=(h, w),
                         order=1, mode="reflect", prefilter=False)
        for c in range(3)
    ], axis=-1)
    warped_mask = affine_transform(mask01.astype(np.float32), inverse, offset=offset,
                                   output_shape=(h, w), order=1, mode="constant",
                                   cval=0.0, prefilter=False)
    warped_img = np.clip(np.rint(warped_img), 0, 255).astype(np.uint8)
    return Image.fromarray(warped_img), np.clip(warped_mask, 0, 1).astype(np.float32)


def pseudo_mask_from_img(img_path, size=256, min_frac=0.001):
    """Classical pseudo-GT used across this repo (04 morphology convention):
    otsu(gray < t) + small-component removal."""
    from skimage.filters import threshold_otsu
    from skimage.morphology import disk, label, opening
    g = np.asarray(Image.open(img_path).convert("L").resize((size, size), Image.BILINEAR), np.float32) / 255.0
    m = opening(g < threshold_otsu(g), disk(1))
    lab = label(m)
    if lab.max():
        sizes = np.bincount(lab.ravel())
        keep = sizes >= min_frac * size * size
        keep[0] = False  # label 0 is the background, not a crack component
        m = keep[lab]
    return m.astype(np.float32)


class CompositeFactory:
    """Deterministic compositional records: per basis -> (n_bg+1) scenes x hflip."""

    def __init__(self, pos, c5, bg_ccic, bg_c5, vae, scaling, device, n_bg=4, seed=SEED,
                 geom_aug_prob=0.0, geom_aug_scale_long=1.5, geom_aug_scale_short=0.85,
                 geom_aug_dilate_px=4):
        rng = np.random.default_rng(seed)
        self.device, self.vae, self.scaling = device, vae, scaling
        basis = []
        pos_m = "mask_filepath" if "mask_filepath" in pos.columns else None
        for _, row in pos.iterrows():
            basis.append(dict(img=row["filepath"], mask=row[pos_m] if pos_m else None, pool=bg_ccic))
        for _, row in c5.iterrows():
            basis.append(dict(img=row["filepath"], mask=row["mask_filepath"], pool=bg_c5))
        recs = []
        for bi, b in enumerate(basis):
            img = Image.open(b["img"]).convert("RGB").resize((256, 256), Image.BILINEAR)
            if b["mask"]:
                msk = np.asarray(Image.open(b["mask"]).convert("L").resize((256, 256), Image.BILINEAR),
                                 np.float32) / 255.0
            else:
                msk = pseudo_mask_from_img(b["img"])
            bgs = []
            for _ in range(n_bg + 1):
                bp = b["pool"][int(rng.integers(len(b["pool"])))]
                bimg = Image.open(bp).convert("RGB")
                s = min(bimg.size)
                bimg = bimg.crop(((bimg.width - s) // 2, (bimg.height - s) // 2,
                                  (bimg.width + s) // 2, (bimg.height + s) // 2)).resize((256, 256), Image.BILINEAR)
                bgs.append(bimg)
            variants = [(img, msk, 6, False)]
            if geom_aug_prob > 0 and rng.random() < geom_aug_prob:
                aug_img, aug_mask = augment_crack_geometry(
                    img, msk, scale_long=geom_aug_scale_long,
                    scale_short=geom_aug_scale_short)
                # Preserve the original pavement texture outside the new
                # crack region. Only the aligned, warped crack patch is
                # composited over an inpainted copy of its source tile.
                import cv2
                from skimage.morphology import dilation, disk
                src_np = np.asarray(img.convert("RGB"), dtype=np.uint8)
                inpaint_mask = dilation(msk > 0.5, disk(2)).astype(np.uint8) * 255
                clean_src = cv2.inpaint(src_np, inpaint_mask, 5, cv2.INPAINT_TELEA)
                aug_hole = make_hole(aug_mask, dilate_px=geom_aug_dilate_px)
                aug_np = np.asarray(aug_img.convert("RGB"), dtype=np.float32)
                aug_target = (aug_hole[..., None] * aug_np
                              + (1 - aug_hole[..., None]) * clean_src.astype(np.float32))
                aug_img = Image.fromarray(np.clip(np.rint(aug_target), 0, 255).astype(np.uint8))
                variants.append((aug_img, aug_mask, geom_aug_dilate_px, True))
            for im_variant, mask_variant, dilate_px, is_aug in variants:
                hole = make_hole(mask_variant, dilate_px=dilate_px)
                for fl in (False, True):
                    for j, bgj in enumerate(bgs):
                        # Keep pristine records once per original basis; the
                        # added variant contributes only aligned crack pairs.
                        if is_aug and j == 0:
                            continue
                        im2 = im_variant.transpose(Image.FLIP_LEFT_RIGHT) if fl else im_variant
                        bg2 = bgj.transpose(Image.FLIP_LEFT_RIGHT) if fl else bgj
                        h2 = hole[:, ::-1].copy() if fl else hole
                        I_bgpx = np.asarray(bg2).astype(np.float32) / 127.5 - 1.0
                        if j == 0:  # pristine scene: whole content = crack-free bg, hole empty
                            I_inp = np.asarray(bg2).astype(np.float32) / 127.5 - 1.0
                            I_true, M = I_inp, np.zeros((256, 256), np.float32)
                        else:  # clean background input; supervise crack only under the mask
                            I_true = np.asarray(im2).astype(np.float32) / 127.5 - 1.0
                            I_inp = I_bgpx
                            M = h2
                        recs.append(dict(basis_id=bi, I_true=I_true, I_inp=I_inp, M=M,
                                         geom_aug=is_aug, dilate_px=dilate_px, flip=fl))
        self.recs = recs
        n_aug = sum(bool(r.get("geom_aug")) for r in recs)
        print(f"[composites] {len(basis)} bases, {len(recs)} records, "
              f"{n_aug} geometry-augmented crack records", flush=True)

    @torch.no_grad()
    def encode_tensor(self, x_pm1, chunk=8):  # (N,3,256,256) [-1,1] -> (N,4,32,32) fp16 cpu
        z = []
        for i in range(0, x_pm1.shape[0], chunk):
            with torch.autocast("cuda", torch.bfloat16):
                zb = self.vae.encode(x_pm1[i:i + chunk].to(self.device)).latents
            z.append(zb.float().cpu())
        return (torch.cat(z) * self.scaling).to(torch.float16)

    @torch.no_grad()
    def finalize(self, hard_mask_thr=0.5):
        xt = torch.stack([torch.from_numpy(r["I_true"]) for r in self.recs]).permute(0, 3, 1, 2).contiguous()
        xi = torch.stack([torch.from_numpy(r["I_inp"]) for r in self.recs]).permute(0, 3, 1, 2).contiguous()
        zt = self.encode_tensor(xt)
        zi = self.encode_tensor(xi)
        del xt, xi
        gc_cuda()
        M = torch.stack([torch.from_numpy(r["M"]) for r in self.recs])[:, None]
        m_lat_soft = F.interpolate(M, size=(32, 32), mode="area")
        self.T = dict(
            z_true=zt, z_inp=zi,
            m_lat=(m_lat_soft > hard_mask_thr).to(torch.float16),
            m_lat_soft=m_lat_soft.to(torch.float16),
            m_px=M.to(torch.float16),
            basis=torch.tensor([r["basis_id"] for r in self.recs], dtype=torch.long),
        )
        return self.T


def ab1000():
    from diffusers import DDPMScheduler
    s = DDPMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2",
                      prediction_type="epsilon")
    return s.alphas_cumprod.to(DEV, torch.float32)


def build_batch(T, abar, dev, bs, g_cpu=None):
    """One idx/t/noise draw; condition on the clean inpainted latent."""
    idx = torch.randint(0, T["z_true"].shape[0], (bs,), device="cpu", generator=g_cpu)
    t_ids = torch.randint(0, 1000, (bs,), device=dev)
    ab1 = abar[t_ids].view(-1, 1, 1, 1)
    z0_true = T["z_true"][idx].float().to(dev)
    z0_inp = T["z_inp"][idx].float().to(dev)
    m_lat = T["m_lat"][idx].float().to(dev)
    eps = torch.randn_like(z0_true)
    z0_star = m_lat * z0_true + (1 - m_lat) * z0_inp
    z_comp_t = ab1.sqrt() * z0_star + (1 - ab1).sqrt() * eps
    cond = torch.cat([z_comp_t, m_lat, z0_inp], dim=1)
    return dict(cond=cond, eps=eps, z0_true=z0_true, z0_inp=z0_inp, m_lat=m_lat,
                t_ids=t_ids, ab1=ab1)


# ------------------------------------------------------------ teacher train

def teacher_train(args, T, abar, teacher, out_dir):
    ps = trainable_teacher_params(teacher.unet)
    conv_weight = teacher.unet.conv_in.weight
    other_ps = [p for p in ps if p is not conv_weight]
    opt = torch.optim.AdamW([
        {"params": [conv_weight], "weight_decay": 0.0},
        {"params": other_ps, "weight_decay": 1e-2},
    ], lr=args.lr, betas=(0.9, 0.99))
    g = torch.Generator().manual_seed(SEED)
    teacher.train()
    for it in range(1, args.teacher_iters + 1):
        B = build_batch(T, abar, DEV, args.batch, g_cpu=g)
        with torch.autocast("cuda", torch.bfloat16):
            eps = teacher(B["cond"], B["t_ids"]).float()
            err = (eps - B["eps"]).square()
            weight = 1.0 + 10.0 * B["m_lat"]
            loss_eps = (weight * err).mean()

            # Direct crack-latent supervision at moderate noise levels avoids
            # asking epsilon MSE alone to preserve fine structure in x0.
            z0_star = B["m_lat"] * B["z0_true"] + (1 - B["m_lat"]) * B["z0_inp"]
            z0_pred = (B["cond"][:, :4] - (1 - B["ab1"]).sqrt() * eps) / B["ab1"].sqrt()
            valid_x0 = (B["t_ids"] <= args.x0_t_max).float().view(-1, 1, 1, 1)
            x0_weight = valid_x0 * B["m_lat"]
            x0_err = F.smooth_l1_loss(z0_pred, z0_star, beta=args.x0_huber, reduction="none")
            loss_x0 = (x0_weight * x0_err).sum() / (
                x0_weight.sum() * x0_err.shape[1]
            ).clamp_min(1.0)
            loss = loss_eps + args.x0_hole_weight * loss_x0
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step()
        if it % 100 == 0 or it == 1:
            print(f"[teacher] it {it}/{args.teacher_iters} eps {loss_eps.item():.4f} "
                  f"x0_hole {loss_x0.item():.4f} total {loss.item():.4f} |gn| {gn:.2f}", flush=True)
    torch.save(dict(unet_state=teacher.state_dict(), x0_clip=teacher.x0_clip,
                    args=vars(args), kind="inpaint_teacher_lora",
                    cond=args.cond_version),
               out_dir / "ckpt_inpaint_teacher.pt")
    return teacher


# ---------------------------------------------------------------- sampling

def ts_grid(steps, dev):
    """Leading DDIM grid; avoids the t=999 x0 singularity in the teacher sampler."""
    from diffusers import DDIMScheduler
    s = DDIMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2",
                      prediction_type="epsilon", clip_sample=False,
                      timestep_spacing="leading")
    s.set_timesteps(steps, device=dev)
    return [int(t) for t in s.timesteps]


def ts_grid_teacher(steps, dev):
    return ts_grid(steps, dev)


def ts_grid_student(steps, dev):
    return ts_grid(steps, dev)


@torch.no_grad()
def sample_inpaint(model, z_inp0, m_lat, abar, ts, seed=SEED + 999):
    """Projected deterministic DDIM; returns x0 blended outside the hole."""
    B = z_inp0.shape[0]
    gen = torch.Generator(device=DEV).manual_seed(seed)
    z = torch.randn((B, 4, 32, 32), generator=gen, device=DEV)
    x0_clip = getattr(model, "x0_clip", None)
    for i, t in enumerate(ts):
        tb = torch.full((B,), int(t), device=DEV, dtype=torch.long)
        ab = abar[t].view(1, 1, 1, 1)
        with torch.autocast("cuda", torch.bfloat16):
            eps = model(torch.cat([z, m_lat, z_inp0], dim=1), tb)
        z0 = (z - (1 - ab).sqrt() * eps.float()) / ab.sqrt()
        if x0_clip is not None:
            z0 = z0.clamp(-float(x0_clip), float(x0_clip))
        z0 = m_lat * z0 + (1 - m_lat) * z_inp0
        # Follow the configured inference grid (which can be sparse), then
        # finish at the clean endpoint alpha=1.
        abp = (abar[int(ts[i + 1])].view(1, 1, 1, 1)
               if i + 1 < len(ts) else torch.ones_like(ab))
        eps_projected = (z - ab.sqrt() * z0) / (1 - ab).sqrt()
        z = abp.sqrt() * z0 + (1 - abp).sqrt() * eps_projected
    return z0


@torch.no_grad()
def decode_basis(vae, z, scaling, chunk=16):
    imgs = []
    for i in range(0, z.shape[0], chunk):
        with torch.autocast("cuda", torch.bfloat16):
            im = (vae.decode(z[i:i + chunk] / scaling).sample + 1) / 2
        imgs.append(im.clamp(0, 1).float().cpu())
    return torch.cat(imgs)


@torch.no_grad()
def build_eval_bg_latents(vae, scaling, n, dev):
    """Pristine bg latents + uint8 images from the background pool manifest."""
    bg = pd.read_csv("data/manifests/background_manifest.csv")
    fps = bg["filepath"].tolist()
    n_bg_imgs = []
    for i in range(n):
        fp = fps[i % len(fps)]
        img = Image.open(fp).convert("RGB")
        s = min(img.size)
        img = img.crop(((img.width - s) // 2, (img.height - s) // 2,
                        (img.width + s) // 2, (img.height + s) // 2)).resize((256, 256), Image.BILINEAR)
        n_bg_imgs.append(np.asarray(img, np.uint8))
    imgs = torch.from_numpy(np.stack(n_bg_imgs)).permute(0, 3, 1, 2).contiguous()  # CHW
    x = imgs.float() / 127.5 - 1.0
    z = []
    for i in range(0, x.shape[0], 16):
        with torch.autocast("cuda", torch.bfloat16):
            zb = vae.encode(x[i:i + 16].to(dev)).latents
        z.append(zb.float().cpu())
    z = (torch.cat(z) * scaling).to(torch.float16)
    return z, imgs


def build_eval_holes(n):
    masks = np.load("experiments/EXP_005_mask_synthesis/synthetic_masks_fp16.npy").astype(np.float32)
    idx = np.random.RandomState(SEED + 5).choice(len(masks), min(n, len(masks)), replace=False)
    hs = [make_hole(masks[k], dilate_px=6, feather=4.0) for k in idx]
    ml = F.interpolate(torch.from_numpy(np.stack(hs))[:, None], size=(32, 32), mode="area")
    return ml.to(torch.float16), hs


# ---------------------------------------------------------------- student

class SinTE(nn.Module):
    def __init__(self, out=128):
        super().__init__()
        self.register_buffer("f", torch.exp(torch.linspace(0, math.log(1000), 16)))
        self.mlp = nn.Sequential(nn.Linear(32, out), nn.SiLU(), nn.Linear(out, out))

    def forward(self, t):
        e = t.float()[:, None] / 1000.0 * self.f[None]
        return self.mlp(torch.cat([e.sin(), e.cos()], dim=-1))


class RRB(nn.Module):
    def __init__(self, cin, cout, tem):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, cin), nn.Conv2d(cin, cout, 3, 1, 1)
        self.n2, self.c2 = nn.GroupNorm(8, cout), nn.Conv2d(cout, cout, 3, 1, 1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        self.t = nn.Linear(tem, cout)

    def forward(self, x, te):
        h = F.silu(self.n1(x))
        h = self.c1(h) + self.t(te)[:, :, None, None]
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class LinAttn(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(8, c)
        self.qk, self.v, self.proj = nn.Conv2d(c, 2 * c, 1), nn.Conv2d(c, c, 1), nn.Conv2d(c, c, 1)
        self.heads = heads

    def forward(self, x):
        b, c, h, w = x.shape
        q, k = self.qk(self.norm(x)).chunk(2, dim=1)
        v = self.v(x)
        q, k, v = [r.view(b, self.heads, c // self.heads, h * w) for r in (q, k, v)]
        s = F.softmax(q.transpose(-2, -1).matmul(k) / (c // self.heads) ** 0.5, dim=-1)
        return x + self.proj(v.matmul(s.transpose(-2, -1)).reshape(b, c, h, w))


class TinyUNet(nn.Module):
    """~1.4M-param student; same 9-ch input contract and eps output as teacher."""

    def __init__(self, w=(32, 64, 96), tem=128):
        super().__init__()
        self.te = SinTE(tem)
        self.cin = nn.Conv2d(9, w[0], 3, 1, 1)
        self.r0 = nn.ModuleList([RRB(w[0], w[0], tem), RRB(w[0], w[0], tem)])
        self.d1 = nn.Conv2d(w[0], w[1], 3, 2, 1)
        self.r1 = nn.ModuleList([RRB(w[1], w[1], tem), RRB(w[1], w[1], tem)])
        self.d2 = nn.Conv2d(w[1], w[2], 3, 2, 1)
        self.r2 = nn.ModuleList([RRB(w[2], w[2], tem)])
        self.mid = nn.ModuleList([RRB(w[2], w[2], tem), LinAttn(w[2]), RRB(w[2], w[2], tem)])
        self.u1 = nn.Conv2d(w[2], w[1], 3, 1, 1)
        self.ru1 = nn.ModuleList([RRB(w[1] * 2, w[1], tem), RRB(w[1], w[1], tem)])
        self.u0 = nn.Conv2d(w[1], w[0], 3, 1, 1)
        self.ru0 = nn.ModuleList([RRB(w[0] * 2, w[0], tem), RRB(w[0], w[0], tem)])
        self.out = nn.Sequential(nn.GroupNorm(8, w[0]), nn.SiLU(), nn.Conv2d(w[0], 4, 3, 1, 1))

    def forward(self, x, t):
        te = self.te(t)
        h0 = self.r0[0](self.cin(x), te)
        h0 = self.r0[1](h0, te)
        h1 = self.r1[0](self.d1(h0), te)
        h1 = self.r1[1](h1, te)
        h2 = self.r2[0](self.d2(h1), te)
        hm = self.mid[0](h2, te)
        hm = self.mid[1](hm)
        hm = self.mid[2](hm, te)
        u1 = self.u1(F.interpolate(hm, scale_factor=2, mode="nearest"))
        ua = self.ru1[0](torch.cat([u1, h1], 1), te)
        ua = self.ru1[1](ua, te)
        u0 = self.u0(F.interpolate(ua, scale_factor=2, mode="nearest"))
        ub = self.ru0[0](torch.cat([u0, h0], 1), te)
        ub = self.ru0[1](ub, te)
        return self.out(ub)


def x0_of(eps_pred, z_t, ab1):
    return (z_t - (1 - ab1).sqrt() * eps_pred) / ab1.sqrt()


class StudentEMA:
    """Flat EMA of student params with cheap swap-in/out for target forwards."""

    def __init__(self, student):
        self.shadow = [p.detach().clone() for p in student.parameters()]

    @torch.no_grad()
    def update(self, student, it):
        mu = min(0.999, (it + 1) / (10.0 + it + 1))
        for s, p in zip(self.shadow, student.parameters()):
            s.mul_(mu).add_(p.detach(), alpha=1 - mu)

    @torch.no_grad()
    def swap_in(self, student):
        self.backup = [p.detach().clone() for p in student.parameters()]
        for s, p in zip(self.shadow, student.parameters()):
            p.copy_(s)

    @torch.no_grad()
    def swap_out(self, student):
        for b, p in zip(self.backup, student.parameters()):
            p.copy_(b)


@torch.no_grad()
def model_eps(mdl, cond, t_ids):
    with torch.autocast("cuda", torch.bfloat16):
        return mdl(cond, t_ids).float()


def model_eps_train(mdl, cond, t_ids):
    """Grad-enabled forward (for student updates)."""
    with torch.autocast("cuda", torch.bfloat16):
        return mdl(cond, t_ids).float()


def distill(args, teacher, abar, out_dir, T):
    student = TinyUNet().to(DEV)
    n_p = sum(p.numel() for p in student.parameters())
    print(f"[student] {n_p/1e6:.3f}M params", flush=True)
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr_d, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, args.distill_iters - args.warm_iters), eta_min=2e-5)
    teacher.eval()
    g = torch.Generator().manual_seed(SEED)
    # ---- phase A: eps-space warm distill
    for it in range(1, args.warm_iters + 1):
        B = build_batch(T, abar, DEV, args.batch, g_cpu=g)
        with torch.no_grad():
            teps = model_eps(teacher, B["cond"], B["t_ids"])
        seps = model_eps_train(student, B["cond"], B["t_ids"])
        loss = F.mse_loss(seps, teps)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        if it % 100 == 0:
            print(f"[student A] {it} eps-mse {loss.item():.4f}", flush=True)
    # ---- phase B: x0-domain LCD consistency with EMA target
    ema = StudentEMA(student)
    ts_anchor = ts_grid_student(args.n_anchor, DEV)
    for it in range(1, args.distill_iters - args.warm_iters + 1):
        B = build_batch(T, abar, DEV, args.batch, g_cpu=g)
        j = int(torch.randint(0, args.n_anchor - 1, (1,)).item())
        t1, t2 = int(ts_anchor[j]), int(ts_anchor[j + 1])
        ab1, ab2 = abar[t1].view(1, 1, 1, 1), abar[t2].view(1, 1, 1, 1)
        tb1 = torch.full((B["cond"].shape[0],), t1, device=DEV, dtype=torch.long)
        tb2 = torch.full((B["cond"].shape[0],), t2, device=DEV, dtype=torch.long)
        z0_star = B["m_lat"] * B["z0_true"] + (1 - B["m_lat"]) * B["z0_inp"]
        zcomp1 = ab1.sqrt() * z0_star + (1 - ab1).sqrt() * B["eps"]
        cond1 = torch.cat([zcomp1, B["m_lat"], B["z0_inp"]], dim=1)
        with torch.no_grad():
            teps1 = model_eps(teacher, cond1, tb1)
            z0_t = x0_of(teps1, cond1[:, :4], ab1)
            if getattr(teacher, "x0_clip", None) is not None:
                z0_t = z0_t.clamp(-teacher.x0_clip, teacher.x0_clip)
            z0_t = B["m_lat"] * z0_t + (1 - B["m_lat"]) * B["z0_inp"]
            zhat2 = ab2.sqrt() * z0_t + (1 - ab2).sqrt() * B["eps"]
            cond2 = torch.cat([zhat2, B["m_lat"], B["z0_inp"]], dim=1)
            ema.swap_in(student)
            seps2 = model_eps(student, cond2, tb2)
            ema.swap_out(student)
            x0_e = x0_of(seps2, cond2[:, :4], ab2)
        seps1 = model_eps_train(student, cond1, tb1)
        x0_s = x0_of(seps1, cond1[:, :4], ab1)
        loss = F.smooth_l1_loss(x0_s, x0_e, beta=args.huber_d)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        sched.step()
        ema.update(student, it)
        if it % 200 == 0:
            print(f"[student B] {it}/{args.distill_iters - args.warm_iters} "
                  f"huber {loss.item():.5f} t1 {t1} t2 {t2}", flush=True)
    torch.save(dict(student_state=student.state_dict(), ema_shadow=ema.shadow,
                    args=vars(args), kind="fewstep_lcd"), out_dir / "ckpt_fewstep.pt")
    return student, ema


def draw_batch(args, abar):  # thin helper retained for external use
    return build_batch(_T_GLOBAL, abar, DEV, args.batch, g_cpu=_G_GLOBAL)


# ---------------------------------------------------------------- evaluate

def save_grid(rows, fp):
    """rows: list of (N,3,256,256) float [0,1] tensors -> grid png via PIL."""
    rimg = []
    for r in rows:
        r = (r.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        rimg.append(r.transpose(0, 2, 3, 1))  # (N,256,256,3)
    N = rimg[0].shape[0]
    pad = np.full((256, 2, 3), 128, np.uint8)
    gimg = []
    for n in range(N):
        row = []
        for ri in range(len(rimg)):
            row.append(rimg[ri][n])
            row.append(pad)
        gimg.append(np.concatenate(row[:2 * len(rimg) - 1], axis=1))
        gimg.append(np.full((2, gimg[-1].shape[1], 3), 128, np.uint8))
    Image.fromarray(np.concatenate(gimg[:-1], axis=0)).save(fp)


def crop_masked_tile(img_u8, mask01, out=128, margin=24):
    """Square crop centered on a mask; img is HWC uint8, mask is HW float/bool."""
    m = np.asarray(mask01) > 0.2
    ys, xs = np.where(m)
    h, w = m.shape
    if len(xs):
        cx, cy = int(np.median(xs)), int(np.median(ys))
        span = max(int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
        side = min(max(span + 2 * margin, 64), h, w)
    else:
        side = min(h, w)
        cx, cy = w // 2, h // 2
    x0 = min(max(cx - side // 2, 0), w - side)
    y0 = min(max(cy - side // 2, 0), h - side)
    tile = Image.fromarray(img_u8[y0:y0 + side, x0:x0 + side]).resize(
        (out, out), Image.Resampling.LANCZOS)
    return np.asarray(tile, np.uint8)


def crack_contrast(img_u8, mask01):
    """Signed luminance contrast: surrounding ring minus labeled crack area."""
    from scipy.ndimage import binary_dilation
    m = np.asarray(mask01) > 0.5
    ring = binary_dilation(m, iterations=5) & ~m
    if not m.any() or not ring.any():
        return float("nan")
    lum = np.asarray(img_u8, np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    return float(lum[ring].mean() - lum[m].mean())


def otsu_mask_iou(img_u8, mask01):
    from skimage.filters import threshold_otsu
    from scipy.ndimage import binary_dilation
    gt = np.asarray(mask01) > 0.5
    gray = np.asarray(Image.fromarray(img_u8).convert("L"))
    pred = gray <= threshold_otsu(gray)
    # Score crack segmentation in a local ROI to avoid the full pavement field
    # dominating the intersection-over-union.
    roi = binary_dilation(gt, iterations=24)
    pred, gt = pred & roi, gt & roi
    union = np.logical_or(pred, gt).sum()
    return float(np.logical_and(pred, gt).sum() / max(1, union))


def build_real_crack_reference(pos_rows, real_pos_256):
    tiles, contrasts = [], []
    for (_, row), im in zip(pos_rows.iterrows(), real_pos_256):
        img_u8 = im.permute(1, 2, 0).contiguous().numpy()
        mask = pseudo_mask_from_img(row["filepath"])
        tiles.append(torch.from_numpy(crop_masked_tile(img_u8, mask).copy()).permute(2, 0, 1))
        contrasts.append(crack_contrast(img_u8, mask))
    return torch.stack(tiles), np.asarray(contrasts, np.float32)


@torch.no_grad()
def evaluate_model(tag, model, abar, vae, scaling, bg_latents, bg_imgs, holes_list,
                   real_pos_128, real_neg_128, real_crack_128, real_crack_contrast,
                   hard_mask_thr, out_dir, ts_list, n, kid_src):
    """Generate n synth -> feathered pixel composition -> KID/FID @128, latency."""
    imgs01 = []
    for i in range(0, n, 16):
        k = min(16, n - i)
        zinp = bg_latents[i:i + k].to(DEV).float()
        ml_cpu = torch.stack([torch.from_numpy(h) for h in holes_list[i:i + k]])[:, None].float()
        ml = ml_cpu.to(DEV)
        ml32_soft = F.interpolate(ml, size=(32, 32), mode="area")
        ml32 = (ml32_soft > hard_mask_thr).float()
        z0 = sample_inpaint(model, zinp, ml32, abar, ts_list, seed=SEED + 999 + i)
        im_hat = decode_basis(vae, z0, scaling)
        bg01 = bg_imgs[i:i + k].float() / 255.0
        # Eq (3): feathered pixel-space background preservation outside fracture mask
        im_syn = (ml_cpu * im_hat + (1.0 - ml_cpu) * bg01).clamp(0, 1)
        imgs01.append(im_syn)
        del zinp, ml, ml32_soft, ml32, z0
    gc_cuda()
    imgs01 = torch.cat(imgs01)[:n]
    gen_uint8 = (imgs01 * 255).round().to(torch.uint8)
    gen_128 = (_HELP["04b"].downsample_128(imgs01) * 255).round().to(torch.uint8)
    res = {"n_generated": int(n)}
    kd128 = kid_src(gen_128, real_pos_128, DEV, min(100, n), min(50, max(1, n // 4)))
    res["pos_KID_mean_128"] = kd128["KID_mean"]
    res["pos_KID_std_128"] = kd128["KID_std"]
    res["pos_FID_128"] = kd128["FID"]
    if real_neg_128 is not None:
        nd = kid_src(gen_128, real_neg_128, DEV, min(100, n), min(50, max(1, n // 4)))
        res["bg_family_KID_128"] = nd["KID_mean"]
    gen_crack_tiles, gen_contrast, mask_ious = [], [], []
    for i, h in enumerate(holes_list[:n]):
        image_u8 = gen_uint8[i].permute(1, 2, 0).contiguous().numpy()
        gen_crack_tiles.append(torch.from_numpy(crop_masked_tile(image_u8, h)).permute(2, 0, 1))
        gen_contrast.append(crack_contrast(image_u8, h))
        mask_ious.append(otsu_mask_iou(image_u8, h))
    gen_crack_128 = torch.stack(gen_crack_tiles)
    ck = kid_src(gen_crack_128, real_crack_128, DEV,
                 min(100, n), min(50, max(1, n // 4)))
    res["crack_crop_KID_mean_128"] = ck["KID_mean"]
    res["crack_crop_KID_std_128"] = ck["KID_std"]
    res["crack_contrast_real_median"] = float(np.nanmedian(real_crack_contrast))
    res["crack_contrast_generated_median"] = float(np.nanmedian(gen_contrast))
    real_c = float(np.nanmedian(real_crack_contrast))
    gen_c = float(np.nanmedian(gen_contrast))
    res["crack_contrast_retention"] = gen_c / real_c if abs(real_c) > 1e-6 else None
    res["mask_otsu_iou_median"] = float(np.nanmedian(mask_ious))
    gc_cuda()
    lat = latency_pipe(model, vae, scaling, abar, ts_list, holes_list, bg_latents,
                       hard_mask_thr=hard_mask_thr)
    res.update(lat)
    save_grid([imgs01[:8]], out_dir / f"samples_{tag}.png")
    return res, gen_uint8


@torch.no_grad()
def latency_pipe(model, vae, scaling, abar, ts_list, holes_list, bg_latents,
                 hard_mask_thr=0.5, warmup=3, iters=10, batch=16):
    ml = torch.stack([torch.from_numpy(h) for h in holes_list[:batch]])[:, None].to(DEV).float()
    ml32_soft = F.interpolate(ml, size=(32, 32), mode="area")
    ml32 = (ml32_soft > hard_mask_thr).float()
    zinp = bg_latents[:batch].to(DEV).float()
    gc_cuda()
    torch.cuda.reset_peak_memory_stats()

    def run():
        z0 = sample_inpaint(model, zinp, ml32, abar, ts_list)
        with torch.autocast("cuda", torch.bfloat16):
            _ = (vae.decode(z0 / scaling).sample + 1) / 2

    for _ in range(warmup):
        run()
    torch.cuda.synchronize()
    lats = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        run()
        e.record()
        torch.cuda.synchronize()
        lats.append(s.elapsed_time(e) / batch)
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    del ml, ml32_soft, ml32, zinp
    gc_cuda()
    return dict(ms_per_img_b16=round(float(np.median(lats)), 3),
                steps=len(ts_list), peak_vram_gb=round(float(peak_gb), 3))


# --------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--teacher_ckpt", default="experiments/EXP_003_latent_tiny_ldm/checkpoints/ckpt_step_015000.pt")
    p.add_argument("--out_teacher_dir", default="experiments/EXP_012_masked_inpaint_teacher_x0conv")
    p.add_argument("--out_student_dir", default="experiments/EXP_013_fewstep_distill_x0conv")
    p.add_argument("--cond_version", default=COND_VERSION,
                   help="checkpoint compatibility tag; use a new value for a new training recipe")
    p.add_argument("--val_csv", default="data/manifests/val_locked_1000_balanced.csv")
    p.add_argument("--scarcity_ccic_csv", default="data/manifests/subset_scarcity_50_pos.csv")
    p.add_argument("--scarcity_c5_csv", default="data/manifests/subset_crack500_scarcity_50.csv")
    p.add_argument("--bg_manifest", default="data/manifests/background_manifest.csv")
    p.add_argument("--skip_teacher", action="store_true")
    p.add_argument("--skip_distill", action="store_true")
    p.add_argument("--run_student", action="store_true",
                   help="run the existing LCD student; teacher quality gate should pass first")
    p.add_argument("--teacher_only", action="store_true",
                   help="train/evaluate the teacher without loading or training a student")
    p.add_argument("--skip_eval", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--teacher_iters", type=int, default=4000)
    p.add_argument("--distill_iters", type=int, default=4200)
    p.add_argument("--warm_iters", type=int, default=300)
    p.add_argument("--n_anchor", type=int, default=32)
    p.add_argument("--n_bg", type=int, default=4)
    p.add_argument("--lora_conv_targets", nargs="+",
                   choices=("conv1", "conv2", "conv_shortcut"),
                   default=("conv1", "conv2", "conv_shortcut"),
                   help="ResNet convolution modules to LoRA-adapt")
    p.add_argument("--geom_aug_prob", type=float, default=0.0,
                   help="per cracked basis, probability of adding one aligned long/thin geometry variant")
    p.add_argument("--geom_aug_scale_long", type=float, default=1.5)
    p.add_argument("--geom_aug_scale_short", type=float, default=0.85)
    p.add_argument("--geom_aug_dilate_px", type=int, default=4,
                   help="hole dilation for the added geometry variants")
    p.add_argument("--latent_mask_thr", type=float, default=0.5,
                   help="area-mask threshold for hard latent target, conditioning, and sampler blend")
    p.add_argument("--x0_hole_weight", type=float, default=0.5,
                   help="weight for direct x0 Huber loss inside hard hole cells")
    p.add_argument("--x0_t_max", type=int, default=700,
                   help="apply direct x0 loss only at timesteps <= this value")
    p.add_argument("--x0_huber", type=float, default=0.1,
                   help="Huber beta for direct x0 hole loss")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lr_d", type=float, default=4e-4)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--huber_d", type=float, default=0.03)
    p.add_argument("--gen_n", type=int, default=256)
    args = p.parse_args()
    if args.teacher_only:
        args.skip_distill = True
        args.run_student = False
    if args.smoke:
        args.teacher_iters, args.distill_iters, args.warm_iters, args.gen_n = 20, 40, 10, 16
        args.batch = 8
        args.out_teacher_dir = args.out_teacher_dir + "_smoke"
        args.out_student_dir = args.out_student_dir + "_smoke"
    if not 0.0 <= args.geom_aug_prob <= 1.0:
        raise ValueError("--geom_aug_prob must be between 0 and 1")
    if args.geom_aug_scale_long <= 0 or args.geom_aug_scale_short <= 0 or args.geom_aug_dilate_px < 0:
        raise ValueError("geometry augmentation scales must be positive and dilation nonnegative")
    abar = ab1000()

    out_t, out_s = Path(args.out_teacher_dir), Path(args.out_student_dir)
    out_t.mkdir(parents=True, exist_ok=True)
    out_s.mkdir(parents=True, exist_ok=True)

    unet, ckpt, vae, latent_size, scaling = _HELP["04b"].build_latent_stack(args.teacher_ckpt, DEV)
    teacher, tot = add_lora(unet, conv_targets=tuple(args.lora_conv_targets))
    teacher = extend_conv_in(teacher)
    n_train = sum(p.numel() for p in trainable_teacher_params(teacher))
    teacher = TeacherAdapter(teacher).to(DEV)
    print(f"[teacher] base {args.teacher_ckpt} | trainable {n_train/1e6:.3f}M", flush=True)

    vae.requires_grad_(False)
    if args.skip_teacher and args.skip_distill:
        torch.set_grad_enabled(False)
    pos = pd.read_csv(args.scarcity_ccic_csv)
    pos = pos[pos["label"] == 1]
    c5 = pd.read_csv(args.scarcity_c5_csv)
    bg = pd.read_csv(args.bg_manifest)
    bg_ccic = bg[bg["source"] == "ccic_negative"]["filepath"].tolist()
    bg_c5 = bg[bg["source"] == "crack500_nocrack"]["filepath"].tolist()
    fac = CompositeFactory(pos, c5, bg_ccic, bg_c5, vae, scaling, DEV,
                           n_bg=args.n_bg, geom_aug_prob=args.geom_aug_prob,
                           geom_aug_scale_long=args.geom_aug_scale_long,
                           geom_aug_scale_short=args.geom_aug_scale_short,
                           geom_aug_dilate_px=args.geom_aug_dilate_px)
    if not 0.0 < args.latent_mask_thr < 1.0:
        raise ValueError("--latent_mask_thr must be between 0 and 1")
    if args.x0_hole_weight < 0 or not 0 <= args.x0_t_max < 1000 or args.x0_huber <= 0:
        raise ValueError("invalid direct x0 loss settings")
    T = fac.finalize(hard_mask_thr=args.latent_mask_thr)
    print(f"[mask] hard latent threshold > {args.latent_mask_thr:.3f}; pixel feather retained for final composite",
          flush=True)
    latent_abs = torch.cat([T["z_true"].float().abs().flatten(),
                            T["z_inp"].float().abs().flatten()])
    latent_clip = float(torch.quantile(latent_abs, 0.999).item())
    del latent_abs
    print(f"[latent] x0 clip range +/-{latent_clip:.4f} (99.9th percentile)", flush=True)

    # composite sanity grid: rows = true-scene, input composite, hole mask
    pos_idxs = [i for i, rec in enumerate(fac.recs) if np.any(rec["M"] > 0)]
    if pos_idxs:
        pick = np.linspace(0, len(pos_idxs) - 1, min(8, len(pos_idxs)), dtype=int)
        idxs = [pos_idxs[i] for i in pick]
    else:
        idxs = list(range(min(8, len(fac.recs))))
    mrow = torch.stack([T["m_px"][i] for i in idxs])
    rows = [[rec01(fac.recs[i]["I_true"]), rec01(fac.recs[i]["I_inp"])] for i in idxs]
    save_grid([torch.stack([r[0] for r in rows]), torch.stack([r[1] for r in rows]),
               mrow.expand(-1, 3, -1, -1).float()], out_t / "composite_grid.png")
    aug_idxs = [i for i, rec in enumerate(fac.recs)
                if rec.get("geom_aug") and np.any(rec["M"] > 0)]
    if aug_idxs:
        picks = np.linspace(0, len(aug_idxs) - 1, min(8, len(aug_idxs)), dtype=int)
        aug_sample = [aug_idxs[i] for i in picks]
        base_sample = []
        for i in aug_sample:
            rec = fac.recs[i]
            base_i = next(j for j, other in enumerate(fac.recs)
                          if other["basis_id"] == rec["basis_id"]
                          and other.get("flip") == rec.get("flip")
                          and not other.get("geom_aug")
                          and np.any(other["M"] > 0))
            base_sample.append(base_i)
        aug_m = torch.stack([T["m_px"][i] for i in aug_sample])
        base_m = torch.stack([T["m_px"][i] for i in base_sample])
        save_grid([torch.stack([rec01(fac.recs[i]["I_true"]) for i in base_sample]),
                   torch.stack([rec01(fac.recs[i]["I_true"]) for i in aug_sample]),
                   torch.stack([rec01(fac.recs[i]["I_inp"]) for i in aug_sample]),
                   base_m.expand(-1, 3, -1, -1).float(),
                   aug_m.expand(-1, 3, -1, -1).float()],
                  out_t / "geometry_aug_grid.png")

    ck_tp = out_t / "ckpt_inpaint_teacher.pt"
    if ck_tp.exists():
        teacher_ck = torch.load(ck_tp, map_location=DEV, weights_only=False)
        if teacher_ck.get("cond") != args.cond_version:
            raise RuntimeError(
                f"{ck_tp} has cond={teacher_ck.get('cond')!r}, expected {args.cond_version!r}; "
                "choose a fresh --out_teacher_dir or train a new teacher"
            )
        teacher.load_state_dict(teacher_ck["unet_state"])
        teacher.x0_clip = float(teacher_ck.get("x0_clip", latent_clip))
        print("[teacher] resumed from existing ckpt", flush=True)
    elif args.skip_teacher:
        raise FileNotFoundError(f"--skip_teacher set but checkpoint not found: {ck_tp}")
    else:
        teacher.x0_clip = latent_clip
        teacher_train(args, T, abar, teacher, out_t)
    teacher.eval()

    student = ema_obj = None
    ck_st = out_s / "ckpt_fewstep.pt"
    if args.run_student:
        if not args.skip_distill:
            student, ema_obj = distill(args, teacher, abar, out_s, T)
        elif ck_st.exists():
            ck = torch.load(ck_st, map_location="cpu", weights_only=False)
            student = TinyUNet().to(DEV)
            student.load_state_dict(ck["student_state"])
            ema_obj = StudentEMA(student)
            ema_obj.shadow = [s.to(DEV) for s in ck["ema_shadow"]]
            print("[student] resumed existing ckpt (skip distill)", flush=True)
        else:
            raise FileNotFoundError(f"--skip_distill set but student checkpoint not found: {ck_st}")
    if student is not None:
        student.eval()

    if args.skip_eval:
        print("[11] done (train-only)")
        return

    val = pd.read_csv(args.val_csv)
    real_pos_256 = _HELP["04b"].load_real_256(val[val["label"] == 1], "cpu")
    real_neg_256 = _HELP["04b"].load_real_256(val[val["label"] == 0], "cpu")
    real_pos_rows = val[val["label"] == 1].reset_index(drop=True)
    real_crack_128, real_crack_contrast = build_real_crack_reference(real_pos_rows, real_pos_256)
    real_pos_128 = (_HELP["04b"].downsample_128(real_pos_256.float() / 255.0) * 255).round().to(torch.uint8)
    real_neg_128 = (_HELP["04b"].downsample_128(real_neg_256.float() / 255.0) * 255).round().to(torch.uint8)
    kid_src = _HELP["04"].kid_fid

    bg_latents, bg_imgs = build_eval_bg_latents(vae, scaling, args.gen_n, DEV)
    holes512, hs_px = build_eval_holes(args.gen_n)
    holes_list = hs_px

    vae.requires_grad_(False)
    print("[eval] teacher ddim-20", flush=True)
    res_t, gen_t = evaluate_model("teacher20", teacher, abar, vae, scaling, bg_latents, bg_imgs,
                                  holes_list, real_pos_128, real_neg_128,
                                  real_crack_128, real_crack_contrast, args.latent_mask_thr, out_t,
                                  ts_grid_teacher(20, DEV), args.gen_n, kid_src)
    rows = [bg_imgs[:8].float() / 255.0,
            torch.stack([torch.from_numpy(h) for h in holes_list[:8]])[:, None].expand(-1, 3, -1, -1).float(),
            gen_t[:8].float() / 255.0]
    save_grid(rows, out_t / "teacher_inpaint_grid.png")
    del gen_t
    teacher.cpu()
    gc_cuda()
    res_t["backbone"] = ("latent UNet2DModel + LoRA r16 a32 (attn+"
                         f"ResNet {','.join(args.lora_conv_targets)}) + trainable conv_in")
    res_t["x0_clip"] = teacher.x0_clip
    res_t["timestep_spacing"] = "leading"
    res_t["cond_version"] = args.cond_version
    res_t["geom_aug_prob"] = args.geom_aug_prob
    res_t["geom_aug_scale_long"] = args.geom_aug_scale_long
    res_t["geom_aug_scale_short"] = args.geom_aug_scale_short
    res_t["geom_aug_dilate_px"] = args.geom_aug_dilate_px
    res_t["teacher_ckpts"] = str(ck_tp)
    json.dump(res_t, open(out_t / "eval_teacher.json", "w"), indent=2)
    teacher.cpu()
    gc_cuda()

    if student is not None:
        pnames = [n for n, _ in student.named_parameters()]
        ema_state = {k: v.cpu() for k, v in student.state_dict().items()}
        ema_state.update(dict(zip(pnames, [s.cpu() for s in ema_obj.shadow])))
        variants = dict(
            raw=dict(state={k: v.cpu() for k, v in student.state_dict().items()}),
            ema=dict(state=ema_state),
        )
        student.cpu()
        gc_cuda()
        results = {}
        for name, var in variants.items():
            sd = var["state"]
            m = TinyUNet().to(DEV)
            missing, unexpected = m.load_state_dict(sd, strict=True)
            for p_m in m.parameters():
                p_m.requires_grad_(False)
            for k in (1, 2, 4):
                print(f"[eval] student {name} ddim-{k}", flush=True)
                r, _ = evaluate_model(f"student_{name}_d{k}", m, abar, vae, scaling, bg_latents, bg_imgs,
                                      holes_list, real_pos_128, real_neg_128,
                                      real_crack_128, real_crack_contrast, args.latent_mask_thr, out_s,
                                      ts_grid_student(k, DEV), args.gen_n, kid_src)
                r["backbone"] = f"TinyUNet student LCD ({name})"
                r["steps"] = k
                results[f"{name}_{k}"] = r
                gc_cuda()
            m.cpu()
            del m
            gc_cuda()
        json.dump(results, open(out_s / "eval_student.json", "w"), indent=2)

    print("[11] done",
          json.dumps(dict(teacher=res_t, student={f'{n}_{k}': {kk: results[f'{n}_{k}'][kk]
                     for kk in ("pos_KID_mean_128", "pos_FID_128", "ms_per_img_b16")}
                     for n in ("raw", "ema") for k in (1, 2, 4)} if student is not None else {}), indent=1))


def rec01(arr):
    return torch.clamp(torch.from_numpy(arr), 0, 1).permute(2, 0, 1)


if __name__ == "__main__":
    main()

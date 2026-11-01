"""Weeks-3/4 Stage 2, script 11: masked-inpaint LoRA teacher + few-step LCD student.

Teacher: 4x32x32 latent UNet2DModel (EXP-003 arch, base frozen) with LoRA
r=16/alpha=32 on attention to_q/k/v/to_out.0 + ResNet conv_shortcut, plus a
trainable 5-channel-extended conv_in (4+z_mask+4 bg). Trained on scarcity-50
composites: CCIC positives (holes = dilated GT masks, bg pasted from
ccic_negative pool) + CRACK500 pairs (crack500_nocrack pool); pristine hole=0
records teach the outside-hole idempotent case. Input (9ch) =
[z_comp_t (4), M_lat (1), z_bg_t (4)]; z_comp_t and z_bg_t share the same noise
realization eps; target z0* = M_lat*z_true0 + (1-M_lat)*z_inp0.

Inference is the training-consistent DDIM eta=0 loop: one eps_in per image
seeds z_T and z_bg,t at every step so (z_t, z_bg_t) joint statistics match
training; z0 blending pins the outside-hole latent to z_inp0.

Student: TinyUNet (~1.4M) consistency-distilled in x0-domain LCD style:
L = smooth_l1_d(f_theta(z_t1,t1), f_theta^-(zhat_t2,t2)), d from --huber_d,
EMA target f_theta^-, warm Phase A = eps-space distill from frozen teacher.
The consistency anchor chain keeps the same eps across (t1, t2): zhat_t2 and
z_bg,t2 are rebuilt from the teacher's z0 at t1 and z_inp0 recovered from
z_bg,t1, so the pair (zhat_t2, z_bg,t2) reproduces the training-time joint.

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


def add_lora(model, r=16, alpha=32.0):
    n_lin = n_conv = 0
    targets = []
    for name, mod in model.named_modules():
        tail = name.split(".")[-2:]
        if isinstance(mod, nn.Linear) and (tail[-1] in ("to_q", "to_k", "to_v")
                                           or tail == ["to_out", "0"]):
            targets.append((name, mod, "lin"))
        if isinstance(mod, nn.Conv2d) and name.split(".")[-1] == "conv_shortcut":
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
            for p in m.parameters():
                p.requires_grad_(True)
            tot += sum(p.numel() for p in m.parameters())
    print(f"[lora] {n_lin} attention linears + {n_conv} conv_shortcut patched "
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
    for p in ci.parameters():
        p.requires_grad_(False)
    ci.weight[4:].requires_grad_(True)
    unet.conv_in = ci
    return unet


def trainable_teacher_params(unet):
    ps = [unet.conv_in.weight[4:]]
    for m in unet.modules():
        if isinstance(m, (LoRALinear, LoRAConv2d)):
            ps += [p for p in m.parameters() if p.requires_grad]
    return ps


class TeacherAdapter(nn.Module):
    """Uniform call interface: model(cond, t_ids) -> eps tensor. Class-cond
    EXP-003 UNet always receives class_labels=1 (crack)."""

    def __init__(self, unet, label=1):
        super().__init__()
        self.unet = unet
        self.label = label

    def forward(self, cond, t_ids):
        B = cond.shape[0]
        lb = torch.full((B,), self.label, device=cond.device, dtype=torch.long)
        return self.unet(cond, t_ids, class_labels=lb).sample


# ------------------------------------------------------------ data / holes

def make_hole(mask01, dilate_px=6, feather=4.0):
    from skimage.morphology import binary_dilation, disk
    from scipy.ndimage import gaussian_filter
    m = binary_dilation(mask01 > 0.5, disk(dilate_px))
    return gaussian_filter(m.astype(np.float32), feather)


def pseudo_mask_from_img(img_path, size=256, min_frac=0.001):
    """Classical pseudo-GT used across this repo (04 morphology convention):
    otsu(gray < t) + small-component removal."""
    from skimage.filters import threshold_otsu
    from skimage.morphology import binary_opening, disk, label
    g = np.asarray(Image.open(img_path).convert("L").resize((size, size), Image.BILINEAR), np.float32) / 255.0
    m = binary_opening(g < threshold_otsu(g), disk(1))
    lab = label(m)
    if lab.max():
        sizes = np.bincount(lab.ravel())
        m = (sizes >= min_frac * size * size)[lab]
    return m.astype(np.float32)


class CompositeFactory:
    """Deterministic compositional records: per basis -> (n_bg+1) scenes x hflip."""

    def __init__(self, pos, c5, bg_ccic, bg_c5, vae, scaling, device, n_bg=4, seed=SEED):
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
            hole = make_hole(msk)
            bgs = []
            for _ in range(n_bg + 1):
                bp = b["pool"][int(rng.integers(len(b["pool"])))]
                bimg = Image.open(bp).convert("RGB")
                s = min(bimg.size)
                bimg = bimg.crop(((bimg.width - s) // 2, (bimg.height - s) // 2,
                                  (bimg.width + s) // 2, (bimg.height + s) // 2)).resize((256, 256), Image.BILINEAR)
                bgs.append(bimg)
            for fl in (False, True):
                for j, (imj, bgj) in enumerate(zip([img] + bgs[1:], bgs)):
                    im2 = imj.transpose(Image.FLIP_LEFT_RIGHT) if fl else imj
                    bg2 = bgj.transpose(Image.FLIP_LEFT_RIGHT) if fl else bgj
                    h2 = hole[:, ::-1].copy() if fl else hole
                    if j == 0:  # pristine scene: whole content = crack-free bg, hole empty
                        I_inp = np.asarray(bg2).astype(np.float32) / 127.5 - 1.0
                        I_true, M = I_inp, np.zeros((256, 256), np.float32)
                    else:  # paste bg into the dilated-GT hole of the true image
                        I_true = np.asarray(im2).astype(np.float32) / 127.5 - 1.0
                        I_bgpx = np.asarray(bg2).astype(np.float32) / 127.5 - 1.0
                        I_inp = h2[..., None] * I_bgpx + (1 - h2[..., None]) * I_true
                        M = h2
                    recs.append(dict(basis_id=bi, I_true=I_true, I_inp=I_inp, M=M))
        self.recs = recs
        print(f"[composites] {len(basis)} bases x {2 * (n_bg + 1)} scenes = {len(recs)} records", flush=True)

    @torch.no_grad()
    def encode_tensor(self, x_pm1, chunk=8):  # (N,3,256,256) [-1,1] -> (N,4,32,32) fp16 cpu
        z = []
        for i in range(0, x_pm1.shape[0], chunk):
            with torch.autocast("cuda", torch.bfloat16):
                zb = self.vae.encode(x_pm1[i:i + chunk].to(self.device)).latents
            z.append(zb.float().cpu())
        return (torch.cat(z) * self.scaling).to(torch.float16)

    @torch.no_grad()
    def finalize(self):
        xt = torch.stack([torch.from_numpy(r["I_true"]) for r in self.recs]).permute(0, 3, 1, 2).contiguous()
        xi = torch.stack([torch.from_numpy(r["I_inp"]) for r in self.recs]).permute(0, 3, 1, 2).contiguous()
        zt = self.encode_tensor(xt)
        zi = self.encode_tensor(xi)
        del xt, xi
        gc_cuda()
        M = torch.stack([torch.from_numpy(r["M"]) for r in self.recs])[:, None]
        self.T = dict(
            z_true=zt, z_inp=zi,
            m_lat=F.interpolate(M, size=(32, 32), mode="area").to(torch.float16),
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
    """One idx/t/noise draw drives all channels consistently."""
    idx = torch.randint(0, T["z_true"].shape[0], (bs,), device="cpu", generator=g_cpu)
    t_ids = torch.randint(0, 1000, (bs,), device=dev)
    ab1 = abar[t_ids].view(-1, 1, 1, 1)
    z0_true = T["z_true"][idx].float().to(dev)
    z0_inp = T["z_inp"][idx].float().to(dev)
    m_lat = T["m_lat"][idx].float().to(dev)
    eps = torch.randn_like(z0_true)
    z0_star = m_lat * z0_true + (1 - m_lat) * z0_inp
    z_comp_t = ab1.sqrt() * z0_star + (1 - ab1).sqrt() * eps
    z_bg_t = ab1.sqrt() * z0_inp + (1 - ab1).sqrt() * eps
    cond = torch.cat([z_comp_t, m_lat, z_bg_t], dim=1)
    return dict(cond=cond, eps=eps, z0_true=z0_true, z0_inp=z0_inp, m_lat=m_lat,
                t_ids=t_ids, ab1=ab1)


# ------------------------------------------------------------ teacher train

def teacher_train(args, T, abar, teacher, out_dir):
    ps = trainable_teacher_params(teacher.unet)
    opt = torch.optim.AdamW(ps, lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.99))
    g = torch.Generator().manual_seed(SEED)
    teacher.train()
    for it in range(1, args.teacher_iters + 1):
        B = build_batch(T, abar, DEV, args.batch, g_cpu=g)
        with torch.autocast("cuda", torch.bfloat16):
            eps = teacher(B["cond"], B["t_ids"])
            loss = F.mse_loss(eps.float(), B["eps"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step()
        if it % 100 == 0 or it == 1:
            print(f"[teacher] it {it}/{args.teacher_iters} mse {loss.item():.4f} |gn| {gn:.2f}", flush=True)
    torch.save(dict(unet_state=teacher.state_dict(), args=vars(args), kind="inpaint_teacher_lora"),
               out_dir / "ckpt_inpaint_teacher.pt")
    return teacher


# ---------------------------------------------------------------- sampling

def ts_grid_teacher(steps, dev):
    s = _HELP["04b"].make_latent_scheduler("ddim", steps, dev)
    return [int(t) for t in s.timesteps]


def ts_grid_student(steps, dev):
    s = _HELP["04b"].make_latent_scheduler("ddim", steps, dev)
    return [int(t) for t in s.timesteps]


@torch.no_grad()
def sample_inpaint(model, z_inp0, m_lat, abar, ts):
    """Coherent DDIM eta=0 inpainting; returns blended x0 latent (composite)."""
    B = z_inp0.shape[0]
    gen = torch.Generator(device=DEV).manual_seed(SEED + 999)
    eps_in = torch.randn((B, 4, 32, 32), generator=gen, device=DEV)
    z = eps_in
    for t in ts:
        tb = torch.full((B,), int(t), device=DEV, dtype=torch.long)
        ab = abar[t].view(1, 1, 1, 1)
        bg_t = ab.sqrt() * z_inp0 + (1 - ab).sqrt() * eps_in
        with torch.autocast("cuda", torch.bfloat16):
            eps = model(torch.cat([z, m_lat, bg_t], dim=1), tb)
        z0 = (z - (1 - ab).sqrt() * eps.float()) / ab.sqrt()
        z0 = m_lat * z0 + (1 - m_lat) * z_inp0
        tprev = max(0, int(t) - 1)
        abp = abar[tprev].view(1, 1, 1, 1)
        z = abp.sqrt() * z0 + (1 - abp).sqrt() * eps_in
    return z0


@torch.no_grad()
def decode_basis(vae, z, scaling, chunk=16):
    imgs = []
    for i in range(0, z.shape[0], chunk):
        with torch.autocast("cuda", torch.bfloat16):
            im = (vae.decode(z[i:i + chunk] / scaling).sample + 1) / 2
        imgs.append(im.clamp(0, 1).float().cpu())
    return torch.cat(imgs)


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
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.distill_iters, eta_min=2e-5)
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
    ts_anchor = _HELP["04b"].make_latent_scheduler("ddim", args.n_anchor, DEV).timesteps
    for it in range(1, args.distill_iters - args.warm_iters + 1):
        B = build_batch(T, abar, DEV, args.batch, g_cpu=g)
        j = int(torch.randint(0, args.n_anchor - 1, (1,)).item())
        t1, t2 = int(ts_anchor[j]), int(ts_anchor[j + 1])
        ab1, ab2 = abar[t1].view(1, 1, 1, 1), abar[t2].view(1, 1, 1, 1)
        tb1 = torch.full((B["cond"].shape[0],), t1, device=DEV, dtype=torch.long)
        tb2 = torch.full((B["cond"].shape[0],), t2, device=DEV, dtype=torch.long)
        with torch.no_grad():
            teps1 = model_eps(teacher, B["cond"], tb1)
            z0_t = x0_of(teps1, B["cond"][:, :4], B["ab1"])
            zhat2 = ab2.sqrt() * z0_t + (1 - ab2).sqrt() * B["eps"]
            bg2 = ab2.sqrt() * B["z0_inp"] + (1 - ab2).sqrt() * B["eps"]
            cond2 = torch.cat([zhat2, B["m_lat"], bg2], dim=1)
            ema.swap_in(student)
            seps2 = model_eps(student, cond2, tb2)
            ema.swap_out(student)
            x0_e = x0_of(seps2, cond2[:, :4], ab2)
        seps1 = model_eps_train(student, B["cond"], tb1)
        x0_s = x0_of(seps1, B["cond"][:, :4], B["ab1"])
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


@torch.no_grad()
def evaluate_model(tag, model, abar, vae, scaling, bg_latents, holes_list, real_pos_uint8,
                   real_pos_128, real_neg_128, out_dir, ts_list, n, kid_src):
    """Generate n synth -> KID/FID @128 (and @256), latency; returns metrics dict."""
    imgs01 = []
    for i in range(0, n, 16):
        k = min(16, n - i)
        zinp = bg_latents[i:i + k].to(DEV).float()
        ml = torch.stack([torch.from_numpy(h) for h in holes_list[i:i + k]])[:, None].to(DEV).float()
        ml32 = F.interpolate(ml, size=(32, 32), mode="area")
        z0 = sample_inpaint(model, zinp, ml32, abar, ts_list)
        imgs01.append(decode_basis(vae, z0, scaling))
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
    lat = latency_pipe(model, vae, scaling, abar, ts_list, holes_list, bg_latents)
    res.update(lat)
    save_grid([imgs01[:8]], out_dir / f"samples_{tag}.png")
    return res, gen_uint8


@torch.no_grad()
def latency_pipe(model, vae, scaling, abar, ts_list, holes_list, bg_latents,
                 batch=16, warmup=3, iters=20):
    ml32 = F.interpolate(torch.stack([torch.from_numpy(h) for h in holes_list[:batch]])[:, None],
                         size=(32, 32), mode="area").to(DEV).float()
    zinp = bg_latents[:batch].to(DEV).float()
    torch.cuda.reset_peak_memory_stats()

    def run():
        z0 = sample_inpaint(model, zinp, ml32, abar, ts_list, )
        _ = (vae.decode(z0 / scaling).sample + 1) / 2
    for _ in range(warmup):
        run()
    lats = []
    for _ in range(iters):
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record(); run(); e1.record(); torch.cuda.synchronize()
        lats.append(e0.elapsed_time(e1) / batch)
    return dict(ms_per_img_b16=round(float(np.mean(lats)), 3),
                steps=len(ts_list),
                peak_vram_gb=round(torch.cuda.max_memory_allocated() / 1024**3, 3))


# --------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--teacher_ckpt", default="experiments/EXP_003_latent_tiny_ldm/checkpoints/ckpt_step_015000.pt")
    p.add_argument("--out_teacher_dir", default="experiments/EXP_006_masked_inpaint_teacher")
    p.add_argument("--out_student_dir", default="experiments/EXP_007_fewstep_distill")
    p.add_argument("--val_csv", default="data/manifests/val_locked_1000_balanced.csv")
    p.add_argument("--scarcity_ccic_csv", default="data/manifests/subset_scarcity_50_pos.csv")
    p.add_argument("--scarcity_c5_csv", default="data/manifests/subset_crack500_scarcity_50.csv")
    p.add_argument("--bg_manifest", default="data/manifests/background_manifest.csv")
    p.add_argument("--skip_teacher", action="store_true")
    p.add_argument("--skip_distill", action="store_true")
    p.add_argument("--skip_eval", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--teacher_iters", type=int, default=4000)
    p.add_argument("--distill_iters", type=int, default=4200)
    p.add_argument("--warm_iters", type=int, default=300)
    p.add_argument("--n_anchor", type=int, default=32)
    p.add_argument("--n_bg", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lr_d", type=float, default=4e-4)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--huber_d", type=float, default=0.03)
    p.add_argument("--gen_n", type=int, default=256)
    args = p.parse_args()
    if args.smoke:
        args.teacher_iters, args.distill_iters, args.warm_iters, args.gen_n = 20, 40, 10, 16
        args.batch = 8
        args.out_teacher_dir = args.out_teacher_dir + "_smoke"
        args.out_student_dir = args.out_student_dir + "_smoke"
    abar = ab1000()

    out_t, out_s = Path(args.out_teacher_dir), Path(args.out_student_dir)
    out_t.mkdir(parents=True, exist_ok=True)
    out_s.mkdir(parents=True, exist_ok=True)

    unet, ckpt, vae, latent_size, scaling = _HELP["04b"].build_latent_stack(args.teacher_ckpt, DEV)
    teacher, tot = add_lora(unet)
    teacher = extend_conv_in(teacher)
    n_train = sum(p.numel() for p in trainable_teacher_params(teacher))
    teacher = TeacherAdapter(teacher).to(DEV)
    print(f"[teacher] base {args.teacher_ckpt} | trainable {n_train/1e6:.3f}M", flush=True)

    pos = pd.read_csv(args.scarcity_ccic_csv)
    pos = pos[pos["label"] == 1]
    c5 = pd.read_csv(args.scarcity_c5_csv)
    bg = pd.read_csv(args.bg_manifest)
    bg_ccic = bg[bg["source"] == "ccic_negative"]["filepath"].tolist()
    bg_c5 = bg[bg["source"] == "crack500_nocrack"]["filepath"].tolist()
    fac = CompositeFactory(pos, c5, bg_ccic, bg_c5, vae, scaling, DEV, n_bg=args.n_bg)
    T = fac.finalize()

    # composite sanity grid: rows = true-scene, input composite, hole mask
    idxs = list(range(0, len(fac.recs), max(1, len(fac.recs) // 8)))[:8]
    mrow = torch.stack([T["m_px"][i] for i in idxs])
    rows = [[rec01(fac.recs[i]["I_true"]), rec01(fac.recs[i]["I_inp"])] for i in idxs]
    save_grid([torch.stack([r[0] for r in rows]), torch.stack([r[1] for r in rows]),
               mrow.expand(-1, 3, -1, -1).float()], out_t / "composite_grid.png")

    ck_tp = out_t / "ckpt_inpaint_teacher.pt"
    if not args.skip_teacher:
        if ck_tp.exists():
            teacher.load_state_dict(torch.load(ck_tp, map_location=DEV, weights_only=False)["unet_state"])
            print("[teacher] resumed from existing ckpt", flush=True)
        else:
            teacher_train(args, T, abar, teacher, out_t)
    teacher.eval()

    student = ema_obj = None
    ck_st = out_s / "ckpt_fewstep.pt"
    if not args.skip_distill:
        student, ema_obj = distill(args, teacher, abar, out_s, T)
    elif ck_st.exists():
        ck = torch.load(ck_st, map_location="cpu", weights_only=False)
        student = TinyUNet().to(DEV)
        student.load_state_dict(ck["student_state"])
        ema_obj = StudentEMA(student)
        ema_obj.shadow = [s.to(DEV) for s in ck["ema_shadow"]]
        print("[student] resumed existing ckpt (skip distill)", flush=True)
    if student is not None:
        student.eval()

    if args.skip_eval:
        print("[11] done (train-only)")
        return

    val = pd.read_csv(args.val_csv)
    real_pos_256 = _HELP["04b"].load_real_256(val[val["label"] == 1], "cpu")
    real_neg_256 = _HELP["04b"].load_real_256(val[val["label"] == 0], "cpu")
    real_pos_128 = (_HELP["04b"].downsample_128(real_pos_256.float() / 255.0) * 255).round().to(torch.uint8)
    real_neg_128 = (_HELP["04b"].downsample_128(real_neg_256.float() / 255.0) * 255).round().to(torch.uint8)
    kid_src = _HELP["04"].kid_fid

    bg_latents, bg_imgs = build_eval_bg_latents(vae, scaling, args.gen_n, DEV)
    holes512, hs_px = build_eval_holes(args.gen_n)
    holes_list = hs_px

    print("[eval] teacher ddim-20", flush=True)
    res_t, gen_t = evaluate_model("teacher20", teacher, abar, vae, scaling, bg_latents,
                                  holes_list, None, real_pos_128, real_neg_128, out_t,
                                  ts_grid_teacher(20, DEV), args.gen_n, kid_src)
    rows = [bg_imgs[:8].float() / 255.0,
            torch.stack([torch.from_numpy(h) for h in holes_list[:8]])[:, None].expand(-1, 3, -1, -1).float(),
            gen_t[:8].float() / 255.0]
    save_grid(rows, out_t / "teacher_inpaint_grid.png")
    gc_cuda()
    res_t["backbone"] = "latent UNet2DModel + LoRA r16 a32 (attn+conv_shortcut) + trainable conv_in"
    res_t["teacher_ckpts"] = str(ck_tp)
    json.dump(res_t, open(out_t / "eval_teacher.json", "w"), indent=2)

    if student is not None:
        pnames = [n for n, _ in student.named_parameters()]
        variants = dict(raw=dict(state=student.state_dict()), ema=dict(state=None))
        variants["ema"]["state"] = dict(zip(pnames, [s.cpu() for s in ema_obj.shadow]))
        results = {}
        for name, var in variants.items():
            sd = var["state"]
            m = copy.deepcopy(student)
            missing, unexpected = m.load_state_dict(sd, strict=False)
            assert not unexpected or all(u.endswith(".f") for u in unexpected), unexpected
            m.eval()
            for k in (1, 2, 4):
                print(f"[eval] student {name} ddim-{k}", flush=True)
                r, _ = evaluate_model(f"student_{name}_d{k}", m, abar, vae, scaling, bg_latents,
                                      holes_list, None, real_pos_128, real_neg_128, out_s,
                                      ts_grid_student(k, DEV), args.gen_n, kid_src)
                r["backbone"] = f"TinyUNet student LCD ({name})"
                r["steps"] = k
                results[f"{name}_{k}"] = r
        json.dump(results, open(out_s / "eval_student.json", "w"), indent=2)
        gc_cuda()

    print("[11] done",
          json.dumps(dict(teacher=res_t, student={f'{n}_{k}': {kk: results[f'{n}_{k}'][kk]
                     for kk in ("pos_KID_mean_128", "pos_FID_128", "ms_per_img_b16")}
                     for n in ("raw", "ema") for k in (1, 2, 4)} if student else {}), indent=1))


def rec01(arr):
    return torch.clamp(torch.from_numpy(arr), 0, 1).permute(2, 0, 1)


if __name__ == "__main__":
    main()

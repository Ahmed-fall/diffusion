"""Phase 3: large-model baseline -- Stable Diffusion inpainting + LoRA (DefectFill/MAGIC style).

Per (replicate, N): LoRA-fine-tune the SD inpainting UNet on the same N real pairs the
small generator sees, then inpaint cracks into the *same* backgrounds with the *same*
synthetic masks, and write a raw pool in the paper/pools.py format. GPU time and
GPU energy per generated image are measured so ours and SD sit on one Pareto plot.

Runs in a subprocess (python -m paper.sd_baseline ...) so the SD weights never share
a process with the small models and Hugging Face downloads are allowed.

Smoke profile: set ``sd.model: hf-internal-testing/tiny-stable-diffusion-torch`` and
``sd.tiny_inpaint: true``; the tiny text-to-image UNet is rebuilt with a 9-channel
input so every code path runs in seconds without the 2.5 GB download.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .common import ROOT, log, read_json, work_dir


def sd_raw_fp(cfg: dict, pool_def: dict, rep: int, n: int) -> Path:
    bgf = pool_def.get("bg_ccic_frac")
    suf = f"_bgc{int(round(float(bgf) * 100))}" if bgf is not None else ""
    return work_dir(cfg) / "sd" / f"rep{rep}_N{n}" / f"raw_{pool_def['raw_n']}{suf}.npz"


def run_sd(cfg: dict, pool_def: dict, rep: int, n: int) -> Path:
    out = sd_raw_fp(cfg, pool_def, rep, n)
    if out.exists():
        return out
    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "0"
    env["PYTHONUNBUFFERED"] = "1"
    lf = out.parent / "sd.log"
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "paper.sd_baseline", "--config", cfg["_path"], "--rep", str(rep), "--n", str(n),
           "--pool_def", json.dumps(pool_def)]
    log(f"[sd] rep{rep} N{n}: training + generation (log {lf})")
    with open(lf, "a") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=ROOT).returncode
    if rc != 0 or not out.exists():
        raise RuntimeError(f"SD baseline failed for rep{rep} N{n}:\n" + "".join(open(lf).readlines()[-20:]))
    return out


# --------------------------------------------------------------- subprocess
def _load_pipe(sc: dict, device):
    import torch
    from diffusers import StableDiffusionInpaintPipeline, UNet2DConditionModel
    dtype = torch.float16
    if sc.get("tiny_inpaint"):
        from diffusers import StableDiffusionPipeline
        base = StableDiffusionPipeline.from_pretrained(sc["model"], torch_dtype=dtype, safety_checker=None)
        ucfg = dict(base.unet.config)
        ucfg["in_channels"] = 9
        unet = UNet2DConditionModel.from_config(ucfg).to(dtype)
        pipe = StableDiffusionInpaintPipeline(vae=base.vae, text_encoder=base.text_encoder, tokenizer=base.tokenizer,
                                              unet=unet, scheduler=base.scheduler, safety_checker=None,
                                              feature_extractor=None, requires_safety_checker=False)
    else:
        kw = dict(torch_dtype=dtype, safety_checker=None, requires_safety_checker=False)
        try:
            pipe = StableDiffusionInpaintPipeline.from_pretrained(sc["model"], variant="fp16", **kw)
        except Exception:
            pipe = StableDiffusionInpaintPipeline.from_pretrained(sc["model"], **kw)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device)


def _hole(mask01, s11):
    return s11.make_hole(mask01.astype(np.float32), dilate_px=6, feather=4.0)


def main_subprocess(cfg_path: str, rep: int, n: int, pdef: dict):
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from PIL import Image

    from .common import (PowerMeter, amp_dtype, load_config, load_script, make_grad_scaler, manifests_dir,
                         read_manifest_csv, read_mask_256, read_rgb_256, read_square_256, save_npz_atomic, set_seed,
                         write_json)
    from .generator import gen_dir
    from .pools import iou, relabel_from_pixels, sample_bg_indices

    cfg = load_config(cfg_path)
    sc = cfg["sd"]
    out_fp = sd_raw_fp(cfg, pdef, rep, n)
    if out_fp.exists():
        log(f"[sd] rep{rep} N{n}: cached at {out_fp}, skipping")
        return
    dev = "cuda"
    set_seed(1000 + rep)
    pipe = _load_pipe(sc, dev)
    s11 = load_script("11_train_inpaint_and_distill.py", "s11_sd")
    s12 = load_script("12_rejection_gate_and_dsyn.py", "s12_gate")
    res = int(sc.get("res", 512))
    unet, vae = pipe.unet, pipe.vae
    vae.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    unet, n_lora = s11.add_lora(unet, r=int(sc.get("rank", 8)), alpha=float(sc.get("rank", 8)), conv_targets=())
    for m in unet.modules():  # adapters train in fp32 on target device
        if isinstance(m, s11.LoRALinear):
            m.lA.data = m.lA.data.to(device=dev, dtype=torch.float32)
            m.lB.data = m.lB.data.to(device=dev, dtype=torch.float32)
    if hasattr(unet, "enable_gradient_checkpointing"):
        unet.enable_gradient_checkpointing()
    with torch.no_grad():
        ids = pipe.tokenizer([sc["prompt"]], padding="max_length", max_length=pipe.tokenizer.model_max_length,
                             truncation=True, return_tensors="pt").input_ids.to(dev)
        text = pipe.text_encoder(ids)[0]
        neg_ids = pipe.tokenizer([""], padding="max_length", max_length=pipe.tokenizer.model_max_length,
                                 truncation=True, return_tensors="pt").input_ids.to(dev)
        neg_text = pipe.text_encoder(neg_ids)[0]
    sf = float(vae.config.scaling_factor)

    # ---- training data: the run's N real pairs
    tr = read_manifest_csv(manifests_dir(cfg) / f"rep{rep}" / f"train_N{n}.csv")
    imgs = np.stack([read_rgb_256(p) for p in tr["filepath"]])
    holes = np.stack([_hole(read_mask_256(p), s11) for p in tr["mask_filepath"]])
    x = torch.from_numpy(imgs).permute(0, 3, 1, 2).float() / 127.5 - 1
    x = F.interpolate(x, size=(res, res), mode="bilinear", align_corners=False)
    hm = F.interpolate(torch.from_numpy(holes)[:, None], size=(res, res), mode="bilinear", align_corners=False)
    hb = (hm > 0.5).float()
    with torch.no_grad():
        lat, mlat = [], []
        for i in range(len(x)):
            xi, mi = x[i:i + 1].to(dev, torch.float16), hb[i:i + 1].to(dev, torch.float16)
            lat.append(vae.encode(xi).latent_dist.mean * sf)
            mlat.append(vae.encode(xi * (1 - mi)).latent_dist.mean * sf)
        lat, mlat = torch.cat(lat).float(), torch.cat(mlat).float()
    m8 = F.interpolate(hb, size=lat.shape[-2:], mode="nearest").to(dev)
    sched = pipe.scheduler
    pred_type = sched.config.get("prediction_type", "epsilon")
    params = [p for p in unet.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(sc.get("lr", 1e-4)), weight_decay=1e-2)
    steps, bs = int(sc.get("train_steps", 1000)), int(sc.get("batch", 2))
    dt = amp_dtype()
    scaler = make_grad_scaler(dt)
    unet.train()
    t0 = time.perf_counter()
    hist = []
    for it in range(1, steps + 1):
        idx = torch.randint(len(lat), (bs,))
        z, zm, mk = lat[idx], mlat[idx], m8[idx]
        if torch.rand(1).item() < 0.5:
            z, zm, mk = z.flip(3), zm.flip(3), mk.flip(3)
        noise = torch.randn_like(z)
        t = torch.randint(0, sched.config.num_train_timesteps, (bs,), device=dev)
        zt = sched.add_noise(z, noise, t)
        inp = torch.cat([zt, mk, zm], 1)
        with torch.autocast("cuda", dt):
            pred = unet(inp, t, encoder_hidden_states=text.expand(bs, -1, -1)).sample.float()
        target = noise if pred_type == "epsilon" else sched.get_velocity(z, noise, t)
        loss = F.mse_loss(pred, target)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        if it == 1 or it % max(1, steps // 10) == 0:
            hist.append(dict(it=it, loss=float(loss)))
            log(f"[sd] rep{rep} N{n} it {it}/{steps} loss {float(loss):.4f}")
    train_s = time.perf_counter() - t0
    unet.eval()
    for m in unet.modules():  # match the fp16 pipeline at inference
        if isinstance(m, s11.LoRALinear):
            m.lA.data = m.lA.data.to(device=dev, dtype=torch.float16)
            m.lB.data = m.lB.data.to(device=dev, dtype=torch.float16)

    # ---- generation on the run's backgrounds and synthetic masks (same inputs as ours)
    gd = gen_dir(cfg, pdef.get("gen", "ours"), rep, n)
    raw_masks = np.load(gd / "masks.npy").astype(np.float32)
    bg_df = read_manifest_csv(gd / "bg.csv")
    bgs = [read_square_256(p) for p in bg_df["filepath"]]
    rng = np.random.default_rng(int(cfg["pools"].get("seed", 7)) + 1000 * rep + n)
    N = int(pdef["raw_n"])
    all_bi, bg_ccic_actual = sample_bg_indices(bg_df, N, rng, ccic_frac=pdef.get("bg_ccic_frac"))
    gb = int(sc.get("gen_batch", 4))
    keys = {k: [] for k in ("imgs", "mask", "relabel", "soft")}
    lapvar, align = [], []
    g = torch.Generator(dev).manual_seed(rep * 100 + n)
    gpu_s = 0.0
    with PowerMeter() as pm:
        done = 0
        while done < N:
            b = min(gb, N - done)
            mi = rng.integers(len(raw_masks), size=b)
            bi = all_bi[done:done + b]
            hs = [_hole(raw_masks[k] > 0.5, s11) for k in mi]
            bg_pil = [Image.fromarray(bgs[k]).resize((res, res), Image.BILINEAR) for k in bi]
            m_pil = [Image.fromarray(((h > 0.5) * 255).astype(np.uint8)).resize((res, res), Image.NEAREST) for h in hs]
            torch.cuda.synchronize()
            tg = time.perf_counter()
            with torch.no_grad():
                outs = pipe(prompt_embeds=text.expand(b, -1, -1).half(), image=bg_pil, mask_image=m_pil, height=res,
                            width=res, num_inference_steps=int(sc.get("steps", 30)),
                            guidance_scale=float(sc.get("guidance", 4.0)),
                            negative_prompt_embeds=neg_text.expand(b, -1, -1).half()
                            if float(sc.get("guidance", 4.0)) > 1 else None,
                            generator=g).images
            torch.cuda.synchronize()
            gpu_s += time.perf_counter() - tg
            for j in range(b):
                gen = np.asarray(outs[j].convert("RGB").resize((256, 256), Image.BILINEAR), np.uint8)
                h = hs[j][..., None]
                comp = np.clip(np.rint(h * gen + (1 - h) * bgs[bi[j]]), 0, 255).astype(np.uint8)
                thin = (raw_masks[mi[j]] > 0.5).astype(np.uint8)
                rl, soft = relabel_from_pixels(comp, bgs[bi[j]], hs[j])
                keys["imgs"].append(comp); keys["mask"].append(thin); keys["relabel"].append(rl); keys["soft"].append(soft)
                lapvar.append(s12.lapvar_128(s12.crop_square(comp.astype(np.float32) / 255.0, hs[j])))
                align.append(iou(rl, thin))
            done += b
    save_npz_atomic(out_fp, **{k: np.stack(v) for k, v in keys.items()},
                    lapvar=np.array(lapvar, np.float32), align_iou=np.array(align, np.float32),
                    bg_idx=all_bi)
    meta = dict(kind="sd", model=sc["model"], res=res, rank=int(sc.get("rank", 8)), lora_params=int(n_lora),
                train_steps=steps, train_seconds=round(train_s, 1), n=N, steps=int(sc.get("steps", 30)),
                bg_ccic_frac_req=pdef.get("bg_ccic_frac"), bg_ccic_frac_actual=round(bg_ccic_actual, 4),
                gpu_ms_per_img=round(1000 * gpu_s / N, 2), gpu_joules_per_img=round(pm.joules / N, 3) if pm.joules else None,
                align_iou_median=float(np.median(align)), history=hist)
    write_json(out_fp.with_suffix(".json"), meta)
    log(f"[sd] rep{rep} N{n}: {N} images, {meta['gpu_ms_per_img']} GPU-ms/img, {meta['gpu_joules_per_img']} J/img")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--rep", type=int, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--pool_def", required=True)
    a = ap.parse_args()
    main_subprocess(a.config, a.rep, a.n, json.loads(a.pool_def))


if __name__ == "__main__":
    main()

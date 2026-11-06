import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

spec = importlib.util.spec_from_file_location("M11", "scripts/11_train_inpaint_and_distill.py")
M11 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M11)
E04B = M11._HELP["04b"]
DEV = "cuda"

unet, _, vae, _, scaling = E04B.build_latent_stack(
    "experiments/EXP_003_latent_tiny_ldm/checkpoints/ckpt_step_015000.pt", DEV)
teacher, _ = M11.add_lora(unet, conv_targets=("conv_shortcut",))
teacher = M11.extend_conv_in(teacher)
teacher = M11.TeacherAdapter(teacher).to(DEV)
teacher_ck = torch.load(
    "experiments/EXP_006_masked_inpaint_teacher/ckpt_inpaint_teacher.pt",
    map_location=DEV, weights_only=False)
teacher.load_state_dict(teacher_ck["unet_state"])
teacher.x0_clip = teacher_ck.get("x0_clip")
teacher.eval()

abar = M11.ab1000()
ts = M11.ts_grid_teacher(20, DEV)
bg_lat, bg_imgs = M11.build_eval_bg_latents(vae, scaling, 8, DEV)
_, hs = M11.build_eval_holes(8)

zinp = bg_lat[:8].to(DEV).float()
ml = torch.stack([torch.from_numpy(h) for h in hs])[:, None].float().to(DEV)
z0 = M11.sample_inpaint(teacher, zinp, F.interpolate(ml, size=(32, 32), mode="area"), abar, ts)
im_hat = M11.decode_basis(vae, z0, scaling)
bg01 = bg_imgs[:8].float() / 255.0
im_syn = (ml.cpu() * im_hat + (1 - ml.cpu()) * bg01).clamp(0, 1)

d = (z0 - zinp).abs()[:, :4].mean(1)
hole_m = (F.interpolate(ml, size=(32, 32), mode="area")[:, 0] > 0.5).float()
m_h, m_o = hole_m.sum(), (1 - hole_m).sum()
st = dict(dz_hole=round(float((d * hole_m).sum() / m_h), 4),
          dz_out=round(float((d * (1 - hole_m)).sum() / m_o), 4),
          frac_dz_rollout=round(float((d * hole_m).sum() / max(1.0, (d * hole_m > 0).float().sum())), 4))
ch_h = torch.zeros(8, device=DEV)
ch_o = torch.zeros(8, device=DEV)
for i in range(8):
    ch_h[i] = (d[i] * hole_m[i]).sum() / max(1.0, hole_m[i].sum())
    ch_o[i] = (d[i] * (1 - hole_m[i])).sum() / max(1.0, (1 - hole_m[i]).sum())
st["dz_hole_min"] = round(float(ch_h.min()), 4)
st["dz_hole_max"] = round(float(ch_h.max()), 4)
heat = (d - d.amin(dim=(1, 2), keepdim=True)) / (
    1e-6 + (d.amax(dim=(1, 2), keepdim=True) - d.amin(dim=(1, 2), keepdim=True)))
heat = heat[:, None].repeat(1, 3, 1, 1)
heat = F.interpolate(heat, size=(256, 256), mode="nearest")
M11.save_grid([bg01, im_hat, im_syn, heat], Path("records") / "diag_inpaint.png")
json.dump(st, open("records/diag_inpaint_stats.json", "w"), indent=2)
print("[diag]", json.dumps(st))

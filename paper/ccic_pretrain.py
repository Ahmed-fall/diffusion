"""Control: use the CCIC image-level data to pretrain the segmentation encoder.

If the generator's benefit only reflects access to CCIC, an encoder fine-tuned on
CCIC crack/no-crack classification (same images the generator uses: the 1,000-image
base subset plus the 100 scarcity tiles) should give the same gain without any
generator. Saved weights are the full torchvision backbone state_dict.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .common import (CCIC_BASE_SUBSET, CCIC_SCARCITY, CCIC_VAL_LOCKED, amp_dtype, load_config, log,
                     make_grad_scaler, read_manifest_csv, read_rgb_256, set_seed, work_dir, write_json)

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def classifier(model: str) -> nn.Module:
    import torchvision as tv
    if model == "resnet18_unet":
        m = tv.models.resnet18(weights=tv.models.ResNet18_Weights.DEFAULT)
        m.fc = nn.Linear(m.fc.in_features, 2)
    elif model == "mobilenetv3_unet":
        m = tv.models.mobilenet_v3_small(weights=tv.models.MobileNet_V3_Small_Weights.DEFAULT)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 2)
    else:
        raise ValueError(model)
    return m


def load_encoder_into(net: nn.Module, model: str, fp):
    sd = torch.load(fp, map_location="cpu", weights_only=False)["state_dict"]
    src = classifier(model)
    src.load_state_dict(sd)
    if model == "resnet18_unet":
        net.stem[0].load_state_dict(src.conv1.state_dict())
        net.stem[1].load_state_dict(src.bn1.state_dict())
        for a in ("layer1", "layer2", "layer3", "layer4"):
            getattr(net, "e" + a[-1]).load_state_dict(getattr(src, a).state_dict())
    else:
        f = src.features
        net.s0.load_state_dict(f[0].state_dict())
        net.s1.load_state_dict(f[1].state_dict())
        net.s2.load_state_dict(f[2:4].state_dict())
        net.s3.load_state_dict(f[4:9].state_dict())
        net.s4.load_state_dict(f[9:].state_dict())


def train(cfg: dict, model: str) -> dict:
    out = work_dir(cfg) / "ccic_pretrain" / f"{model}.pt"
    if out.exists():
        return torch.load(out, map_location="cpu", weights_only=False)["meta"]
    pc = cfg.get("ccic_pretrain", {})
    set_seed(int(pc.get("seed", 0)))
    dev = "cuda"
    tr = pd.concat([read_manifest_csv(CCIC_BASE_SUBSET), read_manifest_csv(CCIC_SCARCITY)], ignore_index=True)
    tr = tr.drop_duplicates("filepath")
    if pc.get("max_train"):
        tr = tr.sample(n=min(len(tr), int(pc["max_train"])), random_state=0)
    va = read_manifest_csv(CCIC_VAL_LOCKED)
    if pc.get("max_val"):
        va = va.sample(n=min(len(va), int(pc["max_val"])), random_state=0)
    X = torch.from_numpy(np.stack([read_rgb_256(p) for p in tr["filepath"]]))
    Y = torch.tensor(tr["label"].to_numpy(), dtype=torch.long)
    VX = torch.from_numpy(np.stack([read_rgb_256(p) for p in va["filepath"]]))
    VY = torch.tensor(va["label"].to_numpy(), dtype=torch.long)
    net = classifier(model).to(dev)
    epochs, bs = int(pc.get("epochs", 5)), 32
    opt = torch.optim.AdamW(net.parameters(), lr=float(pc.get("lr", 3e-4)), weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * ((len(X) + bs - 1) // bs))
    m, s = MEAN.to(dev), STD.to(dev)
    dt = amp_dtype()
    scaler = make_grad_scaler(dt)
    t0 = time.perf_counter()
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(X))
        for i in range(0, len(X), bs):
            idx = perm[i:i + bs]
            xb = X[idx].to(dev).permute(0, 3, 1, 2).float() / 255.0
            if torch.rand(1).item() < 0.5:
                xb = xb.flip(3)
            with torch.autocast("cuda", dt):
                loss = nn.functional.cross_entropy(net((xb - m) / s).float(), Y[idx].to(dev))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
    net.eval()
    correct = 0
    with torch.no_grad():
        for i in range(0, len(VX), 64):
            xb = VX[i:i + 64].to(dev).permute(0, 3, 1, 2).float() / 255.0
            with torch.autocast("cuda", dt):
                correct += int((net((xb - m) / s).argmax(1).cpu() == VY[i:i + 64]).sum())
    meta = dict(model=model, n_train=len(X), epochs=epochs, val_acc=correct / len(VX),
                seconds=round(time.perf_counter() - t0, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict={k: v.cpu() for k, v in net.state_dict().items()}, meta=meta), out)
    write_json(out.with_suffix(".json"), meta)
    log(f"[ccic] {model}: val acc {meta['val_acc']:.4f} ({meta['seconds']}s)")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    train(load_config(a.config), a.model)


if __name__ == "__main__":
    main()

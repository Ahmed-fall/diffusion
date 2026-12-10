"""Phase 2.3: utility-based sample selection.

Score = Dice between a real-data-trained segmentation model's prediction on the
synthetic image and the synthetic label. Low scores flag pairs whose label does
not match the pixels (a missing, faint or misplaced crack). The 'utility_drop'
selection removes the lowest-scoring fraction; it never looks at test data.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .common import log


@torch.no_grad()
def score_raw_pool(raw_fp: Path, ckpt_fp: Path, out_fp: Path, cfg: dict, label="mask") -> Path:
    out_fp = Path(out_fp)
    if out_fp.exists():
        return out_fp
    from .seg import DEV, build_net, predict
    ck = torch.load(ckpt_fp, map_location="cpu", weights_only=False)
    job = ck["job"]
    net = build_net(job["model"], job.get("encoder", "imagenet"), cfg).to(DEV)
    net.load_state_dict(ck["state"])
    z = np.load(raw_fp)
    X, Y = torch.from_numpy(z["imgs"]), torch.from_numpy(z[label])
    P = predict(net, X)
    pred = (P >= float(ck["thr"])).float()
    Yf = Y.float()
    num = 2 * (pred * Yf).sum((1, 2))
    den = pred.sum((1, 2)) + Yf.sum((1, 2))
    score = torch.where(den > 0, num / den.clamp_min(1.0), torch.ones_like(den)).numpy()
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_fp, score.astype(np.float32))
    log(f"[utility] {Path(raw_fp).parent.name}/{Path(raw_fp).name}: median score {np.median(score):.3f}")
    del net
    torch.cuda.empty_cache()
    return out_fp

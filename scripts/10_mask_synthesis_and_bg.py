"""Weeks 3-4, Part 1 -- physics-guided fracture-mask synthesis + anomaly-free
background sampling (I_bg ~ D_normal). CPU-only, fully seeded.

Outputs into experiments/EXP_005_mask_synthesis/ and data/manifests/:
  * background_manifest.csv      certified crack-free background patches
  * mask_stats.json              real-vs-synthetic mask distribution check
  * mask_gallery.png, bg_gallery.png, composite_gallery.png
  * sample_masks/ (512 synthetic masks .npy for the inpainting trainer)

Mask synthesis ("2nd-order momentum-guided anisotropic stochastic walk with
micro-branching"):
    theta_{k+1} = theta_k + rho (theta_k - theta_{k-1}) + sigma_theta xi_k
                  + kappa (theta_base - theta_k),      xi_k ~ N(0,1)
with stochastic bifurcations (p_branch in [0.02, 0.05]) and an Euclidean
width profile tapering from the fracture core (w in [2,7] px) to the crack
tips (w = 1 px), followed by a soft Gaussian-feathered blending mask
M_sigma = G_sigma * M in [0,1]^{HxW} to prevent boundary seams.
The dominant fracture orientation theta_base is *estimated from the real
CRACK500 masks* (per-mask skeleton PCA angle) -- a data-driven physics prior.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from scipy.ndimage import gaussian_filter, rotate
from skimage.filters import threshold_otsu
from skimage.measure import label as sk_label
from skimage.morphology import opening, disk, skeletonize
from torchvision.utils import save_image
import torch


# ----------------------------------------------------------------- masks ----
def _skeleton_angle(mask_bool: np.ndarray) -> float | None:
    sk = skeletonize(mask_bool)
    ys, xs = np.nonzero(sk)
    if len(xs) < 12:
        return None
    pts = np.stack([xs, ys], axis=1).astype(np.float64)
    pts -= pts.mean(axis=0, keepdims=True)
    cov = (pts.T @ pts) / len(pts)
    w, v = np.linalg.eigh(cov)
    main = v[:, np.argmax(w)]
    return float(np.arctan2(main[1], main[0]) % np.pi)


def estimate_orientation_prior(mask_paths, rng) -> tuple[float, float]:
    angles = []
    for p in mask_paths:
        m = np.asarray(Image.open(p).convert("L")) > 127
        sk = skeletonize(m)
        ys, xs = np.nonzero(sk)
        if len(xs) < 50:  # enough structure for PCA
            continue
        pts = np.stack([xs, ys], axis=1).astype(np.float64)
        pts -= pts.mean(axis=0, keepdims=True)
        cov = (pts.T @ pts) / len(pts)
        w, v = np.linalg.eigh(cov)
        main = v[:, np.argmax(w)]
        angles.append(np.arctan2(main[1], main[0]) % np.pi)
    if len(angles) < 5:
        return np.pi / 2, 1.2
    angles = np.asarray(angles)
    # unwrap near wrap-around (angles mod pi)
    angles = np.where(angles > np.pi / 2, angles - np.pi, angles)
    return float(angles.mean() % np.pi), float(angles.std() + 0.15)


def _walk_strand(h, w, rng, theta_base, sigma_base, max_spawn_depth=1, depth=0,
                 y0=None, x0=None, w_scale=1.0, inward=False):
    """One stochastic fracture strand; returns a list of filament traces
    (each a list of (y, x, u, radius)). Branch children are emitted as
    separate filaments starting at the branch point, so densification
    never draws spurious bridges across jumps."""
    theta_prev = theta_base + rng.normal(0, sigma_base)
    if y0 is None:
        # enter from an edge when the strand runs near-horizontal
        y = float(rng.uniform(0.15, 0.85) * h)
        x = float(0.0 if (theta_base % np.pi) < (np.pi / 3) or ((theta_base % np.pi) > 2 * np.pi / 3)
                  else rng.uniform(0.15, 0.85) * (w - 1))
    else:
        y, x = float(y0), float(x0)
    # inward=True (paper pipeline): orientation is defined mod pi, so a strand that
    # starts on the left edge but points left would leave the image at once and
    # leave an empty mask (~10% of the legacy EXP-005 bank). Turn it around.
    if inward and y0 is None and x == 0.0 and np.cos(theta_prev) < 0:
        theta_prev += np.pi
        theta_base += np.pi
    mu_theta, sigma_theta = 0.3, 0.18   # stable AR(2) momentum + per-step angle noise
    kappa = 0.04                        # weak mean reversion toward theta_base
    mu_step, sigma_step = 3.2, 1.2      # anisotropic axial step (px)
    w_core = float(rng.uniform(4.0, 10.0)) * w_scale
    span = int(rng.uniform(90, 240) * (0.7 ** depth))
    p_branch = float(rng.uniform(0.02, 0.05))
    trace: list = []
    filaments = [trace]
    th_1 = theta_prev
    th_2 = theta_prev
    for k in range(span):
        th_new = th_1 + mu_theta * (th_1 - th_2) + sigma_theta * rng.normal() + kappa * (theta_base - th_1)
        th_2, th_1 = th_1, th_new
        step = rng.normal(mu_step, sigma_step)
        x += step * np.cos(th_1)
        y += step * np.sin(th_1)
        if y < 2 or y > h - 3 or x < 2 or x > w - 3:
            break
        u = k / max(1, span - 1)                      # 0 at core, 1 toward tip
        width = 1.0 + (w_core - 1.0) * (1.0 - u) ** 2  # taper core -> tip
        trace.append((float(y), float(x), u, max(0.9, width / 2.0)))
        if depth < max_spawn_depth and rng.random() < p_branch:
            filaments.extend(_walk_strand(h, w, rng, th_1 + rng.normal(0, np.pi / 5),
                                          max(0.6, sigma_theta), max_spawn_depth,
                                          depth + 1, y0=y, x0=x, w_scale=0.6 * w_scale,
                                          inward=inward))
    return filaments


def _rasterize(trace, h, w):
    m = np.zeros((h, w), dtype=bool)
    yy, xx = np.mgrid[0:h, 0:w]
    for (cy, cx, u, r) in trace:
        r = max(0.9, float(r))
        rad = int(np.ceil(r))
        y0, y1 = max(0, int(cy) - rad), min(h, int(cy) + rad + 1)
        x0, x1 = max(0, int(cx) - rad), min(w, int(cx) + rad + 1)
        d2 = (yy[y0:y1, x0:x1] - cy) ** 2 + (xx[y0:y1, x0:x1] - cx) ** 2
        m[y0:y1, x0:x1] |= d2 <= r * r
    return m


def _densify(trace):
    """Insert intermediate points every <=0.8 px so painted disks overlap into
    one continuous filament (walk steps are ~3 px, radii ~1-5 px)."""
    out = []
    prev = None
    for (cy, cx, u, r) in trace:
        if prev is not None:
            dy, dx = cy - prev[0], cx - prev[1]
            dist = float(np.hypot(dy, dx))
            nseg = max(1, int(np.ceil(dist / 0.8)))
            du = (u - prev[2]) / nseg if nseg else 0.0
            for s in range(1, nseg + 1):
                f = s / nseg
                out.append((prev[0] + dy * f, prev[1] + dx * f, prev[2] + du * f, r))
        else:
            out.append((cy, cx, u, r))
        prev = (cy, cx, u, r)
    return out


def synthesize_mask(h=256, w=256, rng=None, theta_base=np.pi / 2, sigma_base=1.2,
                    feather_sigma=1.2, inward=False):
    rng = rng or np.random.default_rng()
    m = np.zeros((h, w), dtype=bool)
    n_strands = int(rng.poisson(2.2) + 1)
    for _ in range(n_strands):
        tb = theta_base + rng.normal(0, sigma_base)
        for fil in _walk_strand(h, w, rng, tb, sigma_base, inward=inward):
            m |= _rasterize(_densify(fil), h, w)
    m = opening(m, disk(1))          # remove salt noise, keep topology
    lab = sk_label(m)                # drop isolated specks (< ~0.05% area)
    if lab.max():
        sizes = np.bincount(lab.ravel())
        keep = np.zeros(sizes.shape[0], dtype=bool)
        keep[1:] = sizes[1:] >= max(8, int(0.0005 * h * w))
        m = keep[lab]
    m_f = gaussian_filter(m.astype(np.float32), feather_sigma)
    return m_f.astype(np.float32), m        # feathered, binary


def sample_gt_mask(mask_paths, h=256, w=256, rng=None):
    """Ground-truth morphological mask: random CRACK500 GT mask, rotated
    +-12 deg + elastic deformation + feathering."""
    rng = rng or np.random.default_rng()
    p = mask_paths[rng.integers(len(mask_paths))]
    m = Image.open(p).convert("L").resize((256, 256), Image.BILINEAR)
    arr = (np.asarray(m) > 127).astype(np.float32)
    arr = rotate(arr, float(rng.uniform(-12, 12)), reshape=False, order=1, mode="constant")
    if rng.random() < 0.5:
        arr = arr[:, ::-1]
    if rng.random() < 0.5:
        arr = arr[::-1, :]
    # elastic deformation: smooth random displacement field
    fy = gaussian_filter(rng.normal(size=arr.shape).astype(np.float32), 6.0) * 6.0
    fx = gaussian_filter(rng.normal(size=arr.shape).astype(np.float32), 6.0) * 6.0
    yy, xx = np.mgrid[0:arr.shape[0], 0:arr.shape[1]].astype(np.float32)
    src_y = np.clip(yy + fy, 0, arr.shape[0] - 1)
    src_x = np.clip(xx + fx, 0, arr.shape[1] - 1)
    y0 = np.floor(src_y).astype(int); y1 = np.minimum(y0 + 1, arr.shape[0] - 1)
    x0 = np.floor(src_x).astype(int); x1 = np.minimum(x0 + 1, arr.shape[1] - 1)
    wy = src_y - y0; wx = src_x - x0
    out = (arr[y0, x0] * (1 - wy) * (1 - wx) + arr[y1, x0] * wy * (1 - wx)
           + arr[y0, x1] * (1 - wy) * wx + arr[y1, x1] * wy * wx)
    binary = out > 0.45
    feather = gaussian_filter(binary.astype(np.float32), 1.2)
    return feather.astype(np.float32), binary


def mask_stats(mask_list):
    areas, comps = [], []
    for m in mask_list:
        b = m > 0.5
        b = opening(b, disk(1))
        areas.append(float(b.mean()) * 100.0)  # percent for readability
        comps.append(int(sk_label(b).max()))
    return {"n": len(mask_list),
            "area_frac_pct_mean": float(np.mean(areas)) if areas else None,
            "area_frac_pct_std": float(np.std(areas)) if areas else None,
            "components_mean": float(np.mean(comps)) if comps else None,
            "components_std": float(np.std(comps)) if comps else None}


# ----------------------------------------------------------- backgrounds ----
def crack_free_crop(img_path, mask_path, rng, crop=256, tries=12):
    """Certified crack-free 256x256 window: crop with zero mask pixels."""
    img = Image.open(img_path).convert("RGB")
    mk = np.asarray(Image.open(mask_path).convert("L")) if mask_path else None
    iw, ih = img.size
    if iw < crop or ih < crop:
        return None
    for _ in range(tries):
        x0 = rng.integers(0, iw - crop + 1)
        y0 = rng.integers(0, ih - crop + 1)
        if mk is None:
            return img.crop((x0, y0, x0 + crop, y0 + crop)), (int(x0), int(y0))
        win = mk[y0:y0 + crop, x0:x0 + crop]
        if win.size and win.max() == 0:
            return img.crop((x0, y0, x0 + crop, y0 + crop)), (int(x0), int(y0))
    return None


def build_background_pool(scarcity_ccic_csv, crack500_csv, out_csv, n_target=100, seed=42,
                          gallery_dir=None):
    """N anomaly-free background patches: CCIC negatives (certified by label)
    + certified crack-free CRACK500 crops (zero GT-mask windows)."""
    rng = np.random.default_rng(seed)
    rows = []
    ccic = pd.read_csv(scarcity_ccic_csv)
    neg = ccic[ccic["label"] == 0]
    for _, r in neg.iterrows():
        img = Image.open(r["filepath"]).convert("RGB").resize((256, 256), Image.BICUBIC)
        rows.append({"filepath": str(Path(r["filepath"]).resolve()), "source": "ccic_negative",
                     "box_x0": -1, "box_y0": -1, "size": 256, "mask_path": ""})
    c5 = pd.read_csv(crack500_csv)
    for _, r in c5.iterrows():
        got = crack_free_crop(r["filepath"], r["mask_filepath"], rng)
        if got is not None and len(rows) < n_target:
            im, (x0, y0) = got
            tmp = gallery_dir / f"bg_c5_{len(rows):03d}.png"
            im.save(tmp)
            rows.append({"filepath": str(tmp.resolve()), "source": "crack500_nocrack",
                         "box_x0": x0, "box_y0": y0, "size": 256, "mask_path": r["mask_filepath"]})
        if len(rows) >= n_target:
            break
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main ----
def main(args):
    rng = np.random.default_rng(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    c5 = pd.read_csv(args.crack500_csv)
    mask_paths = list(c5["mask_filepath"])
    base, sig = estimate_orientation_prior(mask_paths, rng)
    print(f"orientation prior theta_base={base:.3f} rad (sigma={sig:.3f}) from {len(mask_paths)} GT masks")

    # real GT mask statistics (feathered to comparable half-float space)
    real = []
    for p in mask_paths:
        m = (np.asarray(Image.open(p).convert("L")) > 127).astype(np.float32)
        real.append(m)
    real_stats = mask_stats(real)

    syn_masks, syn_bg = [], []
    for i in range(args.n_masks):
        mf, mb = synthesize_mask(256, 256, rng, base, sig)
        syn_masks.append(mf.astype(np.float16))
        syn_bg.append(mb)
    syn_stats = mask_stats([m.astype(np.float64) for m in syn_masks])

    np.save(out / "synthetic_masks_fp16.npy", np.stack(syn_masks))
    stats = {
        "theta_base_rad": base, "theta_base_sigma": sig, "seed": args.seed,
        "real_masks": real_stats, "synthetic_masks": syn_stats,
        "area_ratio_syn_real": (syn_stats["area_frac_pct_mean"] / real_stats["area_frac_pct_mean"]
                                if real_stats["area_frac_pct_mean"] else None),
        "verdict": ("PASS" if (real_stats["area_frac_pct_mean"] and
                               0.4 <= syn_stats["area_frac_pct_mean"] / max(1e-6, real_stats["area_frac_pct_mean"]) <= 2.0 and
                               0.3 <= syn_stats["components_mean"] / max(1e-6, real_stats["components_mean"]) <= 3.0)
                    else "CHECK"),
    }
    with open(out / "mask_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print("mask stats:", json.dumps(stats, indent=2))

    # background pool
    bg = build_background_pool(args.scarcity_ccic_csv, args.crack500_csv,
                               "data/manifests/background_manifest.csv", n_target=100,
                               seed=args.seed, gallery_dir=out)
    print(f"background pool: {len(bg)} patches "
          f"(ccic_negative={int((bg['source'] == 'ccic_negative').sum())}, "
          f"crack500_nocrack={int((bg['source'] == 'crack500_nocrack').sum())})")

    # galleries
    def to_grid(masks, n=32):
        picks = [masks[rng.integers(len(masks))] for _ in range(n)]
        return torch.stack([torch.from_numpy(np.asarray(m)).float()[None] for m in picks])

    save_image(to_grid(syn_masks), out / "mask_gallery.png", nrow=8)
    bg_imgs = [torch.from_numpy(np.asarray(Image.open(fp).convert("RGB").resize((256, 256))))
               .permute(2, 0, 1).float() / 255.0 for fp in bg["filepath"].head(32)]
    save_image(torch.stack(bg_imgs), out / "bg_gallery.png", nrow=8)

    # composite gallery: bg + GT/synthetic mask transplanted defect (sanity visuals)
    comp = []
    pos_files = list(ccic.sample(frac=1.0, random_state=args.seed).iterrows()) if False else None
    ccic_all = pd.read_csv(args.scarcity_ccic_csv)
    for k in range(16):
        bgp = Image.open(bg["filepath"].iloc[k]).convert("RGB").resize((256, 256))
        if k % 2 == 0:
            mf, _ = sample_gt_mask(mask_paths, rng=np.random.default_rng(args.seed + k))
        else:
            mf, _ = synthesize_mask(256, 256, np.random.default_rng(args.seed + k), base, sig)
        m = torch.from_numpy(mf)[None].float()
        bgt = torch.from_numpy(np.asarray(bgp)).permute(2, 0, 1).float() / 255.0
        # beta-blend: show where the mask will allow defect content
        comp.append((1 - m) * bgt + m * (bgt.mean() * 0.6))  # visually darkens in-place
    save_image(torch.stack(comp), out / "composite_gallery.png", nrow=4)
    print(f"Wrote galleries + {args.n_masks} synthetic masks to {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scarcity_ccic_csv", default="data/manifests/subset_scarcity_50_pos.csv")
    p.add_argument("--crack500_csv", default="data/manifests/subset_crack500_scarcity_50.csv")
    p.add_argument("--out_dir", default="experiments/EXP_005_mask_synthesis")
    p.add_argument("--n_masks", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    main(p.parse_args())

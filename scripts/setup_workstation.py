#!/usr/bin/env python3
"""Zero-transfer git-clone bootstrap & preflight script for diffRes on a remote GPU workstation.

After `git clone <repo>` and installing PyTorch + `pip install -r requirements.txt`, run:
  python scripts/setup_workstation.py                # full bootstrap: datasets, manifests, weights, base ckpts
  python scripts/setup_workstation.py --skip-sd      # skip the ~2.5 GB SD v1.5 inpainting download
  python scripts/setup_workstation.py --skip-train   # download datasets/weights + build manifests only
  python scripts/setup_workstation.py --check-only   # audit environment and assets without changes

Every step is idempotent and resumable: re-running skips anything already present.
"""
from __future__ import annotations

import argparse
import importlib
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CCIC_HF_REPO = "mohammadnajeeb/concrete_crack_images"
CCIC_HF_ZIPS = ("data/train.zip", "data/validation.zip", "data/test.zip")
FPHBN_GDRIVE_ID = "13_vDYl54Mrd34dddX9w4ppAEiuWv4MlD"  # fyangneil/pavement-crack-detection (CRACK500, CFD, CrackTree200, AEL, GAPS384)

REQUIRED_PACKAGES = [
    "torch", "torchvision", "diffusers", "transformers", "accelerate",
    "torchmetrics", "torch_fidelity", "scipy", "skimage", "sklearn",
    "cv2", "yaml", "pandas", "PIL", "imagehash", "tqdm",
]

REQUIRED_ASSETS = [
    ("CRACK500 train images", ROOT / "data/raw/crack500/train/images"),
    ("CRACK500 val images", ROOT / "data/raw/crack500/val/images"),
    ("CRACK500 test images", ROOT / "data/raw/crack500/test/images"),
    ("CCIC Negative images", ROOT / "data/raw/ccic/Negative"),
    ("CCIC Positive images", ROOT / "data/raw/ccic/Positive"),
    ("Pavement crack archives", ROOT / "data/raw/pavement_crack_datasets/pavement crack datasets"),
    ("DeepCrack archive", ROOT / "data/raw/DeepCrack.zip"),
    ("CCIC master manifest", ROOT / "data/manifests/ccic_master_manifest.csv"),
    ("CCIC seed-1000 manifest", ROOT / "data/manifests/subset_seed_1000_balanced.csv"),
    ("CCIC scarcity-50 manifest", ROOT / "data/manifests/subset_scarcity_50_pos.csv"),
    ("CCIC val-locked manifest", ROOT / "data/manifests/val_locked_1000_balanced.csv"),
    ("Base LDM ckpt (EXP-003)", ROOT / "experiments/EXP_003_latent_tiny_ldm/checkpoints/ckpt_step_015000.pt"),
    ("TAESD-Lite CCIC ckpt", ROOT / "experiments/EXP_020_taesd_lite/taesd_lite_ccic.pt"),
]

MANIFEST_FILES = [
    ROOT / "data/manifests/ccic_master_manifest.csv",
    ROOT / "data/manifests/subset_seed_1000_balanced.csv",
    ROOT / "data/manifests/subset_scarcity_50_pos.csv",
    ROOT / "data/manifests/val_locked_1000_balanced.csv",
    ROOT / "data/manifests/subset_crack500_scarcity_50.csv",
    ROOT / "data/manifests/background_manifest.csv",
]


def check_packages() -> list[str]:
    missing = []
    for pkg in REQUIRED_PACKAGES:
        try:
            importlib.import_module(pkg)
        except Exception as e:
            missing.append(f"{pkg} ({e})")
    return missing


def check_gpu() -> tuple[bool, str]:
    try:
        import torch
        if not torch.cuda.is_available():
            return False, "CUDA not available"
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        return True, f"{name} ({vram:.1f} GB VRAM, torch {torch.__version__})"
    except Exception as e:
        return False, str(e)


def unpack_ccic_zips(zip_paths: list[Path], dest_root: Path) -> tuple[int, int]:
    """Extract Negative/*.jpg and Positive/*.jpg from HF CCIC split zips into dest_root/{Negative,Positive}/."""
    neg_dir = dest_root / "Negative"
    pos_dir = dest_root / "Positive"
    neg_dir.mkdir(parents=True, exist_ok=True)
    pos_dir.mkdir(parents=True, exist_ok=True)
    n_neg = n_pos = 0
    for zfp in zip_paths:
        with zipfile.ZipFile(zfp) as z:
            for info in z.infolist():
                if info.is_dir():
                    continue
                parts = Path(info.filename).parts
                name = Path(info.filename).name
                if not name.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                if "Negative" in parts:
                    out = neg_dir / name
                    if not out.exists():
                        with z.open(info) as src, open(out, "wb") as dst:
                            shutil.copyfileobj(src, dst)
                    n_neg += 1
                elif "Positive" in parts:
                    out = pos_dir / name
                    if not out.exists():
                        with z.open(info) as src, open(out, "wb") as dst:
                            shutil.copyfileobj(src, dst)
                    n_pos += 1
    return n_neg, n_pos


def ensure_ccic() -> None:
    ccic_root = ROOT / "data/raw/ccic"
    n_neg = len(list((ccic_root / "Negative").glob("*.jpg"))) if (ccic_root / "Negative").is_dir() else 0
    n_pos = len(list((ccic_root / "Positive").glob("*.jpg"))) if (ccic_root / "Positive").is_dir() else 0
    if n_neg >= 19000 and n_pos >= 19000:
        print(f"[data] CCIC already present ({n_neg} Negative, {n_pos} Positive)")
        return
    os.environ.pop("HF_HUB_OFFLINE", None)
    from huggingface_hub import hf_hub_download
    print(f"[data] Downloading CCIC (~245 MB) from Hugging Face ({CCIC_HF_REPO}) ...")
    zips = [Path(hf_hub_download(repo_id=CCIC_HF_REPO, filename=fn, repo_type="dataset")) for fn in CCIC_HF_ZIPS]
    print(f"[data] Extracting CCIC into {ccic_root} ...")
    unpack_ccic_zips(zips, ccic_root)
    n_neg = len(list((ccic_root / "Negative").glob("*.jpg")))
    n_pos = len(list((ccic_root / "Positive").glob("*.jpg")))
    print(f"[data] CCIC ready: {n_neg} Negative, {n_pos} Positive")


def extract_crack500_from_fphbn(fphbn_dir: Path, crack500_root: Path) -> dict[str, int]:
    """Unpack CRACK500/{train,val,test}crop.zip into crack500_root/{train,val,test}/{images,masks}/."""
    c5_zips = fphbn_dir / "CRACK500"
    counts = {}
    for split in ("train", "val", "test"):
        img_dir = crack500_root / split / "images"
        msk_dir = crack500_root / split / "masks"
        img_dir.mkdir(parents=True, exist_ok=True)
        msk_dir.mkdir(parents=True, exist_ok=True)
        zfp = c5_zips / f"{split}crop.zip"
        if not zfp.exists():
            raise FileNotFoundError(f"Expected {zfp} inside FPHBN archive")
        with zipfile.ZipFile(zfp) as z:
            for info in z.infolist():
                if info.is_dir():
                    continue
                name = Path(info.filename).name
                low = name.lower()
                if low.endswith(".jpg"):
                    out = img_dir / name
                elif low.endswith(".png"):
                    out = msk_dir / name
                else:
                    continue
                if not out.exists():
                    with z.open(info) as src, open(out, "wb") as dst:
                        shutil.copyfileobj(src, dst)
        counts[split] = len(list(img_dir.glob("*.jpg")))
    return counts


def ensure_pavement_and_crack500() -> None:
    pav_base = ROOT / "data/raw/pavement_crack_datasets"
    pav_dir = pav_base / "pavement crack datasets"
    expected = ("CFD/cfd_image.zip", "cracktree200/cracktree200rgb.zip",
                "AEL/img.zip", "GAPS384/croppedimg.zip", "CRACK500/traincrop.zip")
    if not all((pav_dir / rel).exists() for rel in expected):
        import gdown
        from paper.evalsets import safe_extract
        pav_base.mkdir(parents=True, exist_ok=True)
        outer_zip = pav_base / "pavement_crack_datasets.zip"
        if not outer_zip.exists():
            print(f"[data] Downloading FPHBN pavement crack archive (~1.9 GB) from Google Drive ({FPHBN_GDRIVE_ID}) ...")
            out = gdown.download(id=FPHBN_GDRIVE_ID, output=str(outer_zip), quiet=False, resume=True)
            if not out or not outer_zip.exists():
                raise RuntimeError(
                    "gdown failed to download the FPHBN archive (Google Drive quota/rate limit). "
                    f"Download manually from https://drive.google.com/file/d/{FPHBN_GDRIVE_ID}/view "
                    f"to {outer_zip} and re-run setup_workstation.py."
                )
        print(f"[data] Extracting {outer_zip} ...")
        safe_extract(outer_zip, pav_base)
        # Normalize nested folder if the archive unpacked directly into pav_base without the inner folder
        if not pav_dir.exists() and (pav_base / "CRACK500").is_dir():
            pav_dir.mkdir(parents=True, exist_ok=True)
            for item in list(pav_base.iterdir()):
                if item != pav_dir and item != outer_zip:
                    shutil.move(str(item), str(pav_dir / item.name))
        if all((pav_dir / rel).exists() for rel in expected):
            outer_zip.unlink(missing_ok=True)
            print("[data] FPHBN pavement datasets ready (removed outer zip to save disk)")
    else:
        print("[data] FPHBN pavement archives already present")

    c5_root = ROOT / "data/raw/crack500"
    have_c5 = (
        len(list((c5_root / "train/images").glob("*.jpg"))) >= 1896
        and len(list((c5_root / "val/images").glob("*.jpg"))) >= 348
        and len(list((c5_root / "test/images").glob("*.jpg"))) >= 1124
    )
    if have_c5:
        print("[data] CRACK500 already extracted (1896/348/1124)")
    else:
        print(f"[data] Extracting CRACK500 splits into {c5_root} ...")
        counts = extract_crack500_from_fphbn(pav_dir, c5_root)
        print(f"[data] CRACK500 ready: {counts}")


def ensure_deepcrack() -> None:
    dc_zip = ROOT / "data/raw/DeepCrack.zip"
    if dc_zip.exists():
        print(f"[data] DeepCrack already present ({dc_zip.stat().st_size / 1e6:.1f} MB)")
        return
    from paper.evalsets import DEEPCRACK_URL, download_resumable
    print("[data] Downloading DeepCrack (~65 MB) ...")
    download_resumable(DEEPCRACK_URL, dc_zip)


def rewrite_manifests(dry_run: bool = False) -> list[str]:
    """Relocate any stale /home/.../diffRes/ paths in data/manifests/*.csv to this host's ROOT."""
    import pandas as pd
    from paper.common import resolve_repo_path

    notes = []
    for fp in MANIFEST_FILES:
        if not fp.exists():
            continue
        df = pd.read_csv(fp)
        changed = 0
        for col in ("filepath", "mask_filepath", "source_image"):
            if col not in df.columns:
                continue
            orig = df[col].fillna("").astype(str)
            fixed = orig.map(resolve_repo_path)
            diff = int((orig != fixed).sum())
            if diff:
                df[col] = fixed
                changed += diff
        if changed:
            if not dry_run:
                tmp = fp.with_suffix(".csv.tmp")
                df.to_csv(tmp, index=False)
                os.replace(tmp, fp)
            notes.append(f"{fp.name}: {'would update' if dry_run else 'updated'} {changed} path entries")
    return notes


def ensure_manifests() -> None:
    needed = [
        ROOT / "data/manifests/ccic_master_manifest.csv",
        ROOT / "data/manifests/subset_seed_1000_balanced.csv",
        ROOT / "data/manifests/subset_scarcity_50_pos.csv",
        ROOT / "data/manifests/val_locked_1000_balanced.csv",
    ]
    if all(p.exists() for p in needed):
        notes = rewrite_manifests(dry_run=False)
        print("[manifests] Existing manifests ready" + (f" ({'; '.join(notes)})" if notes else ""))
        return
    print("[manifests] Building CCIC & scarcity manifests via scripts/01_prepare_and_audit_data.py (~30s) ...")
    subprocess.run([sys.executable, "scripts/01_prepare_and_audit_data.py"], cwd=ROOT, check=True)


def download_weights(skip_sd: bool) -> list[str]:
    """Pre-populate HF, torchvision, and TorchMetrics caches."""
    os.environ.pop("HF_HUB_OFFLINE", None)
    failures = []

    print("[weights] 1/4 Fetching madebyollin/taesd ...")
    try:
        from diffusers import AutoencoderTiny
        AutoencoderTiny.from_pretrained("madebyollin/taesd")
    except Exception as e:
        failures.append(f"TAESD: {e}")

    print("[weights] 2/4 Fetching torchvision ResNet18 + MobileNetV3-Small weights ...")
    try:
        import torchvision as tv
        tv.models.resnet18(weights=tv.models.ResNet18_Weights.DEFAULT)
        tv.models.mobilenet_v3_small(weights=tv.models.MobileNet_V3_Small_Weights.DEFAULT)
    except Exception as e:
        failures.append(f"torchvision backbones: {e}")

    print("[weights] 3/4 Fetching TorchMetrics Inception weights (KID/FID) ...")
    try:
        from torchmetrics.image import FrechetInceptionDistance
        FrechetInceptionDistance(feature=2048, normalize=False)
    except Exception as e:
        failures.append(f"Inception weights: {e}")

    if skip_sd:
        print("[weights] 4/4 Skipping SD v1.5 inpainting download (--skip-sd)")
    else:
        print("[weights] 4/4 Fetching stable-diffusion-v1-5/stable-diffusion-inpainting (fp16) ...")
        try:
            import torch
            from diffusers import StableDiffusionInpaintPipeline
            kw = dict(torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False)
            try:
                StableDiffusionInpaintPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-inpainting",
                                                               variant="fp16", **kw)
            except Exception:
                StableDiffusionInpaintPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-inpainting", **kw)
        except Exception as e:
            failures.append(f"SD inpainting: {e}")
    return failures


def ensure_base_checkpoints() -> None:
    base_ckpt = ROOT / "experiments/EXP_003_latent_tiny_ldm/checkpoints/ckpt_step_015000.pt"
    if base_ckpt.exists():
        print(f"[ckpt] EXP-003 base LDM already present ({base_ckpt.stat().st_size / 1e6:.1f} MB)")
    else:
        print("[ckpt] Training EXP-003 CCIC base Tiny-LDM (15,000 steps, ~5-7 min on 24 GB GPU) ...")
        subprocess.run([
            sys.executable, "scripts/06_train_latent_tiny_ldm.py",
            "--train_csv", "data/manifests/subset_seed_1000_balanced.csv",
            "--output_dir", "experiments/EXP_003_latent_tiny_ldm",
            "--latent_cache", "data/manifests/taesd_latents_seed_1000_256.pt",
            "--max_steps", "15000", "--save_every", "15000", "--batch_size", "32",
        ], cwd=ROOT, check=True)

    lite_ckpt = ROOT / "experiments/EXP_020_taesd_lite/taesd_lite_ccic.pt"
    if lite_ckpt.exists():
        print(f"[ckpt] CCIC-only TAESD-Lite already present ({lite_ckpt.stat().st_size / 1e6:.1f} MB)")
    else:
        print("[ckpt] Distilling CCIC-only TAESD-Lite decoder (3,000 steps, ~2-3 min on 24 GB GPU) ...")
        subprocess.run([sys.executable, "-m", "paper.taesd_lite_ccic", "--steps", "3000", "--batch", "16"],
                       cwd=ROOT, check=True)


def check_assets() -> tuple[list[str], list[str]]:
    ok, bad = [], []
    for label, p in REQUIRED_ASSETS:
        if p.exists():
            ok.append(f"OK   {label}: {p.relative_to(ROOT)}")
        else:
            bad.append(f"MISS {label}: {p.relative_to(ROOT)}")
    pav = ROOT / "data/raw/pavement_crack_datasets/pavement crack datasets"
    for rel in ("CFD/cfd_image.zip", "CFD/cfd_gt.zip", "cracktree200/cracktree200rgb.zip",
                "cracktree200/cracktree200_gt.zip", "AEL/img.zip", "AEL/gt.zip",
                "GAPS384/croppedimg.zip", "GAPS384/croppedgt.zip"):
        if not (pav / rel).exists():
            bad.append(f"MISS archive: {rel}")
    return ok, bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-sd", action="store_true", help="Do not download the ~2.5 GB SD v1.5 inpainting weights")
    ap.add_argument("--skip-train", action="store_true", help="Skip training EXP-003 base LDM and TAESD-Lite CCIC")
    ap.add_argument("--check-only", action="store_true", help="Audit environment and assets without downloading or modifying")
    a = ap.parse_args()

    print(f"=== diffRes workstation setup (ROOT={ROOT}) ===")
    gpu_ok, gpu_info = check_gpu()
    print(f"GPU: {'OK' if gpu_ok else 'FAIL'} -- {gpu_info}")

    missing_pkgs = check_packages()
    if missing_pkgs:
        print("MISSING PACKAGES (run `pip install -r requirements.txt`):")
        for m in missing_pkgs:
            print(f"  - {m}")
        raise SystemExit(1)
    print(f"Packages: OK ({len(REQUIRED_PACKAGES)} required modules importable)")

    failures = []
    if not a.check_only:
        for step_name, fn in [
            ("CCIC", ensure_ccic),
            ("FPHBN + CRACK500", ensure_pavement_and_crack500),
            ("DeepCrack", ensure_deepcrack),
            ("Manifests", ensure_manifests),
        ]:
            try:
                fn()
            except Exception as e:
                failures.append(f"{step_name}: {e}")
        failures.extend(download_weights(skip_sd=a.skip_sd))
        if not a.skip_train and gpu_ok and not failures:
            try:
                ensure_base_checkpoints()
            except Exception as e:
                failures.append(f"Base checkpoints: {e}")
    else:
        notes = rewrite_manifests(dry_run=True)
        if notes:
            print("Manifest path relocation needed:")
            for n in notes:
                print(f"  - {n}")
        else:
            print("Manifest paths: OK (already match current ROOT)")

    ok_assets, bad_assets = check_assets()
    for line in ok_assets:
        print(f"  {line}")
    for line in bad_assets:
        print(f"  {line}")
    if failures:
        print("FAILURES:")
        for f in failures:
            print(f"  - {f}")

    failed = (not gpu_ok) or bool(bad_assets) or bool(failures)
    print("\n=== STATUS:", "READY" if not failed else "ACTION NEEDED", "===")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

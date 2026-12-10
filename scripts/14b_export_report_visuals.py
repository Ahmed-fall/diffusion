"""Script 14: Package all visual examples into a clean, advisor-ready folder structure
and build labeled side-by-side comparison figures (With vs. Without Compression)."""
import glob
import importlib.util
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
OUT = ROOT / "report_visual_examples"
DEV = os.environ.get("EDGE_DEV", "cuda" if torch.cuda.is_available() else "cpu")


def _load(fname, modname):
    spec = importlib.util.spec_from_file_location(modname, Path(__file__).with_name(fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_dirs():
    subdirs = [
        "00_master_comparison_grids",
        "01_reference_and_autoencoder_audit",
        "02_uncompressed_pixel_space_diffusion_25.3M_332ms",
        "03_spatially_compressed_latent_diffusion_14.7M_22.6ms",
        "04_masked_inpainting_teacher_20steps_16.8ms",
        "05_step_compressed_distilled_student_1.22M_3.3ms",
        "06_quality_gated_final_dataset/sample_individual_accepted_images",
    ]
    for sd in subdirs:
        (OUT / sd).mkdir(parents=True, exist_ok=True)


def copy_first_match(patterns, dst_path):
    for pat in patterns:
        matches = sorted(glob.glob(str(ROOT / pat)))
        if matches:
            shutil.copy2(matches[-1], dst_path)
            print(f"[copied] {matches[-1]} -> {dst_path.relative_to(ROOT)}")
            return Path(matches[-1])
    return None


def add_header_banner(img_pil, title_lines, header_h=44):
    w, h = img_pil.size
    canvas = Image.new("RGB", (w, h + header_h), (24, 28, 36))
    canvas.paste(img_pil, (0, header_h))
    draw = ImageDraw.Draw(canvas)
    y_text = 6
    for line in title_lines:
        draw.text((8, y_text), line, fill=(240, 244, 248))
        y_text += 16
    return canvas


def extract_top_strip(grid_path, n_cols=4, tile_size=128):
    """Extract a clean horizontal strip of n_cols tiles from an existing sample grid."""
    if not grid_path or not Path(grid_path).exists():
        return Image.new("RGB", (tile_size * n_cols, tile_size), (60, 60, 60))
    im = Image.open(grid_path).convert("RGB")
    w, h = im.size
    # Infer approximate tile width assuming 4 or 8 columns
    guessed_tile = w // 8 if w >= 8 * 128 else (w // 4 if w >= 4 * 128 else min(w, h))
    strip = im.crop((0, 0, min(w, guessed_tile * n_cols), min(h, guessed_tile)))
    return strip.resize((tile_size * n_cols, tile_size), Image.LANCZOS)


def copy_existing_galleries():
    # 01 Reference & Autoencoder
    copy_first_match(
        ["experiments/EXP_000*/*taesd*.png", "experiments/EXP_001*/*taesd*.png", "experiments/*/*recon*.png"],
        OUT / "01_reference_and_autoencoder_audit/taesd_autoencoder_reconstruction_grid.png",
    )
    copy_first_match(
        ["experiments/EXP_005_mask_synthesis/*gallery*.png", "experiments/EXP_005_mask_synthesis/*.png"],
        OUT / "01_reference_and_autoencoder_audit/physics_guided_synthetic_fracture_masks.png",
    )
    copy_first_match(
        ["experiments/EXP_004_classical_aug/*.png"],
        OUT / "01_reference_and_autoencoder_audit/classical_augmentation_control_samples.png",
    )

    # 02 Uncompressed Pixel Space (EXP-002 & EXP-002b)
    p_mse = copy_first_match(
        ["experiments/EXP_002_baseline_pixel_128/eval_*15000*/*.png", "experiments/EXP_002_baseline_pixel_128/**/*.png"],
        OUT / "02_uncompressed_pixel_space_diffusion_25.3M_332ms/pixel_space_20steps_standard_mse.png",
    )
    p_snr = copy_first_match(
        ["experiments/EXP_002b_snredge_pixel/**/*.png"],
        OUT / "02_uncompressed_pixel_space_diffusion_25.3M_332ms/pixel_space_20steps_minsnr_sobel_edge.png",
    )

    # 03 Spatially Compressed Latent Space (EXP-003 & EXP-003b)
    l_mse = copy_first_match(
        ["experiments/EXP_003_latent_tiny_ldm/eval_*15000*/*.png", "experiments/EXP_003_latent_tiny_ldm/**/*.png"],
        OUT / "03_spatially_compressed_latent_diffusion_14.7M_22.6ms/latent_space_20steps_standard_mse.png",
    )
    l_snr = copy_first_match(
        ["experiments/EXP_003b_snredge_latent/**/*.png"],
        OUT / "03_spatially_compressed_latent_diffusion_14.7M_22.6ms/latent_space_20steps_minsnr_sobel_edge.png",
    )

    # EXP-016 full-run quality-gated dataset. Use only the current full run and
    # v2 accepted pool; smoke and legacy EXP-008 outputs are intentionally excluded.
    quality_dir = OUT / "06_quality_gated_final_dataset"
    accepted_dir = ROOT / "data/synthetic/dsyn_500_accepted_v2"
    manifest_path = accepted_dir / "dsyn_manifest.csv"
    gallery_path = EXP / "EXP_016_rejection_gate_geomaug/dsyn_gallery.png"
    eval_path = EXP / "EXP_016_rejection_gate_geomaug/eval_dsyn.json"
    gate_path = EXP / "EXP_016_rejection_gate_geomaug/gate_stats.json"
    for required in (manifest_path, gallery_path):
        if not required.is_file():
            raise FileNotFoundError(f"required EXP-016 report artifact missing: {required}")

    manifest = pd.read_csv(manifest_path)
    if "syn_path" not in manifest.columns or len(manifest) != 500:
        raise ValueError(f"expected 500 accepted images in {manifest_path}; found {len(manifest)}")

    sample_dir = quality_dir / "sample_individual_accepted_images"
    shutil.rmtree(sample_dir, ignore_errors=True)
    sample_dir.mkdir(parents=True, exist_ok=True)
    packaged_paths = []
    for source_path in manifest["syn_path"]:
        source = Path(source_path)
        if not source.is_absolute():
            source = ROOT / source
        if not source.is_file() or source.parent.resolve() != accepted_dir.resolve():
            raise FileNotFoundError(f"invalid or missing accepted EXP-016 image: {source}")
        destination = sample_dir / source.name
        shutil.copy2(source, destination)
        packaged_paths.append(f"sample_individual_accepted_images/{source.name}")

    shutil.copy2(gallery_path, quality_dir / "gate_accepted_gallery.png")
    # Keep a portable manifest whose image paths resolve inside the report folder.
    manifest = manifest.copy()
    manifest["syn_path"] = packaged_paths
    manifest.to_csv(quality_dir / "dsyn_manifest.csv", index=False)
    for source in (eval_path, gate_path):
        if source.is_file():
            shutil.copy2(source, quality_dir / source.name)
            print(f"[copied] {source} -> {(quality_dir / source.name).relative_to(ROOT)}")
    print(f"[copied] EXP-016 gallery and {len(packaged_paths)} accepted images -> {quality_dir.relative_to(ROOT)}")

    # Old calibrated teacher/student photos are replaced from current EXP-014/015
    # artifacts by generate_matched_teacher_vs_student_grids.
    old_teacher = OUT / "04_masked_inpainting_teacher_20steps_16.8ms"
    (old_teacher / "teacher_20steps_raw_decoded_without_blending.png").unlink(missing_ok=True)
    old_student = OUT / "05_step_compressed_distilled_student_1.22M_3.3ms"
    for p in old_student.glob("student_ema_2step*.png"):
        p.unlink()
    for p in old_student.glob("student_ema_4step*.png"):
        p.unlink()
    for p in old_student.glob("student_ema_*steps_6samples.png"):
        p.unlink()

    # Build Fig 1: Spatial Compression Comparison (Pixel Space vs. Latent Space)
    rows = []
    for label, gp in [
        ("UNCOMPRESSED PIXEL DIFFUSION (25.3M Params, 20 Steps, 332.2 ms/img, KID=0.0862)", p_mse),
        ("UNCOMPRESSED PIXEL + SOBEL EDGE LOSS (25.3M Params, 20 Steps, 331.0 ms/img, KID=0.1205 - Speckle Noise)", p_snr),
        ("SPATIALLY COMPRESSED LATENT TINY-LDM + TAESD (14.7M Params, 20 Steps, 22.6 ms/img, KID=0.1336)", l_mse),
        ("SPATIALLY COMPRESSED LATENT + MIN-SNR & SOBEL EDGE (14.7M Params, 20 Steps, 22.6 ms/img, KID=0.1224)", l_snr),
    ]:
        if gp:
            strip = extract_top_strip(gp, n_cols=6, tile_size=128)
            rows.append(add_header_banner(strip, [label], header_h=28))
    if rows:
        w = rows[0].width
        total_h = sum(r.height for r in rows)
        fig1 = Image.new("RGB", (w, total_h), (24, 28, 36))
        y = 0
        for r in rows:
            fig1.paste(r, (0, y))
            y += r.height
        fig1.save(OUT / "00_master_comparison_grids/Fig1_Spatial_Compression_Pixel_vs_Latent.png")
        print("[generated] Fig1_Spatial_Compression_Pixel_vs_Latent.png")


def generate_matched_teacher_vs_student_grids():
    """Refresh the report's teacher/student photos from the current EXP-014/015 runs."""
    teacher_path = EXP / "EXP_014_masked_inpaint_teacher_geomaug/teacher_inpaint_grid.png"
    student_path = EXP / "EXP_015_student_direct_x0/student_direct_grid.png"
    teacher_ckpt = EXP / "EXP_014_masked_inpaint_teacher_geomaug/ckpt_inpaint_teacher.pt"
    for p in (teacher_path, student_path):
        if not p.exists():
            raise FileNotFoundError(f"current calibrated experiment image missing: {p}")
    if not teacher_ckpt.exists():
        raise FileNotFoundError(f"current teacher checkpoint missing: {teacher_ckpt}")

    # These two reviewed rows have visible cracks without the blue/cyan shards
    # present in the prior calibration. Teacher and student grids share inputs.
    selected = (5, 6)
    tile = 256
    stride = 258

    def get_col(path, col, idx):
        grid = Image.open(path).convert("RGB")
        x0 = col * stride
        y0 = idx * stride
        return grid.crop((x0, y0, x0 + tile, y0 + tile))

    def horizontal(images):
        canvas = Image.new("RGB", (len(images) * tile, tile))
        for j, im in enumerate(images):
            canvas.paste(im, (j * tile, 0))
        return canvas

    backgrounds = [get_col(teacher_path, 0, i) for i in selected]
    masks = [get_col(teacher_path, 1, i) for i in selected]
    student_images = [get_col(student_path, 2, i) for i in selected]
    for i in selected:
        if get_col(teacher_path, 0, i).tobytes() != get_col(student_path, 0, i).tobytes():
            raise ValueError(f"teacher/student background mismatch at eval sample {i}")
        if get_col(teacher_path, 1, i).tobytes() != get_col(student_path, 1, i).tobytes():
            raise ValueError(f"teacher/student mask mismatch at eval sample {i}")

    # Re-run only the fixed teacher's short evaluation batch so the report can
    # retain its raw-decode and pixel-blended views. This is inference only.
    M11 = _load("11_train_inpaint_and_distill.py", "m11_export")
    unet, _, vae, _, scaling = M11._HELP["04b"].build_latent_stack(
        str(EXP / "EXP_003_latent_tiny_ldm/checkpoints/ckpt_step_015000.pt"), DEV)
    unet, _ = M11.add_lora(unet, conv_targets=("conv_shortcut",))
    unet = M11.extend_conv_in(unet)
    teacher = M11.TeacherAdapter(unet).to(DEV)
    ck = torch.load(teacher_ckpt, map_location=DEV, weights_only=False)
    teacher.load_state_dict(ck["unet_state"], strict=True)
    teacher.x0_clip = float(ck["x0_clip"])
    teacher.eval()
    vae.requires_grad_(False)

    # Match EXP-014 evaluation's first 16 backgrounds, holes, and noise draw.
    bg_latents, bg_imgs = M11.build_eval_bg_latents(vae, scaling, 16, DEV)
    _, all_holes = M11.build_eval_holes(256)
    mpx = torch.stack([torch.from_numpy(h) for h in all_holes[:16]])[:, None].float()
    ml32_soft = F.interpolate(mpx.to(DEV), size=(32, 32), mode="area")
    hard_thr = float(ck.get("args", {}).get("latent_mask_thr", 0.5))
    ml32 = (ml32_soft > hard_thr).float()
    z0 = M11.sample_inpaint(teacher, bg_latents[:16].float().to(DEV), ml32,
                            M11.ab1000(), M11.ts_grid_teacher(20, DEV), seed=M11.SEED + 999)
    raw_batch = M11.decode_basis(vae, z0, scaling).clamp(0, 1)
    bg01 = bg_imgs[:16].float() / 255.0
    blend_batch = (mpx * raw_batch + (1.0 - mpx) * bg01).clamp(0, 1)
    raw_images = [Image.fromarray((raw_batch[i].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))
                  for i in selected]
    teacher_images = [Image.fromarray((blend_batch[i].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))
                      for i in selected]

    # Confirm inference inputs are the same images shown in both saved grids.
    for i in selected:
        bg_now = bg_imgs[i].permute(1, 2, 0).numpy()
        if not np.array_equal(bg_now, np.asarray(get_col(teacher_path, 0, i))):
            raise ValueError(f"reconstructed evaluation background mismatch at sample {i}")

    teacher_dir = OUT / "04_masked_inpainting_teacher_20steps_16.8ms"
    student_dir = OUT / "05_step_compressed_distilled_student_1.22M_3.3ms"
    horizontal(raw_images).save(teacher_dir / "teacher_20steps_raw_decoded_without_blending.png")
    horizontal(teacher_images).save(teacher_dir / "teacher_20steps_harmonized_with_pixel_blending.png")
    horizontal(student_images).save(student_dir / "student_direct_x0_2samples.png")
    vertical = Image.new("RGB", (tile, len(student_images) * tile))
    for row, im in enumerate(student_images):
        vertical.paste(im, (0, row * tile))
    vertical.save(student_dir / "student_ema_1step.png")
    for idx, im in zip(selected, student_images):
        im.save(student_dir / f"student_direct_x0_sample_{idx:02d}.png")

    # Rebuild the old master comparison in its established labeled-column style,
    # now comparing only the current teacher and direct-x0 one-step student.
    columns = [
        ("Clean Background", "EXP-014/015 held-out input", backgrounds),
        ("Fracture Mask", "Same held-out masks", masks),
        ("EXP-014 Teacher (Raw)", "20 steps | no pixel blending", raw_images),
        ("EXP-014 Teacher", "20 steps | KID 0.0638", teacher_images),
        ("EXP-015 Student", "direct x0 | 1 step | KID 0.0652", student_images),
    ]

    def make_figure(items, indices, tile_size, out_path):
        panels = []
        for title, subtitle, images in items:
            stack = Image.new("RGB", (tile_size, len(indices) * tile_size))
            for row, image in enumerate(images):
                stack.paste(image.resize((tile_size, tile_size), Image.Resampling.LANCZOS),
                            (0, row * tile_size))
            panels.append(add_header_banner(stack, [title, subtitle], header_h=44))
        fig = Image.new("RGB", (sum(panel.width for panel in panels), panels[0].height), (24, 28, 36))
        x = 0
        for panel in panels:
            fig.paste(panel, (x, 0))
            x += panel.width
        fig.save(out_path)

    make_figure(columns, selected, 160,
                OUT / "00_master_comparison_grids/Fig2_EXP014_Teacher20_vs_EXP015_DirectX0_Student1.png")
    # Retain the original zoomed raw-vs-blended teacher comparison.
    harmonization = columns[:4]
    closeup = [(title, subtitle, [images[0]]) for title, subtitle, images in harmonization]
    make_figure(closeup, (selected[0],), 256,
                OUT / "00_master_comparison_grids/Fig3_EXP014_Teacher_Raw_vs_Blended.png")

    # Remove the old figures whose titles/results describe the discarded run.
    (OUT / "00_master_comparison_grids/Fig2_Step_Compression_Teacher20_vs_Student_1_2_4_Steps.png").unlink(missing_ok=True)
    (OUT / "00_master_comparison_grids/Fig3_Harmonization_Raw_Latent_vs_Feathered_Blending.png").unlink(missing_ok=True)
    print("[generated] current EXP-014 teacher and EXP-015 direct-x0 student figures")


def main():
    make_dirs()
    copy_existing_galleries()
    generate_matched_teacher_vs_student_grids()
    shutil.make_archive(str(ROOT / "report_visual_examples"), "zip", root_dir=ROOT, base_dir="report_visual_examples")
    print(f"\n[DONE] Folder ready at: {OUT}")
    print(f"[DONE] Zip archive ready at: {ROOT / 'report_visual_examples.zip'}")


if __name__ == "__main__":
    main()

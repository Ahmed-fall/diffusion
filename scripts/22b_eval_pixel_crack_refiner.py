"""Evaluate an existing EXP-022 refiner on the fixed EXP-014 sample set."""
import argparse
import importlib.util
import json
from pathlib import Path

import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]


def load_script(filename, name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


S22 = load_script("22_train_pixel_crack_refiner.py", "exp022_train")
M11, S12, S21 = S22.M11, S22.S12, S22.S21
DEV = S22.DEV


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="experiments/EXP_022_pixel_crack_refiner")
    ap.add_argument("--teacher_ckpt", default="experiments/EXP_014_masked_inpaint_teacher_geomaug/ckpt_inpaint_teacher.pt")
    ap.add_argument("--base_ckpt", default="experiments/EXP_003_latent_tiny_ldm/checkpoints/ckpt_step_015000.pt")
    ap.add_argument("--val_csv", default="data/manifests/val_locked_1000_balanced.csv")
    ap.add_argument("--n", type=int, default=256)
    args = ap.parse_args()

    out_dir = ROOT / args.out_dir
    ckpt_path = out_dir / "refiner_best.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(ckpt_path)
    ck = torch.load(ckpt_path, map_location=DEV, weights_only=False)
    model = S22.PixelRefiner().to(DEV)
    model.load_state_dict(ck["model_state"], strict=True)
    model.eval()

    base_u8, bg_imgs, masks = S22.generate_teacher_set(args.teacher_ckpt, args.base_ckpt, args.n)
    refined_u8 = S22.apply_refiner(model, base_u8, masks)
    val_df = pd.read_csv(args.val_csv)
    pos_rows = val_df[val_df["label"] == 1].reset_index(drop=True)
    real_pos_256 = M11._HELP["04b"].load_real_256(pos_rows, "cpu")
    real_crack_128, real_contrast = M11.build_real_crack_reference(pos_rows, real_pos_256)
    real_pos_128 = (M11._HELP["04b"].downsample_128(real_pos_256.float() / 255.0) * 255).round().to(torch.uint8)
    lpm = S12.build_lpm(DEV)

    raw = {**S21.image_metrics(base_u8, bg_imgs, masks, real_contrast, lpm),
           **S21.score_against_reals(base_u8, masks, real_pos_128, real_crack_128,
                                     M11._HELP["04"].kid_fid)}
    refined = {**S21.image_metrics(refined_u8, bg_imgs, masks, real_contrast, lpm),
               **S21.score_against_reals(refined_u8, masks, real_pos_128, real_crack_128,
                                         M11._HELP["04"].kid_fid)}
    S21.save_grid([base_u8[:8], refined_u8[:8]], ["EXP-014 raw", "EXP-022 refiner"],
                  list(range(8)), out_dir / "refiner_eval_grid.png")
    result = dict(experiment="EXP-022 learned pixel-space crack refiner",
                  best_training_step=int(ck["step"]), n_eval=args.n,
                  raw=raw, refined=refined,
                  checkpoint=str(ckpt_path),
                  grid=str(out_dir / "refiner_eval_grid.png"))
    with open(out_dir / "eval_pixel_refiner.json", "w") as f:
        json.dump(result, f, indent=2)
    print("[22b raw]", json.dumps(raw, indent=1), flush=True)
    print("[22b refiner]", json.dumps(refined, indent=1), flush=True)


if __name__ == "__main__":
    main()

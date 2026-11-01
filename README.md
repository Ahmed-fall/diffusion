# diffRes -- Deliverable 5, Phase 1 (Weeks 1-2)

Controllable, data-efficient synthetic crack generation for edge deployment.
This repository implements Phase 1A-1G of the Deliverable 5 runbook: environment
provisioning, leakage-free CCIC partitioning, a compact class-conditioned
pixel-space DDPM baseline, and the Phase 1 evaluation protocol.

## Environment

A ready environment was cloned from the existing `ssvep` env to reuse the
`sm_120`-capable PyTorch install (the runbook's pinned `torch==2.4.1+cu121`
does **not** support the RTX 5060 / Blackwell GPU -- see
`configs/hardware_manifest.yaml`).

```bash
conda activate edge_diff
python scripts/00_smoke_test.py          # verifies CUDA/bf16/UNet2DModel
```

Key versions (full lock in `configs/env_lock.txt`):
torch 2.13.0+cu132, torchvision 0.28.0+cu132, diffusers 0.41.0,
torchmetrics 1.9.0, transformers 5.20.1.

## Data

| Dataset | Location | Layout |
| --- | --- | --- |
| CCIC V2 | `data/raw/ccic/{Positive,Negative}/` | 20,000 + 20,000 227x227 JPG |
| CRACK500 | `data/raw/crack500/{train,val,test}/{images,masks}/` | 1896/348/1124 pairs |

## Pipeline

```bash
# Phase 1B: audit, dedup, leakage-free partition + seed subsets
python scripts/01_prepare_and_audit_data.py

# Phase 1G: empirical KID reference bands
python scripts/01b_reference_distributions.py

# Phase 1C: Day-2 TAESD reconstruction gate
python scripts/02_verify_taesd_reconstruction.py

# Phase 1D: EXP-001 sanity (100 pos, 2000 steps)
python scripts/03_train_baseline_ddpm.py \
  --train_csv data/manifests/subset_tiny_100_pos.csv \
  --output_dir experiments/EXP_001_sanity_100 --max_steps 2000 --save_every 500

# Phase 1D: EXP-002 primary baseline (1000 balanced, 15000 steps)
python scripts/03_train_baseline_ddpm.py \
  --train_csv data/manifests/subset_seed_1000_balanced.csv \
  --output_dir experiments/EXP_002_baseline_pixel_128 --max_steps 15000

# Phase 1E: evaluate a checkpoint
python scripts/04_evaluate_phase1.py \
  --checkpoint experiments/EXP_002_baseline_pixel_128/checkpoints/ckpt_step_010000.pt \
  --out_dir experiments/EXP_002_baseline_pixel_128/eval_10000
```

## Layout

```
configs/      hardware_manifest.yaml, assumptions_register.yaml, env_lock.txt
data/raw/     extracted datasets (gitignored)
data/manifests/  master manifest + subsets + audit_summary.json
scripts/      00 smoke, 01 audit, 01b reference bands, 02 TAESD,
              03 train, 04 evaluate, 05 crack500 loader
experiments/  run outputs (gitignored)
records/      decision log
```

## Phase 1G acceptance

See `records/decisions.md` and `data/manifests/reference_bands.json`
(`KID_real_floor`, `KID_noise_ceil`) for the quantitative gates.

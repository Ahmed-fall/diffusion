# Deliverable 5 -- Phase 1 decision log (Weeks 1-2)

Recorded 2026-10-18. All commands run in the `edge_diff` conda env.

## Environment / assumptions

| Item | Value | Note |
| --- | --- | --- |
| Dev GPU | RTX 5060 Laptop, 7.53 GB, sm_120 | **DEV-01** (ASM-03 assumed >=12 GB) |
| Driver / CUDA | 595.91.07 / 13.2 | |
| torch | 2.13.0+cu132 | runbook's 2.4.1+cu121 has no sm_120 (**DEV-02, OVR-01**) |
| diffusers | 0.41.0 | modernised from 0.31.0 pin |
| Precision | bf16 autocast | **OVR-02** (Blackwell native) |
| Batch | 16 + grad_accum 2 (effective 32) | **OVR-03**; auto-probe OOM fallback |
| UNet params | 25,305,475 | runbook estimated ~22.5M (**DEV-03**) |

Smoke test (`scripts/00_smoke_test.py`): PASSED -- bf16 fwd/bwd, DDIM 20-step,
bit-exact checkpoint reload (max-abs-diff 0.0).

## Data (Phase 1B)

`scripts/01_prepare_and_audit_data.py`, seed 42:

- Scanned 40,000 CCIC images; 0 corrupted; 5,411 exact-phash near-duplicates removed.
- 465 parent blocks; split 325 / 70 / 70 (train/val/test).
- **Leakage gate: 0 parent_block_id overlap across all split pairs.**
- Subsets: `subset_tiny_100_pos` (100), `subset_seed_1000_balanced` (500/500),
  `val_locked_1000_balanced` (500/500).

CRACK500 loader (`scripts/05_verify_crack500_loader.py`):
train 1896, val 348, test 1124 pairs; every mask non-empty (ratio 1.0).

## Day-2 TAESD gate (Phase 1C)

`scripts/02_verify_taesd_reconstruction.py` (256x256, 100 cracks):

- PSNR **31.00 dB**, SSIM **0.8647**, TAESD params 2,445,063, scaling_factor 1.0.
- Verdict: TAESD preserves crack structure adequately to justify EXP-003;
  not a hard blocker either way.

## KID reference bands (Phase 1G)

`scripts/01b_reference_distributions.py` (n=500, subset_size=100, subsets=50):

- `KID_real_floor` = **-0.00007 +/- 0.00124** (disjoint real subsets ~ 0).
- `KID_noise_ceil` = **0.17949 +/- 0.00906** (val vs blurred+noisy val).

Acceptance implication: synthetic KID should fall below
`KID_noise_ceil - 2*sigma` = **~0.161** and decrease >=60% from step 2500.

## EXP-001 sanity (Phase 1D)

100 positives, 2000 steps, batch 16/accum 2, 128x128, bf16.

- Loss trajectory: 500 -> 0.0287, 1000 -> 0.0385, 1500 -> 0.0098, 2000 -> 0.0130.
- **Below the 0.08 sanity gate.** Peak VRAM 7.03 GB. Wall time 1528 s (~25.5 min).
- Sample latency (DDIM 20 steps): **~332 ms/img** (batch 16) -- above the
  250 ms target; deferred to EXP-004 sampler/step ablation.

## EXP-002 primary baseline (Phase 1D) -- running in background

1000 balanced, 15000 steps, same config. Checkpoints at 2500..15000.
Throughput ~0.70 s/step => ~175 min total; peak VRAM 7.03 GB (near the 7.53 GB cap).
Monitor:

```bash
tail -f experiments/EXP_002_baseline_pixel_128/training_log.jsonl
tail -f records/phase1_pipeline.log          # post-EXP-002 stages
```

On completion, `run_phase1_after_exp002.sh` (already launched, PID tracked by
`pgrep -f run_phase1_after_exp002`) automatically runs: KID/FID trend over all
checkpoints, heavy eval (IC-LPIPS / memorization / morphology) at 10000 & 15000,
EXP-004 sampler ablation, the classical augmentation baseline, EXP-003 latent
training, and `records/phase1_report.md`.

## Open items

- EXP-002 evaluation across checkpoints 5000..15000 (KID/FID/IC-LPIPS/memorization).
- EXP-003 Tiny-LDM + frozen TAESD (256x256 latent) comparison.
- EXP-004 sampler/step ablation + classical augmentation baseline.
- Supervisor confirmation of ASM-01/02 edge board.
- Latency optimisation (target <250 ms/img) if EXP-004 does not reach it.

## Weeks 1-4 session conclusions (2026-11-01 08:51)
- Stage 1: exact-LPIPS pyramid eval (OOM fixed), DPMSolver++ corrected, latent dual-res evals live.
- Stage 2: mask synthesis calibrated PASS; masked-inpaint LoRA teacher (9-ch latent instance); LCD few-step TinyUNet student with EMA x0-consistency anchor chain (shared-eps coherent DDIM-eta-0).
- Stage 2: rejection gate = [LapVar in ref band] AND [SSIM_bg > 0.95] AND [calibrated LPIPS(defect, own bg) >= 0.35]; D_syn accepted-only bundle written with manifest.
- Matrix rows: 28.

## Hard-latent teacher guidance sweep (2026-11-04)

Ran mask classifier-free guidance against the EXP-010 hard-latent teacher on the
same 256 eval backgrounds/masks and matched initial noise, with DDIM-20. Full
per-scale metrics and grids are in `experiments/teacher_mask_guidance_fine_metrics/`
and `experiments/teacher_mask_guidance_mid_metrics/`.

| Guidance | Contrast median | Mask IoU median | Pos FID @128 | Crack-crop KID @128 |
| ---: | ---: | ---: | ---: | ---: |
| 1.00 | 30.21 | 0.4248 | 139.50 | 0.0653 |
| 1.25 | 46.16 | 0.4449 | 147.32 | 0.0760 |
| 1.40 | 55.48 | 0.4771 | 158.04 | 0.0935 |
| 1.50 | 61.70 | 0.4964 | 163.34 | 0.1017 |
| 1.60 | 68.50 | 0.5199 | 166.90 | 0.1121 |
| 1.75 | 76.12 | 0.5537 | 171.55 | 0.1195 |

Guidance makes cracks darker and increases mask IoU, but steadily worsens whole-
image FID/KID and crack-crop KID; the grids show blue/cyan edge artifacts at
stronger settings. Keep the checkpoint and default sampler unchanged. Scale
1.25 is the mildest useful visual-preview option, not an approved source for
Phase 3 synthetic data. Do not distill or build Phase 3 data from this sweep;
the remaining issue is teacher/eval-domain quality, not inference step count.

## EXP-010 training/evaluation mask-domain probe (2026-11-04)

Ran `scripts/11b_teacher_probe.py` against EXP-010 with the hard latent mask at
threshold 0.5 and 256 examples. Results are saved under
`experiments/probe_teacher_exp010_hard_paired_256/`.

- The teacher's latent painted energy per active hole cell is 3.57 on training
  composites and 2.81 on eval inputs (ratio 0.79): a modest latent drop, not a
  collapse.
- After the same VAE decode and feathered pixel blend, training-style samples
  have median contrast/IoU 44.36/0.517; eval masks have 28.33/0.405.
- The paired ablation reuses eval backgrounds and the same initial noise, and
  matches each eval mask to a training mask with nearly identical latent area
  (median area difference 0.001). A train-like mask scores 52.74/0.552 versus
  28.33/0.405 for the eval mask. This isolates mask geometry as a major cause;
  the train-like masks also make cracks too broad in the visual grid.
- At the same 6px dilation, median pixel area is similar (train 13.5%, eval
  13.9%), but eval masks are thinner and less filled: skeleton-based width
  19.3px versus 29.4px, bbox fill 0.245 versus 0.313. Dilation sweeps show
  area matching alone does not match these shapes.
- Eval backgrounds come from the same 82 images as the training pools (50
  CCIC-negative and 32 Crack500-no-crack), though training pairs each crack
  source with its corresponding background family while evaluation mixes the
  pool. Reusing the exact eval backgrounds in the paired test did not remove
  the contrast gap.

Decision: do not try to fix this with stronger CFG or simply dilating eval
masks; both can overpaint the crack. The next teacher experiment should keep
the image/mask alignment and clean-bg setup, but augment the paired training
cracks to include the longer, thinner mask geometry seen in EXP-005. Re-evaluate
against the same 256 masks/backgrounds before considering student distillation
or Phase 3.

## EXP-014 localized geometry augmentation (2026-11-04)

Teacher-only run: 4,000 steps, batch 64, shortcut-only ResNet LoRA as EXP-010,
clean-background conditioning, hard latent mask, no direct-x0 auxiliary loss.
Added one aligned geometry variant for each crack basis (1.5x along its mask
principal axis, 0.85x perpendicular, 4px hole dilation). To avoid warping the
whole pavement tile, the transformed crack patch is composited over an
inpainted copy of the original tile. Training had 1,800 records, including 800
augmented crack records. Smoke passed before the full run.

On the same 256 eval backgrounds/masks at DDIM-20, compared with EXP-010:

| Metric | EXP-010 | EXP-014 |
| --- | ---: | ---: |
| Positive KID @128 | 0.06808 | 0.06376 |
| Positive FID @128 | 139.53 | 135.04 |
| Crack-crop KID @128 | 0.06545 | 0.05925 |
| Generated contrast median | 30.23 | 38.88 |
| Contrast retention | 0.375 | 0.482 |
| Mask IoU median | 0.424 | 0.456 |
| Background-family KID @128 | 0.14551 | 0.15843 |

The grid is visibly stronger and the crack-focused scores improve; background-
family KID worsens slightly, and cracks remain somewhat soft. Treat EXP-014 as
the leading candidate, not a final gate. Keep EXP-010 intact; do not run the
student or use outputs for Phase 3 yet. Checkpoint, grid, and metrics are under
`experiments/EXP_014_masked_inpaint_teacher_geomaug/`.

## EXP-015 direct one-step x0 student (2026-11-04)

Trained a `TinyUNet` student against 4,096 offline 20-step EXP-014 teacher
outputs, with 256 held-out teacher-target pairs. Train/validation masks and
backgrounds were split apart; final image evaluation used the fixed 256-mask
set. The student predicts final x0 directly from `[z_T, hard mask, clean-bg
latent]`, avoiding the legacy LCD epsilon-to-x0 division at the first high-noise
step. Training ran 5,000 steps; best held-out weighted Huber was 0.2153.

| Metric | EXP-014 teacher, 20 steps | EXP-015 student, 1 step |
| --- | ---: | ---: |
| Positive KID @128 | 0.06376 | 0.06517 |
| Positive FID @128 | 135.04 | 136.70 |
| Crack-crop KID @128 | 0.05925 | 0.06100 |
| Contrast retention | 0.482 | 0.480 |
| Mask IoU median | 0.456 | 0.470 |
| Background-family KID @128 | 0.15843 | 0.15401 |

The one-step student closely matches the teacher on this evaluation and its
grid looks similar. Keep EXP-015 as the current student candidate; it is a
direct x0 student, not the old LCD 1/2/4-step model. Softness remains inherited
from the teacher and is deferred. Student checkpoint, pairs, grid, and metrics
are under `experiments/EXP_015_student_direct_x0/`.

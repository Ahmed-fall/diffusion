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

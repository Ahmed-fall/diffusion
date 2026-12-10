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

## Weeks-4 legacy chain deprecation (2026-11-07)

Status: torch 2.13.0+cu132 (RTX 5060), user approved deprecation + rewiring plan.

### Verdict
The legacy LCD chain is **rejected**; artifacts stay on disk, each dir now
carries a `DEPRECATED.md` marker pointing here. It is not resumed, not
evaluated, and excluded from the benchmark matrix (script 13).

### Eight defects that invalidated the chain
1. `extend_conv_in` on the EXP-006 path froze the base 4-ch slice of the new
   9-ch conv_in and trained only the last 5 channels — the trained slice was
   not the layer that saw conditioning noise; mask conditioning collapsed.
2. `DDIMSampler(... clip_sample=True)` pushed intermediates outside the
   training range and produced the "blue/cyan shards" artifacts.
3. The sampling grid shifted by −1 relative to the training grid
   (`timesteps - 1`): training used t, sampling started from a t one step lower.
4. Distillation used `CosineAnnealingLR(T_max=distill_iters)` despite a warm-up
   window opening the schedule (warm-up LR overshoot at iter 0).
5. The student's training set contained composite errors: background-pasted
   images labeled "cracked" (the mask landed where the background object was),
   so positives taught the student to erase cracks.
6. Shared-eps conditioning cue (both noise and background latent in the
   student's input) leaked exact noise/background information.
7. High-t x0 distill target was unstable in float16: converting
   `(z_T - abar·x0)/sqrt(1-abar)` at t≈961 amplifies x0 errors by ≈×50,000,
   dominating the loss.
8. Gate-vs-training mask shape mismatch (train-like elongated mask domain vs
   rejected-image mask domain 0.405 IoU / 28.3 contrast) hid the quality gap
   that the EXP-005 mask domain probe exposed (52.7 contrast / 0.552 IoU).

### Current accepted chain (replaces EXP-006/007/008)
- Teacher: EXP-010 (hard latent masks, 9-ch conv_in now trainable *in full* with
  backward hook...) → EXP-014 (geometry-augmented, shortcut-only LoRA targets,
  cond `clean_bg_hardlatent_geomaug_local_v1`, x0_clip 2.625):
  crop-KID 0.0593 / FID 135.04 / contrast 0.482 / IoU 0.456.
- Student: EXP-015 direct-x0 one-step (t=999 contract; no epsilon inversion; no
  anchor chain): crop-KID 0.0610 / FID 136.70 / contrast 0.480 / IoU 0.470.
- Gate run: EXP-016 (scripts/12 rewrite) — EXP-014 teacher, hard latent masks
  (thr 0.5), wave streaming (`wave_size 128`, `n_raw_cap 2000`, stop at
  `n_target 500` accepted), harmonized-vs-harmonized ablation, outputs to
  `experiments/EXP_016_rejection_gate_geomaug` +
  `data/synthetic/dsyn_500_accepted_v2`.
- Open ablation: EXP-018 (scripts/15) — raw vs EMA of the EXP-015 ckpt at the
  contract 1 step. Legacy raw/ema×1/2/4 rows were void (tested only on the
  broken teacher); 2/4-step rows are structural no-ops for the direct-x0
  contract, so this is the only remaining EMA-variant question.

## Weeks-4 texture sharpening investigation + fair-domain gate decision (2026-11-07)

Status: user chose "Sharpen the teacher now", later "Fair-domain band + texture post-pass"
after diagnostics showed the smoothing is structural to the latent eps-MSE family.

### Diagnostic chain (scripts 16-20, records/diag_*.json)
1. `16_diag_vae_sharpness_ceiling` — taesd round-trip of the same 50 real rows
   keeps most texture (lapvar median 5.92 vs native 9.83; RT p20 2.55 vs native
   p20 4.97; x0-clip binding on only 0.06% of real crack-latent cells). The
   VAE is NOT the ceiling, but the native-real floor (4.97) is unreachable by
   any device in this domain even on real data.
2. `17_diag_thin_mask_lapvar` — inference-time thin (train-like) masks improve
   contrast 0.71→37.9 and IoU 0.11→0.47 but lapvar stays 0.2-0.8: mask shape is
   not the texture driver.
3. `18_diag_recon_sharpness` — reconstructing from t=100 (3 steps) still
   collapses to lapvar 0.53 (codec ref 6.13): the model's own response smooths.
4. EXP-014b fine-tune (scripts/11 `--texture_weight` + in-hole Laplacian match
   + x0 loss enabled, inherit EXP-014, 3000 it @1e-4): lapvar raw 0.21→0.21,
   eval contrast 0.665→0.421 (current evaluator recheck). FAILED.
5. `19_diag_eta_sweep` — DDIM eta 0/0.5/1 (standard stochastic form): lapvar
   0.71/0.58/0.40 — posterior noise is re-averaged; sampling cannot fix the
   mean behavior.
6. `20_diag_base_ldm_texture` — the EXP-003 base LDM itself samples class-1
   cracks at lapvar median 0.52: family-level smoothness confirmed.
7. EXP-014 was trained with x0_hole_weight = 0.0 (ckpt args) — the direct x0
   supervision existed in code but was disabled; the eps-MSE dominated.

### Conclusions
- No teacher-side fix inside this architecture can restore real-band lapvar;
  the three independent disconfirmations (fine-tune, eta, base-LDM) close the
  question.
- "Sharpen the teacher now" transitions to: fair-domain gate band + DECLARED
  pixel-layer texture post-pass.

### Accepted design (EXP-016, scripts/12)
- Fair-domain band: real CRACK500 rows passed through the same taesd round
  trip set lapvar floor = RT p20 (2.547) and ceiling = RT p99 (25.492)
  (source: records/diag_vae_ceiling.json via --tau_fair_json). Devices are
  compared in the domain they can produce.
- Texture post-pass (declared, per-image logged): inside the hole only,
  unsharp (image 2-px band, weight lam) + white grain (alpha) matched to bg
  scale; (lam, alpha) locked once on wave 0 by minimizing |median lapvar -
  RT p20|; grid lam {0,...,2.0} x alpha {0,...,0.1}. Smoke locked lam=2.0
  alpha=0.05; wave-0 median lapvar 0.697→~2.55; acceptance 0→~41%.
- Gate table keeps post-pass lapvar (the gate criterion); stats keep
  texture_params incl. prepass_wave0_lapvar for transparency.
- EXP-014b output kept at experiments/EXP_014b_inpaint_teacher_textureaware
  (superseded; see its DEPRECATED.md).

## Weeks 1-4 session conclusions (2026-11-07 02:00)
- Stage 1: exact-LPIPS pyramid eval (OOM fixed), DPMSolver++ corrected, latent dual-res evals live.
- Stage-2 chain re-established on hard-latent accents: mask synthesis (EXP-005) calibrated; teachers EXP-010 (hard masks, cond v1) and EXP-014 (geomaug, shortcut-only LoRA, cond local_v1) accepted; student = direct-x0 1-step (EXP-015); legacy LCD chain EXP-006/007/008 rejected (training+distill defects; see decisions.md deprecation block).
- Stage 2: rejection gate (EXP-016) = [LapVar in ref band] AND [SSIM_bg > 0.95] AND [calibrated LPIPS(defect, own bg) >= 0.35]; wave streaming stops at n_target accepted; ablation compares harmonized-vs-harmonized (unfiltered first 500 vs accepted all).
- Matrix rows: 24.

## Weeks 1-4 session conclusions (2026-11-07 02:04)
- Stage 1: exact-LPIPS pyramid eval (OOM fixed), DPMSolver++ corrected, latent dual-res evals live.
- Stage-2 chain re-established on hard-latent accents: mask synthesis (EXP-005) calibrated; teachers EXP-010 (hard masks, cond v1) and EXP-014 (geomaug, shortcut-only LoRA, cond local_v1) accepted; student = direct-x0 1-step (EXP-015); legacy LCD chain EXP-006/007/008 rejected (training+distill defects; see decisions.md deprecation block).
- Stage 2: rejection gate (EXP-016) = [LapVar in ref band] AND [SSIM_bg > 0.95] AND [calibrated LPIPS(defect, own bg) >= 0.35]; wave streaming stops at n_target accepted; ablation compares harmonized-vs-harmonized (unfiltered first 500 vs accepted all).
- Matrix rows: 26.

### EXP-016 gate run + EXP-017 report refresh + EXP-018 variant closure (2026-11-07)
- EXP-016 (scripts/12 full run): wave streaming stopped at 1664 generated with
  539 accepted (accept_rate 0.3239; threshold counts capped the manifest at
  n_target 500). Fair-domain band (RT p20 2.547 / p99 25.49); texture post-pass
  locked lam=1.0 alpha=0.1 on wave 0. Bundle: data/synthetic/dsyn_500_accepted_v2
  (500 pngs + manifest with lapvar/ssim/d_to_bg per accepted image).
- Ablation (harmonized-vs-harmonized): unfiltered first-500 KID@128 0.0715 /
  FID 130.6 vs accepted-500 KID 0.0928 / FID 145.6 — selection narrows the
  distribution (crisper-than-typical hole content); same direction as the
  legacy gate finding, now with a structurally sound teacher. D_syn therefore
  delivers accepted images per gate definition; both arms recorded in the
  matrix.
- EXP-017: script 13 rerun — legacy EXP-006/007/008 rows dropped; matrix rows
  EXP-010/014/015/016 + new columns (Crack-Crop KID / Contrast Retention /
  Mask IoU); report regenerated.
- EXP-018 (scripts/15): raw vs EMA of the EXP-015 ckpt at the contract 1 step —
  statistical tie (raw KID 0.0642 / FID 136.8 / retention 0.478 / IoU 0.468 vs
  EMA 0.0671 / 136.7 / 0.480 / 0.470). EMA retained as the default selection
  rule (held-out best, marginal 3/4 metrics). Open variant question list for
  this device chain: none remaining.

## EXP-021 pixel-space crack refinement (2026-11-07)

Ran `scripts/21_diag_pixel_crack_refinement.py` on 256 paired EXP-014 samples
using identical backgrounds, masks, and sampling seeds. The first 64 samples
were used to compare the existing EXP-016 RGB unsharp-plus-grain post-pass
against six luminance-only unsharp settings; the remaining 192 were held out.
The refiner was constrained to the hole and added no noise.

- No luminance-only candidate met the predeclared tuning gates: median LapVar
  within the TAESD round-trip band (2.547–25.492), LPIPS defect gate >=0.35,
  background SSIM >0.95, no more than 0.02 median-IoU loss, and increased
  contrast over raw output. The strongest setting (sigma 1.25, amount 2.0)
  reached tuning median LapVar 2.094, contrast retention 0.601, and IoU 0.487
  versus raw 0.820 / 0.591 / 0.515; it missed both the texture floor and IoU
  tolerance, so it was not promoted to held-out selection.
- On the 192 held-out images, the EXP-016 pass raised median LapVar from 1.135
  to 3.370 but left contrast retention unchanged (0.423 vs 0.423) and reduced
  IoU (0.430 to 0.401). Crack-crop KID worsened from 0.0671 to 0.0716 and
  whole-image KID from 0.0714 to 0.0730. The added frequency energy is not
  evidence of sharper crack structure.

Decision: do not replace the EXP-016 pass or accepted EXP-016 dataset based on
this test. Simple pixel-space sharpening did not recover crack detail without
an IoU/KID tradeoff. Metrics and visual comparison are in
`experiments/EXP_021_pixel_refinement_ablation/`; raw per-variant tuning metrics
are in `tune_metrics.csv`. A learned pixel-space refiner would be a separate
experiment and needs paired/controlled training data before it is justified.

## EXP-022 learned pixel-space crack refiner (2026-11-07)

Trained a 626,979-parameter residual U-Net for 2,500 steps using 1,896 official
CRACK500 training pairs. Inputs were TAESD round-trips with randomized
mask-local blur; targets were the original crack images. The source-disjoint
official validation set has 348 pairs. Best checkpoint: step 2,500; training
took 128 s. On synthetic degradation, held-out masked MAE improved from
0.0596 to 0.0547.

Applied the checkpoint to the same 256 EXP-014 evaluation samples and compared
paired outputs:

| Metric | EXP-014 raw | EXP-022 refined |
| --- | ---: | ---: |
| LapVar median | 0.9515 | 1.1323 |
| Contrast retention | 0.4819 | 0.5006 |
| Mask IoU median | 0.4556 | 0.4503 |
| Whole-image KID | 0.06391 | 0.06442 |
| Crack-crop KID | 0.05985 | 0.06109 |
| Crack-crop FID | 133.12 | 135.26 |

The output is slightly sharper and slightly higher contrast, but remains below
the fair-domain LapVar floor (2.547); mask IoU and crack-crop similarity also
move in the wrong direction. Visual changes are small. Decision: keep EXP-022
as a diagnostic checkpoint only; do not replace EXP-014/015 or regenerate the
EXP-016 accepted dataset with it. This indicates the synthetic blur training
degradation does not transfer enough to teacher-generated cracks. Code and
checkpoint are in `scripts/22_train_pixel_crack_refiner.py` and
`experiments/EXP_022_pixel_crack_refiner/`; consolidated metrics are in
`records/exp_022_pixel_refiner.json`.

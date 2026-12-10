# diffRes paper plan (agreed 2026-11-28)

## Decisions
| Item | Decision |
| --- | --- |
| Framing | Method + rigorous evaluation, with staged go/no-go gates; falls back to an analysis paper if the gain stays small |
| Venue | Undecided. Hold to journal-level rigor; decide at Gate G1 (end of week 2) |
| Time budget | 2-3 weeks of full-time work (revised 2026-11-28; was 6-8 calendar weeks). Compressed schedule at the end of this file |
| Training hardware | A dedicated GPU, to be requested from the department; do not name the personal laptop GPU in documents |
| Resources | Jetson Nano 4GB (collaborator board), public dataset downloads (DeepCrack, CFD, CrackTree200, AEL, GAPS384), SD-inpainting baseline: all approved |
| Edge target | Jetson Nano 4GB only (Maxwell sm_53, TRT 8.2.1). No Orin Nano; this replaces ASM-01 (Orin Nano 8GB) |

## Working thesis (to test, not assume)
Pixel-level crack labels are expensive, but image-level crack data (CCIC) and crack-free backgrounds
are nearly free. A one-step generator small enough for edge devices could turn that cheap data plus
N pixel labels into label-consistent training pairs. Samples should be chosen by downstream
usefulness, not by perceptual sharpness.

## Starting evidence (from CompleteLog.txt, 2026-11-23)
- 10 seeds, one 50-image subset: synthetic+strong aug vs strong aug = +0.0027 Dice (ResNet18, p=0.14),
  +0.0059 (MobileNetV3, p=0.01). Strong aug alone = +0.0078 over real-only.
- Asphalt-only synthetic pool: +0.0002 / -0.0012, so the gain comes from concrete (CCIC) backgrounds.
- The LapVar gate does not help (gated <= ungated); teacher-gated D_syn +0.0016 (p=0.65).
- Synthetic label alignment is poor: generator mask IoU ~0.47; the dilated ring is darker than the background.
- Edge: student + TAESD-lite = 31.7 ms / 0.165 J per image on Jetson Nano MAXN (29.7x vs the 20-step teacher).
- Cost: generator chain retrain ~10 min; one segmentation run ~20 s (ResNet18) / ~11 s (MobileNetV3).

## Phase 0: lock the protocol (week 1)
- **Day-1 Scout (`configs/paper/scout.yaml`, completed 2026-12-11 on 2× Quadro RTX 5000):** 1 dedicated pilot replicate (`seed: 9001`), evaluated strictly on `val_holdout` + 5 cross-datasets (`crack500_test` untouched), exact 50/50 CCIC/CRACK500 background mix across $N \in \{10, 25, 50\}$. Result: `bgneg_strong` hurt vs `real_strong`; `ours_relabel_strong` was #1 on MobileNetV3 at all $N$ (`+0.91..+1.24` Dice) and ResNet18 at $N=10$ (`+0.89`), achieved +3 to +22 F1 cross-dataset gains (DeepCrack/CFD/CrackTree200/AEL), and matched/beat SD v1.5 + LoRA (`2,308 ms / 412 J/img`) at `3.6 ms/img` on RTX 5000 (`31.7 ms / 0.165 J/img` on Jetson Nano). **Fork locked:** proceed with `configs/paper/full.yaml` (Phases 1 → G1 → 2 → G2 → 3 → 5) with `bg_ccic_frac: 0.5`, student `PowerMeter`, and fair `sd_relabel_strong` in Phase 3.
- `records/preregistration.md` (**LOCKED 2026-12-11** prior to `full.yaml`):
  - Primary endpoint: CRACK500 test Dice vs the best control.
  - Secondary endpoints: IoU, PR-AUC, cross-dataset `f1_tol2` (CFD, CrackTree200, AEL, GAPS384, DeepCrack).
  - Analysis: one-sample t-test on replicate means + hierarchical bootstrap CI; Holm correction.
  - TAESD-lite equivalence: TOST with a +/-0.005 Dice margin (using CCIC-only leakage-free `taesd_lite_ccic.pt`).
- Primary validation set <= 50 labelled images; the 348-image validation set is a sensitivity check only.
- Leakage & data-quality fixes completed in `paper/`:
  - CRACK500 photo-level split exclusion (5 train/test and 1 val/test shared photos excluded; legacy 50-image subset had 3/50 test-shared images).
  - Background audit traces every crop via `source_image`, filepath, MD5, and source photo (`paper/audit.py`).
  - Empty-mask bug in `scripts/10_mask_synthesis_and_bg.py` (10% empty masks in legacy bank) fixed via `inward=True` + `<20 px` redraw in `paper/generator.py`.
  - `TAESD-Lite` re-distilled strictly on CCIC training images (`paper/taesd_lite_ccic.py`, zero CRACK500 images).

## Phase 1: is the effect real, and where? (weeks 1-2)
1. 5 disjoint 50-image subsets, generator (teacher + student + mask prior) retrained per subset.
2. N-curve N in {10, 25, 50, 100, 250}.
3. Controls, each with strong aug: cut-paste, Poisson clone, background-only negatives (empty masks),
   CCIC-pretrained encoder.
4. Base LDM retrained without CCIC (value of the image-level crack data).
5. 4x training schedule; synthetic ratio {0, 25, 50, 75}%; pool size 500 -> 5k.
6. Cross-dataset test: DeepCrack, CFD, CrackTree200, AEL, GAPS384.

**Gate G1:** does the gain over the best control reach >= +1 Dice point at low N or cross-dataset?
Yes: Phase 2 targets that regime. No: shift weight toward the analysis paper. Choose the venue here.

## Phase 2: method fixes for diagnosed failures (weeks 3-5)
- 2.1 Label-consistent pairs:
  - Penalise change outside the thin mask.
  - Re-derive each mask from the generated image (luminance drop inside the dilated hole).
  - Compare against soft labels.
- 2.2 Sharp one-step student:
  - Regression to the teacher plus a crack-crop discriminator against the N real crops (DiffAugment).
  - Goal: sharper than the teacher, with no unsharp/grain post-pass. Same architecture, so edge cost is unchanged.
- 2.3 Utility-based gate:
  - Label-consistency score (agreement of a real-trained segmentation model with the synthetic mask).
  - Latent pre-decode predictor reused from EXP-017.
  - Must beat no gate.
- 2.4 Background pool 82 -> >2k.

**Gate G2:** keep a fix only if it improves the primary endpoint (rule fixed in advance).

## Phase 3: external baselines (weeks 3-5, in parallel)
- Stable Diffusion inpainting + LoRA on the same N pairs (DefectFill/MAGIC style), as the big-model upper bound.
- Headline Pareto plot: downstream Dice gain vs J/image for every generator.

## Phase 4: edge (week 6)
- Re-measure the final student + TAESD-lite on Jetson Nano (TRT FP16, tegrastats, MAXN and 5W).
- On-device loop: generate 500 pairs, then fine-tune MobileNetV3-UNet on the Nano; report time and energy to adapt.
  Feasibility check first (week 1): PyTorch version on the board, 4 GB shared RAM, training batch size that fits.

## Phase 5: analysis and writing (weeks 6-8)
- Quality vs utility: ~15 existing generator variants plus the new ones; rank correlation of KID,
  crack-crop KID, LapVar and alignment IoU with delta Dice.
- Final full-protocol re-run with the selected fixes; figures; writing; week 8 = buffer.

## Schedule
| Week | Dates | Work |
| --- | --- | --- |
| 1 | Nov 30 - Dec 6 | Phase 0; multi-subset retrain pipeline; controls; dataset downloads + loaders |
| 2 | Dec 7 - 13 | Phase 1 runs; **G1** + venue decision |
| 3 | Dec 14 - 20 | 2.1 label consistency, 2.4 backgrounds; start SD baseline |
| 4 | Dec 21 - 27 | 2.2 adversarial student (highest risk) |
| 5 | Dec 28 - Jan 3 | 2.3 utility gate; **G2**; SD baseline done |
| 6 | Jan 4 - 10 | Final protocol re-run; Jetson Nano measurements; on-device loop |
| 7 | Jan 11 - 17 | Quality-vs-utility analysis; figures; drafting |
| 8 | Jan 18 - 24 | Writing, internal review, buffer |

## Compressed schedule (current, 2-3 weeks)
| Week | Work |
| --- | --- |
| 1 | Phase 0 + Phase 1; **G1** at end of week (venue decision) |
| 2 | Phase 2 fixes + Phase 3 SD baseline in parallel; **G2** at end of week |
| 3 | Final protocol re-run, Jetson Nano measurements, analysis, writing |

## Risks
- Gain stays below 1 point -> analysis paper (same experiments).
- Adversarial training unstable with N real crops -> DiffAugment / R1 penalty; fall back to 2.1 + 2.3 alone.
- Jetson availability -> batch all device runs into week 6.

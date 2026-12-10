# Preregistration: Few-Shot Edge-Deployable Crack Synthesis for Pixel Segmentation

> **STATUS: LOCKED (2026-12-11, post-scout, prior to any `full.yaml` run on `crack500_test`).**
>
> The Day-1 Scout (`configs/paper/scout.yaml`, dedicated pilot seed `9001`, evaluated strictly on `val_holdout` + 5 cross-datasets with `crack500_test` untouched) validated the Method + Edge Pareto + Cross-Domain fork: `bgneg_strong` degraded accuracy vs `real_strong`, `ours_relabel_strong` outperformed `real_strong` and `cutpaste_strong` in-domain at low $N$ and by +3 to +22 F1 across CFD/DeepCrack/CrackTree200/AEL, and matched/beat Stable Diffusion v1.5 + LoRA at ~600× faster generation (3.6 ms vs 2,308 ms on Quadro RTX 5000) and ~2,500× lower edge energy (0.165 J on Jetson Nano vs 412 J/img for SD-LoRA). Three pre-lock refinements were applied before freezing: (1) `bg_ccic_frac: 0.5` + `crops_per_image: 2` carried into `full.yaml`, (2) `PowerMeter` added to student pool generation for apples-to-apples workstation J/img, and (3) `sd_relabel_strong` added to Phase 3 so pixel-difference relabeling is evaluated fairly on SD-LoRA as well.

| Field | Value |
| --- | --- |
| Status | **LOCKED (pre-`full.yaml`, `crack500_test` untouched)** |
| Locked date | 2026-12-11 |
| Fork decision | Method + Rigorous Evaluation (full `configs/paper/full.yaml`, Phases 1 → G1 → 2 → G2 → 3 → 5) |
| Config file | `configs/paper/full.yaml` |

---

## 1. Research Questions & Working Thesis

Pixel-level crack annotations are expensive, whereas image-level crack/no-crack datasets (CCIC) and crack-free surface frames are cheap. We test whether a lightweight, one-step generator deployable on a 4 GB Jetson Nano can convert cheap image-level data + crack-free backgrounds + $N$ pixel labels into label-consistent synthetic pairs that improve downstream segmentation over strong classical augmentation and strong controls, and whether standard perceptual quality metrics (KID, LapVar, PSNR) predict downstream segmentation utility.

## 2. Data Splits & Leakage Controls (Phase 0)

- **Source-photo grouping:** CRACK500 crops share source photos across the official splits (5 train/test and 1 val/test shared photos). All official train and validation images whose source photo (`<date>_<time>`) appears in `crack500_test` are excluded before splitting.
- **Replicates:** $R = 5$ disjoint label replicates (`seed: 2026`), each owning disjoint CRACK500 source photos.
- **Nested label budgets:** $N \in \{10, 25, 50, 100, 250\}$ within each replicate (`N=10` $\subset$ `N=25` $\subset \dots \subset$ `N=250`), ordered round-robin across source photos so small budgets span many photos.
- **Primary validation set:** Each replicate has its own photo-disjoint validation set of $\le 50$ labelled CRACK500 images (`val_rep<r>`). Model checkpoint and binarization threshold selection use `val_rep<r>` only. The full cleaned official validation set (`val_full`) is retained for sensitivity checks only.
- **Per-replicate generator retraining:** Mask prior, background pool, teacher, and student are retrained independently per `(replicate, N)`. All synthetic and control pools enforce an exact 50/50 CCIC/CRACK500 background mix (`bg_ccic_frac: 0.5`, `crops_per_image: 2`) across all $N \in \{10, 25, 50, 100, 250\}$ to eliminate background-ratio confounding across the $N$-curve.
- **Leakage-free TAESD-Lite decoder:** Distilled strictly on CCIC training images (excluding `val_locked_1000_balanced.csv`, zero CRACK500 images).
- **Automated audit (`paper/audit.py`):** Verifies zero overlap between train/val/backgrounds and `crack500_test` by filepath, file MD5, and source photo, tracing every cropped background via `source_image`. Any failed check aborts the run.

## 3. Endpoints & Evaluation Datasets

- **Primary in-domain endpoint:** `crack500_test.dice` (official CRACK500 test set, 1,124 images, 256×256).
- **Primary cross-dataset endpoints:** `f1_tol2` (2-pixel tolerance F1) on 5 external crack datasets: `cfd`, `cracktree200`, `ael`, `gaps384`, and `deepcrack`.
- **Secondary endpoints:** pixel IoU, per-image mean Dice, PR-AUC (`ap`), edge latency (ms/img) and energy (J/img) on Jetson Nano 4GB (MAXN and 5W), and GPU J/img for the Pareto comparison against SD-Inpainting+LoRA.
- **Downstream models:** `resnet18_unet` and `mobilenetv3_unet`, 5 seeds (`0..4`) per `(arm, replicate, N)` (3 seeds `0..2` for secondary hyperparameter sweeps).

## 4. Arms & Controls

### Phase 1 (Effect & Controls)
- Baselines & controls (with strong augmentation): `real_strong`, `cutpaste_strong`, `poisson_strong`, `bgneg_strong` (crack-free backgrounds with empty masks), `ccicenc_strong` (CCIC-pretrained segmentation encoder), plus unaugmented `real`.
- Generator arms: `ours_strong` (CCIC base LDM + LoRA teacher + 1-step direct-$x_0$ student), `noccic_strong` (base LDM trained without CCIC crack images, at primary $N=50$), `ours_ccicenc_strong`.
- Protocol sensitivity sweeps (primary $N=50$, seeds `0..2`): 4× epochs (`ep4x`), synthetic ratios `{25%, 50%, 75%}`, and 5,000-image pool (`ours_big_strong`).

### Phase 2 (Method Fixes & Edge Decoder Equivalence, $N \le 50$)
- Label consistency (2.1): `ours_relabel_strong` (pixel-difference relabeling vs clean background), `ours_soft_strong` (continuous soft labels).
- Sharp 1-step student (2.2): `ours_notex_strong` (no unsharp/grain post-pass), `adv_strong` (hinge-GAN crack-crop discriminator + DiffAugment + R1 + keep-out loss), `adv_relabel_strong`.
- Selection gates (2.3): `ours_lapvar_strong` (legacy sharpness band), `ours_aligndrop_strong` (drop bottom 30% alignment IoU), `ours_utility_strong` (drop bottom 30% real-model agreement Dice).
- Background scaling (2.4): `ours_bg2k_strong` (1,500 CCIC negatives + up to 8 crops/image).
- Edge decoder equivalence: `ours_lite_strong` (CCIC-only `TAESD-Lite` decoder at $N=50$).

### Phase 3 (External Upper Bound) & Phase 5 (Quality vs. Utility)
- `sd_strong` & `sd_relabel_strong`: Stable Diffusion v1.5 inpainting + LoRA (`rank=8`, 1,000 steps) trained on the exact same $N$ pairs and generating onto the exact same backgrounds and masks, evaluated both with standard synthetic masks (`sd_strong`) and with the same pixel-difference `bg - gen` relabeling (`sd_relabel_strong`), with measured workstation GPU J/img alongside `ours` GPU J/img and Jetson Nano J/img.
- Quality vs. Utility: Spearman rank correlation (2,000-resample bootstrap 95% CI) between pool metrics (whole-image KID, crack-crop KID, median LapVar, median align IoU, label area) and downstream $\Delta\text{Dice}$ vs `real_strong`.

## 5. Statistical Analysis Plan

- **Unit of replication:** The replicate $r \in \{0,\dots,R-1\}$ (label subset + retrained generator). Within each `(N, model, metric)` cell, runs are paired by `(replicate, seed)` to form $\delta_{r,s} = A_{r,s} - B_{r,s}$, then averaged over seeds within each replicate to obtain $R$ replicate means $\bar{\delta}_r$.
- **Primary hypothesis test:** Two-sided one-sample $t$-test on $\{\bar{\delta}_r\}_{r=1}^R$ ($df = R - 1$).
- **Confidence intervals:** Hierarchical bootstrap (10,000 resamples: resample replicates with replacement, then seeds within each sampled replicate).
- **Multiple-testing control:** Holm–Bonferroni correction applied within each comparison family (`primary`, `fixes`, `baseline`, `secondary`).
- **Best-control selection (`best_control`):** For each `(N, model)` cell, the single control in `{real_strong, cutpaste_strong, poisson_strong, bgneg_strong, ccicenc_strong}` with the highest mean **validation** Dice (`val_rep<r>`) is selected prior to evaluating test scores.
- **Equivalence test (`ours_lite_strong` vs `ours_strong`):** Two One-Sided Tests (TOST) on replicate means with prespecified margin $\pm 0.005$ Dice (90% bootstrap CI reported alongside $p_{\text{TOST}}$).

## 6. Go / No-Go Decision Gates

- **Gate G1 (after Phase 1):** Met if any primary comparison (`H1_*` with $N \le 50$ on CRACK500, or any `H2_*` cross-dataset cell) achieves $\Delta \ge +0.010$ (+1.0 Dice / F1 point) vs `best_control` with Holm-adjusted $p < 0.05$.
  - If **PASS:** Proceed to Phase 2 targeting the winning regime; choose journal/conference venue.
  - If **NOT MET:** Shift framing toward an empirical/analysis contribution (Quality vs. Utility + Edge Pareto + leakage/control study); keep Phase 2 targeted at diagnosing the failure modes.
- **Gate G2 (after Phase 2):** Keep a Phase 2 fix in the final generator **only** if it improves the primary endpoint over `ours_strong` (or `ours_notex_strong` for `adv_strong`) with $\Delta > 0$ and Holm-adjusted $p < 0.05$.

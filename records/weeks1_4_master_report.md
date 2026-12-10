# Weeks 1-4 master report (2026-11-07 02:04)

Hardware: RTX 5060 Laptop 7.53 GiB (CUDA 13.2, driver 595.91.07); python 3.11.15, torch 2.13.0+cu132, diffusers 0.41.0. Seeds fixed (exp seed 42 / eval seed 12345); locked val 500+500.

### Phase 1 baseline completion
- IC-LPIPS OOM fixed via pre-extracted feature pyramids; exact-LPIPS parity 1.1e-3.
- DPMSolver++ fixed (solver_order=2, trailing sigmas); dpm20 KID sanity 0.127 vs ddim-20 0.120 (n=50).
- EXP-002@10k heavy: KID 0.1041, IC-LPIPS 0.4403, memorization d1/d2 0.9637, frac<0.35 = 0 (no copies).
- Min-SNR+Sobel fine-tunes (EXP-002b/003b to 20k): results present.

### Scarcity stage-2
- Synthetic masks calibrated: {"n": 512, "area_frac_pct_mean": 4.4, "area_frac_pct_std": 3.25, "components_mean": 4.02, "components_std": 3.11}; verdict PASS (RTX-only statistics: area ratio 0.7477, comps ratio 1.7459
- Inpaint teacher EXP-010 (hard-mask): {"pos_KID_mean_128": 0.06807891279459, "pos_FID_128": 139.53321838378906, "crack_crop_KID_mean_128": 0.06544826179742813, "crack_contrast_retention": 0.374683855543829, "mask_otsu_iou_median": 0.4240600814704817, "ms_per_img_b16": 17.411}.
- Inpaint teacher EXP-014 (geomaug; shortcut-LoRA + cond local_v1): {"pos_KID_mean_128": 0.0637609213590622, "pos_FID_128": 135.0360565185547, "crack_crop_KID_mean_128": 0.05925033986568451, "crack_contrast_retention": 0.4819123382395775, "mask_otsu_iou_median": 0.4555781509775842, "ms_per_img_b16": 17.64}.
- Direct-x0 1-step student EXP-015: {"pos_KID_mean_128": 0.06517188251018524, "pos_FID_128": 136.70436096191406, "crack_crop_KID_mean_128": 0.0609963983297348, "crack_contrast_retention": 0.4798307780766161, "mask_otsu_iou_median": 0.47022366911476177}.
- Legacy EXP-006/007/008 chain: REJECTED (see records/decisions.md deprecation block); artifacts retained in experiments/.

### Rejection gate + D_syn (EXP-016; EXP-014 teacher, hard masks, wave streaming)
- thresholds: {"tau_blur": 2.5468677236519603, "tau_upper": 25.491836401845898, "tau_bg": 0.95, "tau_defect": 0.35, "latent_mask_thr": 0.5, "n_generated": 1664, "n_accepted": 539, "accept_rate": 0.3239}.
- ablation KID@128: unfiltered_first500: 0.0715; accepted_all: 0.0928

### Gate bands
**Jacobian synth-vs-real KID_128 accept band: < 0.1795 ± n/a**

## Benchmark matrix
| Hardware        | Model Backbone                                       |   Steps | Precision   | Sec/Img   | RAM/VRAM (MB)   |    KID |   FID | IC-LPIPS   | Crack-Crop KID   | Contrast Retention   | Mask IoU   | Gate Acceptance Rate   |
|:----------------|:-----------------------------------------------------|--------:|:------------|:----------|:----------------|-------:|------:|:-----------|:-----------------|:---------------------|:-----------|:-----------------------|
| RTX 5060 Laptop | pixel UNet2DModel 25.3M (EXP-002)                    |      20 | bf16        | 0.332     | 4055            | 0.1478 | 161.4 | n/a        | n/a              | n/a                  | n/a        | n/a                    |
| RTX 5060 Laptop | pixel UNet2DModel 25.3M (EXP-002)                    |      20 | bf16        | 0.332     | 4055            | 0.1316 | 150.2 | n/a        | n/a              | n/a                  | n/a        | n/a                    |
| RTX 5060 Laptop | pixel UNet2DModel 25.3M (EXP-002)                    |      20 | bf16        | 0.332     | 4055            | 0.1177 | 135.9 | n/a        | n/a              | n/a                  | n/a        | n/a                    |
| RTX 5060 Laptop | pixel UNet2DModel 25.3M (EXP-002)                    |      20 | bf16        | 0.332     | 4055            | 0.1041 | 124.3 | n/a        | n/a              | n/a                  | n/a        | n/a                    |
| RTX 5060 Laptop | pixel UNet2DModel 25.3M (EXP-002)                    |      20 | bf16        | 0.333     | 4055            | 0.0911 | 114.5 | n/a        | n/a              | n/a                  | n/a        | n/a                    |
| RTX 5060 Laptop | pixel UNet2DModel 25.3M (EXP-002)                    |      20 | bf16        | 0.332     | 4055            | 0.0862 | 110.8 | n/a        | n/a              | n/a                  | n/a        | n/a                    |
| RTX 5060 Laptop | pixel UNet2DModel 25.3M (EXP-002)                    |      20 | bf16        | 0.332     | 1835            | 0.1041 | 124.3 | n/a        | n/a              | n/a                  | n/a        | n/a                    |
| RTX 5060 Laptop | pixel UNet2DModel 25.3M (EXP-002)                    |      20 | bf16        | 0.332     | 1835            | 0.0862 | 110.8 | n/a        | n/a              | n/a                  | n/a        | n/a                    |
| RTX 5060 Laptop | pixel UNet2DModel 25.3M (MinSNR+Sobel, EXP-002b)     |      20 | bf16        | 0.331     | 4055            | 0.0893 | 119   | n/a        | n/a              | n/a                  | n/a        | n/a                    |
| RTX 5060 Laptop | pixel UNet2DModel 25.3M (MinSNR+Sobel, EXP-002b)     |      20 | bf16        | 0.331     | 1835            | 0.1205 | 143   | n/a        | n/a              | n/a                  | n/a        | n/a                    |
| RTX 5060 Laptop | pixel EXP-002 heavy                                  |      20 | bf16        | 0.332     | 1835            | 0.1041 | 124.3 | 0.4403     | n/a              | n/a                  | n/a        | n/a                    |
| RTX 5060 Laptop | pixel EXP-002 heavy                                  |      20 | bf16        | 0.332     | 1835            | 0.0862 | 110.8 | 0.4438     | n/a              | n/a                  | n/a        | n/a                    |
| RTX 5060 Laptop | pixel EXP-002b heavy                                 |      20 | bf16        | 0.331     | 1835            | 0.1205 | 143   | 0.3881     | n/a              | n/a                  | n/a        | n/a                    |
| RTX 5060 Laptop | latent EXP-003b heavy                                |      20 | bf16        | n/a       | 3172            | 0.1224 | 151.6 | 0.4111     | n/a              | n/a                  | n/a        | n/a                    |
| RTX 5060 Laptop | latent LDM 14.7M + TAESD (EXP-003)                   |      20 | bf16        | n/a       | 3172            | 0.1557 | 181.8 | n/a        | n/a              | n/a                  | n/a        | n/a                    |
| RTX 5060 Laptop | latent LDM 14.7M + TAESD (EXP-003)                   |      20 | bf16        | n/a       | 3172            | 0.1362 | 164.3 | n/a        | n/a              | n/a                  | n/a        | n/a                    |
| RTX 5060 Laptop | latent LDM 14.7M + TAESD (EXP-003)                   |      20 | bf16        | n/a       | 3172            | 0.1336 | 161.6 | n/a        | n/a              | n/a                  | n/a        | n/a                    |
| RTX 5060 Laptop | latent LDM 14.7M + TAESD (MinSNR+Sobel, EXP-003b)    |      20 | bf16        | n/a       | 3126            | 0.1271 | 156.5 | n/a        | n/a              | n/a                  | n/a        | n/a                    |
| RTX 5060 Laptop | latent LDM 14.7M + TAESD (MinSNR+Sobel, EXP-003b)    |      20 | bf16        | n/a       | 3172            | 0.1224 | 151.6 | n/a        | n/a              | n/a                  | n/a        | n/a                    |
| RTX 5060 Laptop | inpaint teacher hard-mask (EXP-010, ddim-20)         |      20 | bf16        | 0.017     | 996             | 0.0681 | 139.5 | n/a        | 0.0654           | 0.3747               | 0.4241     | n/a                    |
| RTX 5060 Laptop | inpaint teacher geomaug (EXP-014, ddim-20)           |      20 | bf16        | 0.018     | 996             | 0.0638 | 135   | n/a        | 0.0593           | 0.4819               | 0.4556     | n/a                    |
| RTX 5060 Laptop | direct-x0 one-step student (EXP-015, EMA)            |       1 | bf16        | n/a       | 0               | 0.0652 | 136.7 | n/a        | 0.0610           | 0.4798               | 0.4702     | n/a                    |
| RTX 5060 Laptop | direct-x0 1-step student RAW (EXP-018)               |       1 | bf16        | n/a       | n/a             | 0.0642 | 136.8 | n/a        | 0.0611           | 0.4779               | 0.4680     | n/a                    |
| RTX 5060 Laptop | direct-x0 1-step student EMA (EXP-018)               |       1 | bf16        | n/a       | n/a             | 0.0671 | 136.7 | n/a        | 0.0621           | 0.4798               | 0.4702     | n/a                    |
| RTX 5060 Laptop | D_syn unfiltered_first500 (harmonized, EXP-016 gate) |      20 | bf16        | n/a       | n/a             | 0.0715 | 130.6 | n/a        | n/a              | n/a                  | n/a        | 0.3239                 |
| RTX 5060 Laptop | D_syn accepted_all (harmonized, EXP-016 gate)        |      20 | bf16        | n/a       | n/a             | 0.0928 | 145.6 | n/a        | n/a              | n/a                  | n/a        | 0.3239                 |

## Decisions log pointer: see records/decisions.md
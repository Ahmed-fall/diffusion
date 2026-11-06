# Weeks 1-4 master report (2026-11-01 08:51)

Hardware: RTX 5060 Laptop 7.53 GiB (CUDA 13.2, driver 595.91.07); python 3.11.15, torch 2.13.0+cu132, diffusers 0.41.0. Seeds fixed (exp seed 42 / eval seed 12345); locked val 500+500.

### Phase 1 baseline completion
- IC-LPIPS OOM fixed via pre-extracted feature pyramids; exact-LPIPS parity 1.1e-3.
- DPMSolver++ fixed (solver_order=2, trailing sigmas); dpm20 KID sanity 0.127 vs ddim-20 0.120 (n=50).
- EXP-002@10k heavy: KID 0.1041, IC-LPIPS 0.4403, memorization d1/d2 0.9637, frac<0.35 = 0 (no copies).
- Min-SNR+Sobel fine-tunes (EXP-002b/003b to 20k): results present.

### Scarcity stage-2
- Synthetic masks calibrated: {"n": 512, "area_frac_pct_mean": 4.4, "area_frac_pct_std": 3.25, "components_mean": 4.02, "components_std": 3.11}; verdict PASS (RTX-only statistics: area ratio 0.7477, comps ratio 1.7459
- Inpaint teacher: {"pos_KID_mean_128": 0.1245327889919281, "pos_FID_128": 196.6282196044922, "ms_per_img_b16": 16.783}.
- Student 1/2/4 steps: ema_1: KID 0.1957, 3.33 ms/img; ema_2: KID 0.2233, 3.49 ms/img; ema_4: KID 0.2263, 3.91 ms/img; raw_1: KID 0.2014, 3.29 ms/img; raw_2: KID 0.2188, 3.49 ms/img; raw_4: KID 0.2250, 3.98 ms/img

### Rejection gate + D_syn
- thresholds: {"tau_blur": 4.973775850183824, "tau_upper": 63.62277835860906, "tau_bg": 0.95, "tau_defect": 0.35, "n_raw": 750, "n_accepted": 72, "accept_rate": 0.096}.
- ablation KID@128: unfiltered_first500: 0.1300; accepted_all: 0.2419

### Gate bands
**Jacobian synth-vs-real KID_128 accept band: < 0.1795 ± n/a**

## Benchmark matrix
| Hardware        | Model Backbone                                    |   Steps | Precision   | Sec/Img   | RAM/VRAM (MB)   |    KID |   FID | IC-LPIPS   | Gate Acceptance Rate   |
|:----------------|:--------------------------------------------------|--------:|:------------|:----------|:----------------|-------:|------:|:-----------|:-----------------------|
| RTX 5060 Laptop | pixel UNet2DModel 25.3M (EXP-002)                 |      20 | bf16        | 0.332     | 4055            | 0.1478 | 161.4 | n/a        | n/a                    |
| RTX 5060 Laptop | pixel UNet2DModel 25.3M (EXP-002)                 |      20 | bf16        | 0.332     | 4055            | 0.1316 | 150.2 | n/a        | n/a                    |
| RTX 5060 Laptop | pixel UNet2DModel 25.3M (EXP-002)                 |      20 | bf16        | 0.332     | 4055            | 0.1177 | 135.9 | n/a        | n/a                    |
| RTX 5060 Laptop | pixel UNet2DModel 25.3M (EXP-002)                 |      20 | bf16        | 0.332     | 4055            | 0.1041 | 124.3 | n/a        | n/a                    |
| RTX 5060 Laptop | pixel UNet2DModel 25.3M (EXP-002)                 |      20 | bf16        | 0.333     | 4055            | 0.0911 | 114.5 | n/a        | n/a                    |
| RTX 5060 Laptop | pixel UNet2DModel 25.3M (EXP-002)                 |      20 | bf16        | 0.332     | 4055            | 0.0862 | 110.8 | n/a        | n/a                    |
| RTX 5060 Laptop | pixel UNet2DModel 25.3M (EXP-002)                 |      20 | bf16        | 0.332     | 1835            | 0.1041 | 124.3 | n/a        | n/a                    |
| RTX 5060 Laptop | pixel UNet2DModel 25.3M (EXP-002)                 |      20 | bf16        | 0.332     | 1835            | 0.0862 | 110.8 | n/a        | n/a                    |
| RTX 5060 Laptop | pixel UNet2DModel 25.3M (MinSNR+Sobel, EXP-002b)  |      20 | bf16        | 0.331     | 4055            | 0.0893 | 119   | n/a        | n/a                    |
| RTX 5060 Laptop | pixel UNet2DModel 25.3M (MinSNR+Sobel, EXP-002b)  |      20 | bf16        | 0.331     | 1835            | 0.1205 | 143   | n/a        | n/a                    |
| RTX 5060 Laptop | pixel EXP-002 heavy                               |      20 | bf16        | 0.332     | 1835            | 0.1041 | 124.3 | 0.4403     | n/a                    |
| RTX 5060 Laptop | pixel EXP-002 heavy                               |      20 | bf16        | 0.332     | 1835            | 0.0862 | 110.8 | 0.4438     | n/a                    |
| RTX 5060 Laptop | pixel EXP-002b heavy                              |      20 | bf16        | 0.331     | 1835            | 0.1205 | 143   | 0.3881     | n/a                    |
| RTX 5060 Laptop | latent EXP-003b heavy                             |      20 | bf16        | n/a       | 3172            | 0.1224 | 151.6 | 0.4111     | n/a                    |
| RTX 5060 Laptop | latent LDM 14.7M + TAESD (EXP-003)                |      20 | bf16        | n/a       | 3172            | 0.1557 | 181.8 | n/a        | n/a                    |
| RTX 5060 Laptop | latent LDM 14.7M + TAESD (EXP-003)                |      20 | bf16        | n/a       | 3172            | 0.1362 | 164.3 | n/a        | n/a                    |
| RTX 5060 Laptop | latent LDM 14.7M + TAESD (EXP-003)                |      20 | bf16        | n/a       | 3172            | 0.1336 | 161.6 | n/a        | n/a                    |
| RTX 5060 Laptop | latent LDM 14.7M + TAESD (MinSNR+Sobel, EXP-003b) |      20 | bf16        | n/a       | 3126            | 0.1271 | 156.5 | n/a        | n/a                    |
| RTX 5060 Laptop | latent LDM 14.7M + TAESD (MinSNR+Sobel, EXP-003b) |      20 | bf16        | n/a       | 3172            | 0.1224 | 151.6 | n/a        | n/a                    |
| RTX 5060 Laptop | inpaint teacher LoRA r16a32 (latent, ddim-20)     |      20 | bf16        | 0.017     | 970             | 0.1245 | 196.6 | n/a        | n/a                    |
| RTX 5060 Laptop | few-step TinyUNet LCD student (ema_1)             |       1 | bf16        | 0.003     | 914             | 0.1957 | 251.8 | n/a        | n/a                    |
| RTX 5060 Laptop | few-step TinyUNet LCD student (ema_2)             |       2 | bf16        | 0.003     | 914             | 0.2233 | 259.6 | n/a        | n/a                    |
| RTX 5060 Laptop | few-step TinyUNet LCD student (ema_4)             |       4 | bf16        | 0.004     | 914             | 0.2263 | 258.1 | n/a        | n/a                    |
| RTX 5060 Laptop | few-step TinyUNet LCD student (raw_1)             |       1 | bf16        | 0.003     | 914             | 0.2014 | 251.7 | n/a        | n/a                    |
| RTX 5060 Laptop | few-step TinyUNet LCD student (raw_2)             |       2 | bf16        | 0.003     | 914             | 0.2188 | 255.8 | n/a        | n/a                    |
| RTX 5060 Laptop | few-step TinyUNet LCD student (raw_4)             |       4 | bf16        | 0.004     | 914             | 0.225  | 256.2 | n/a        | n/a                    |
| RTX 5060 Laptop | D_syn unfiltered_first500 (rejection gate)        |      20 | bf16        | n/a       | n/a             | 0.13   | 196   | n/a        | 0.0960                 |
| RTX 5060 Laptop | D_syn accepted_all (rejection gate)               |      20 | bf16        | n/a       | n/a             | 0.2419 | 290   | n/a        | 0.0960                 |

## Decisions log pointer: see records/decisions.md
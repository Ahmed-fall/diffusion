# Phase 1 evaluation summary (all EXP dirs)

Reference: KID_real_floor=-7.422447379212826e-05, KID_noise_ceil=0.1794850081205368 (+/-0.009057833813130856)

| exp | step | KID_128 | FID_128 | IC-LPIPS | d1/d2 | memorized | ms/img |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EXP_001_sanity_100 | 2000 | - | - | - | - | - | 331.8 |
| EXP_002_baseline_pixel_128 | 2500 | 0.14777 | 161.44 | - | - | - | 332.2 |
| EXP_002_baseline_pixel_128 | 5000 | 0.13162 | 150.25 | - | - | - | 332.1 |
| EXP_002_baseline_pixel_128 | 7500 | 0.11769 | 135.93 | - | - | - | 332.3 |
| EXP_002_baseline_pixel_128 | 10000 | 0.10414 | 124.28 | - | - | - | 332.5 |
| EXP_002_baseline_pixel_128 | 10000 | 0.10414 | 124.28 | 0.4403 | 0.964 | 0.000 | 331.7 |
| EXP_002_baseline_pixel_128 | 12500 | 0.09106 | 114.52 | - | - | - | 333.3 |
| EXP_002_baseline_pixel_128 | 15000 | 0.08621 | 110.83 | - | - | - | 332.2 |
| EXP_002_baseline_pixel_128 | 15000 | 0.08621 | 110.83 | 0.4438 | 0.966 | 0.000 | 332.1 |
| EXP_002b_snredge_pixel | 17500 | 0.08927 | 119.02 | - | - | - | 331.3 |
| EXP_002b_snredge_pixel | 20000 | 0.12053 | 143.05 | 0.3881 | 0.965 | 0.000 | 331.4 |
| EXP_003_latent_tiny_ldm | 5000 | 0.15571 | 181.83 | 0.4176 | 0.976 | 0.000 | 22.6 |
| EXP_003_latent_tiny_ldm | 10000 | 0.13624 | 164.33 | 0.4101 | 0.972 | 0.000 | 22.6 |
| EXP_003_latent_tiny_ldm | 15000 | 0.13361 | 161.57 | 0.4184 | 0.971 | 0.000 | 22.7 |
| EXP_003b_snredge_latent | 17500 | 0.12708 | 156.50 | - | - | - | 22.6 |
| EXP_003b_snredge_latent | 20000 | 0.12244 | 151.62 | 0.4131 | 0.968 | 0.000 | 22.6 |

## Phase 1G gate checks (128x128 KID)
- EXP_002_baseline_pixel_128: KID 0.14777 -> 0.08621 (steps 2500->15000), drop 41.7% (target >=60%).
- EXP_002b_snredge_pixel: KID 0.08927 -> 0.12053 (steps 17500->20000), drop -35.0% (target >=60%).
- EXP_003_latent_tiny_ldm: KID 0.15571 -> 0.13361 (steps 5000->15000), drop 14.2% (target >=60%).
- EXP_003b_snredge_latent: KID 0.12708 -> 0.12244 (steps 17500->20000), drop 3.7% (target >=60%).
- Best 128-KID 0.08621 below ceil-2sigma (0.1614): True.
- Memorization: best flagged fraction 0.000 (target <=0.05).

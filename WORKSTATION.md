# GPU Workstation Runbook (`diffRes`) — Git-Only Remote Workflow

This runbook assumes **zero manual file transfer**: you push the code repository to Git from your laptop, clone it on the remote GPU workstation, and let `scripts/setup_workstation.py` automatically download all datasets, rebuild manifests, fetch model weights, and train the two base checkpoints.

---

## 1. Push Clean Code from Laptop

`.gitignore` already excludes `data/raw/`, `data/manifests/*.csv`, `experiments/**`, `*.pt`, and `report_visual_examples*`, so a normal `git add` + `git push` keeps the repo lightweight (a few MB of pure code, configs, tests, and docs):

```bash
git status
# Verify no large binaries/datasets are staged, then commit & push to your remote
```

---

## 2. Clone & One-Command Bootstrap on the Remote GPU Workstation

```bash
git clone <your-repo-url> diffRes
cd diffRes
python3 -m venv .venv && source .venv/bin/activate

# 1. Install PyTorch + torchvision matching the workstation's CUDA driver:
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 2. Install remaining dependencies (includes gdown, ImageHash, tqdm, diffusers, etc.):
pip install -r requirements.txt

# 3. Full automatic bootstrap (~15-20 min once; idempotent & resumable):
python scripts/setup_workstation.py
```

What `python scripts/setup_workstation.py` automatically fetches and builds:
1. **CCIC (~245 MB):** Downloads `data/{train,validation,test}.zip` from Hugging Face (`mohammadnajeeb/concrete_crack_images`, pure Python, no login or `unrar` needed) and merges all 40,000 JPGs into `data/raw/ccic/{Negative,Positive}/`.
2. **CRACK500 + CFD + CrackTree200 + AEL + GAPS384 (~1.9 GB):** Downloads the official FPHBN archive from Google Drive (`13_vDYl54Mrd34dddX9w4ppAEiuWv4MlD`) via `gdown`, extracts the external dataset archives into `data/raw/pavement_crack_datasets/pavement crack datasets/`, unpacks `CRACK500/{train,val,test}crop.zip` into `data/raw/crack500/{train,val,test}/{images,masks}/` (1896 / 348 / 1124 pairs), and removes the outer zip.
3. **DeepCrack (~65 MB):** Resumable download from GitHub into `data/raw/DeepCrack.zip`.
4. **Manifests (~30 s):** Runs `scripts/01_prepare_and_audit_data.py` (seed 42) to regenerate `ccic_master_manifest.csv`, `subset_seed_1000_balanced.csv`, `subset_scarcity_50_pos.csv`, and `val_locked_1000_balanced.csv` with the workstation's exact local paths.
5. **Pretrained weight caches:** `madebyollin/taesd`, torchvision ResNet18 & MobileNetV3-Small, TorchMetrics InceptionV3, and `stable-diffusion-v1-5/stable-diffusion-inpainting` (use `--skip-sd` to defer the ~2.5 GB SD download).
6. **Base checkpoints (~8–10 min on a 24 GB GPU):**
   - `experiments/EXP_003_latent_tiny_ldm/checkpoints/ckpt_step_015000.pt` via `scripts/06_train_latent_tiny_ldm.py` (~5–7 min).
   - `experiments/EXP_020_taesd_lite/taesd_lite_ccic.pt` via `python -m paper.taesd_lite_ccic` (~2–3 min, 100% CCIC-only, zero CRACK500 images).

> **If Google Drive rate-limits `gdown` on a shared cloud IP:** Re-run `python scripts/setup_workstation.py` later, or download `pavement crack datasets-20210103T153625Z-001.zip` via the OneDrive mirror listed in `fyangneil/pavement-crack-detection` into `data/raw/pavement_crack_datasets/pavement_crack_datasets.zip` and re-run `python scripts/setup_workstation.py`.

Verify setup and measure this GPU's exact throughput (~1–2 min):

```bash
python -m unittest discover -s tests -v
python -m paper.benchmark --config configs/paper/scout.yaml
python -m paper.benchmark --config configs/paper/full.yaml
```

> **Multi-GPU & precision (automatic):** `paper/run.py` automatically detects and shards across all visible CUDA GPUs (including parallel SD-LoRA runs, 1 per GPU; set `PAPER_GPUS=0,1` only if you want to restrict to a subset). Precision auto-selects `bfloat16` on Ampere+ (`sm_80+`) and `float16` + `GradScaler` on Turing (`sm_75`, e.g. Quadro RTX 5000).

---

## 3. Step 1 — Day-1 Scout (~1–2 GPU-hours)

Run the dedicated pilot scout **before** locking `records/preregistration.md` or touching `crack500_test`:

```bash
python -m paper.run all --config configs/paper/scout.yaml
```

What the scout enforces:
- **Zero test-set contamination:** dedicated pilot seed `9001` (not Replicate 0 of `full.yaml`) and CRACK500 evaluation strictly on `val_holdout` (~290 photo-disjoint official-val images). `crack500_test` is never loaded or scored.
- **No CCIC background-ratio confound:** all 5 synthetic/control pools enforce an exact **50% CCIC / 50% CRACK500** background mix across $N \in \{10, 25, 50\}$.
- **6 decisive arms:** `real_strong`, `bgneg_strong`, `cutpaste_strong`, `ours_strong`, `ours_relabel_strong`, `sd_strong`.

Inspect the scout report:

```bash
cat experiments/paper_scout/stats/report_phasescout.md
```

### Scout Decision Fork

| Scout Result | Interpretation | Next Action |
|---|---|---|
| `ours` / `ours_relabel` >> `bgneg` & `cutpaste` at $N \le 25$ or cross-dataset | Current 1-step pipeline already works where it matters | Lock `records/preregistration.md` and run `full.yaml` |
| `sd_strong` >> `ours` >> `bgneg` | Synthetic cracks help strongly, but the `32×32` latent halo caps our student | Implement Path A (high-res mask-conditioned decoder/residual) before locking & running `full.yaml` |
| `bgneg` ≈ `ours` on `val_holdout`, but `ours` > `bgneg` on cross-datasets | In-domain CRACK500 is saturated; real value is cross-domain edge adaptation | Lock `records/preregistration.md` with Path B framing (cross-domain / on-device adaptation) |
| `bgneg` ≈ `ours` ≈ `sd_strong` everywhere | Generative crack synthesis does not beat strong aug + hard-negative backgrounds | Pivot directly to the empirical Quality-vs-Utility + Edge Pareto analysis paper |

---

## 4. Step 2 — Full Gated Protocol (After Locking Preregistration)

1. Finalize and commit `records/preregistration.md` with the frozen fork decision from the scout.
2. **Phase 0 + Phase 1 (stops automatically at Gate G1):**
   ```bash
   python -m paper.run all --config configs/paper/full.yaml
   ```
   Review `experiments/paper/stats/report_phase1.md` and `experiments/paper/stats/gate_phase1.json` → **Gate G1 & venue decision**.
3. **Phase 2 (method fixes + TAESD-Lite TOST equivalence, stops at Gate G2):**
   ```bash
   python -m paper.run phase --phase 2 --config configs/paper/full.yaml
   ```
   Review `experiments/paper/stats/report_phase2.md` and `experiments/paper/stats/gate_phase2.json` → **Gate G2 decision** (keep only fixes that beat the baseline; point Phase 3 at the selected final generator).
4. **Phase 3 (SD-Inpainting + LoRA upper bound) & Phase 5 (Quality vs Utility):**
   ```bash
   python -m paper.run phase --phase 3 --config configs/paper/full.yaml
   python -m paper.run quality --config configs/paper/full.yaml
   python -m paper.run audit --config configs/paper/full.yaml
   ```
5. **Stage D (Jetson Nano 4GB bundle):** Prepare ONNX export + `trtexec`/`tegrastats` + Python 3.6 on-device fine-tune scripts **after G2** locks the final generator architecture.

---

## 5. Resumability & Troubleshooting

- Every stage (`splits`, `evalsets`, `ccic`, `generators`, `adv`, `sd`, `pools`, `seg`, `collect`, `stats`, `quality`) is resumable; re-running skips completed runs.
- Logs live under `<work_dir>/logs/`.
- If VRAM is shared/limited, lower `seg.workers` (e.g. `2`), `generator.workers` (`1`), or `seg.eval_batch` (`32`), or set `PAPER_QUALITY_DEV=cpu` for Phase 5.

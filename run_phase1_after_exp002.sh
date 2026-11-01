#!/usr/bin/env bash
# Autonomous Phase 1 pipeline: waits for EXP-002 to finish, then evaluates
# checkpoints, runs the sampler ablation and classical baseline, and writes the
# Phase 1G report. Best-effort: individual stages are non-fatal.
set +e
cd /home/ahmed/projects/diffRes

PY=/home/ahmed/miniforge3/envs/edge_diff/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=records/phase1_pipeline.log
mkdir -p records

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

CKPT_DIR=experiments/EXP_002_baseline_pixel_128/checkpoints
FINAL=$CKPT_DIR/ckpt_step_015000.pt

log "Waiting for EXP-002 final checkpoint ($FINAL) ..."
while [ ! -f "$FINAL" ]; do
  if ! pgrep -f "[0]3_train_baseline_ddpm" >/dev/null; then
    log "EXP-002 process ended without final checkpoint; proceeding with what exists."
    break
  fi
  sleep 120
done
log "EXP-002 done. Checkpoints:"; ls -1 "$CKPT_DIR" 2>/dev/null | tee -a "$LOG"

# --- Fast KID/FID trend across all checkpoints ---
for step in 02500 05000 07500 10000 12500 15000; do
  ck=$CKPT_DIR/ckpt_step_${step}.pt
  [ -f "$ck" ] || continue
  log "Fast eval (KID/FID) step=$step"
  $PY scripts/04_evaluate_phase1.py --checkpoint "$ck" \
      --out_dir "experiments/EXP_002_baseline_pixel_128/eval_${step}" \
      --skip_heavy >>"$LOG" 2>&1
done

# --- Full heavy eval at the two most informative checkpoints ---
for step in 10000 15000; do
  ck=$CKPT_DIR/ckpt_step_${step}.pt
  [ -f "$ck" ] || continue
  log "Heavy eval step=$step (IC-LPIPS, memorization, morphology)"
  $PY scripts/04_evaluate_phase1.py --checkpoint "$ck" \
      --out_dir "experiments/EXP_002_baseline_pixel_128/eval_full_${step}" >>"$LOG" 2>&1
done

log "Sampler ablation (EXP-004) on step 10000"
if [ -f "$CKPT_DIR/ckpt_step_010000.pt" ]; then
  $PY scripts/07_sampler_ablation.py --kind pixel \
      --checkpoint "$CKPT_DIR/ckpt_step_010000.pt" \
      --out_dir experiments/EXP_004_sampler_ablation --n 200 >>"$LOG" 2>&1
fi

log "Classical augmentation baseline"
$PY scripts/08_classical_aug_baseline.py \
    --out_dir experiments/EXP_004_classical_aug --n 500 >>"$LOG" 2>&1

log "Tiny-LDM latent training (EXP-003)"
$PY scripts/06_train_latent_tiny_ldm.py \
    --output_dir experiments/EXP_003_latent_tiny_ldm \
    --max_steps 15000 --save_every 5000 >>"$LOG" 2>&1

log "Summarizing Phase 1"
$PY scripts/09_summarize_phase1.py >>"$LOG" 2>&1
$PY scripts/09_summarize_phase1.py --exp_dir experiments/EXP_003_latent_tiny_ldm \
    --out_md records/phase1_report_latent.md --out_csv records/phase1_metrics_latent.csv >>"$LOG" 2>&1

log "PHASE 1 PIPELINE COMPLETE"

#!/usr/bin/env bash
# Phase 1 evaluation pipeline (EXP-002 checkpoints) -- corrected 6-digit names.
set +e
cd /home/ahmed/projects/diffRes

PY=/home/ahmed/miniforge3/envs/edge_diff/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=records/phase1_eval.log
mkdir -p records
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

CD=experiments/EXP_002_baseline_pixel_128/checkpoints

for step in 002500 005000 007500 010000 012500 015000; do
  ck=$CD/ckpt_step_${step}.pt
  [ -f "$ck" ] || { log "missing $ck"; continue; }
  log "Fast eval (KID/FID) step=$step"
  $PY scripts/04_evaluate_phase1.py --checkpoint "$ck" \
      --out_dir "experiments/EXP_002_baseline_pixel_128/eval_${step}" \
      --skip_heavy >>"$LOG" 2>&1
done

for step in 010000 015000; do
  ck=$CD/ckpt_step_${step}.pt
  [ -f "$ck" ] || continue
  log "Heavy eval step=$step"
  $PY scripts/04_evaluate_phase1.py --checkpoint "$ck" \
      --out_dir "experiments/EXP_002_baseline_pixel_128/eval_full_${step}" >>"$LOG" 2>&1
done

log "Sampler ablation (EXP-004)"
$PY scripts/07_sampler_ablation.py --kind pixel \
    --checkpoint "$CD/ckpt_step_010000.pt" \
    --out_dir experiments/EXP_004_sampler_ablation --n 200 >>"$LOG" 2>&1

log "Summarize"
$PY scripts/09_summarize_phase1.py >>"$LOG" 2>&1

log "EVAL PIPELINE COMPLETE"

#!/usr/bin/env bash
# Stage 1 (Weeks 1-2 closure): fixed heavy evals -> EXP-002b/003b Min-SNR+edge
# fine-tunes -> their evals/ablations -> aggregated Phase-1 report.
set +e
cd /home/ahmed/projects/diffRes

PY=/home/ahmed/miniforge3/envs/edge_diff/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=records/phase1_eval.log
log() { echo "[$(date +%m%d-%H:%M:%S)] $*" | tee -a "$LOG"; }

E2=experiments/EXP_002_baseline_pixel_128
E3=experiments/EXP_003_latent_tiny_ldm
E2B=experiments/EXP_002b_snredge_pixel
E3B=experiments/EXP_003b_snredge_latent

# ---------------- A: evaluation suite (fixed ic_lpips / dpmsolver++) ----------
log "A1 heavy eval EXP-002@10k (ddim-20)"
$PY scripts/04_evaluate_phase1.py --checkpoint $E2/checkpoints/ckpt_step_010000.pt \
    --out_dir $E2/eval_full_010000 >>"$LOG" 2>&1 || log "A1 FAILED"

log "A2 heavy eval EXP-002@15k (ddim-20)"
$PY scripts/04_evaluate_phase1.py --checkpoint $E2/checkpoints/ckpt_step_015000.pt \
    --out_dir $E2/eval_full_015000 >>"$LOG" 2>&1 || log "A2 FAILED"

log "A3 pixel sampler ablation refresh (fixed dpm++, ckpt 10000, n=200)"
$PY scripts/07_sampler_ablation.py --kind pixel \
    --checkpoint $E2/checkpoints/ckpt_step_010000.pt \
    --out_dir experiments/EXP_004_sampler_ablation --n 200 >>"$LOG" 2>&1 || log "A3 FAILED"

for s in 005000 010000 015000; do
  log "A4 latent eval EXP-003@$s (ddim-20, dual-res)"
  $PY scripts/04b_evaluate_latent.py --checkpoint $E3/checkpoints/ckpt_step_${s}.pt \
      --out_dir $E3/eval_${s} >>"$LOG" 2>&1 || log "A4 FAILED $s"
done

log "A5 latent sampler ablation (ddim/dpm++ x 4/8/10/20/50, ckpt 15000, n=200)"
$PY scripts/07_sampler_ablation.py --kind latent \
    --checkpoint $E3/checkpoints/ckpt_step_015000.pt \
    --out_dir experiments/EXP_004_sampler_ablation --n 200 >>"$LOG" 2>&1 || log "A5 FAILED"

log "A6 interim summarize"
$PY scripts/09_summarize_phase1.py >>"$LOG" 2>&1

# ---------------- B: Stage-1 closure fine-tunes (Min-SNR + Sobel edge) --------
log "B1 EXP-002b fine-tune 15000->20000 (snr_gamma=5, edge=0.1)"
$PY scripts/03_train_baseline_ddpm.py \
    --output_dir $E2B \
    --resume_from $E2/checkpoints/ckpt_step_015000.pt \
    --max_steps 20000 --save_every 2500 --log_every 100 \
    --snr_gamma 5.0 --edge_loss_weight 0.1 >>"$LOG" 2>&1 || log "B1 FAILED"

log "B2 EXP-003b fine-tune 15000->20000 (snr_gamma=5, edge=0.1)"
$PY scripts/06_train_latent_tiny_ldm.py \
    --output_dir $E3B \
    --resume_from $E3/checkpoints/ckpt_step_015000.pt \
    --max_steps 20000 --save_every 2500 --log_every 100 \
    --snr_gamma 5.0 --edge_loss_weight 0.1 >>"$LOG" 2>&1 || log "B2 FAILED"

# ---------------- C: evaluate fine-tuned checkpoints -------------------------
if [ -f "$E2B/checkpoints/ckpt_step_017500.pt" ]; then
  log "C1 fast eval EXP-002b@17500"
  $PY scripts/04_evaluate_phase1.py --checkpoint $E2B/checkpoints/ckpt_step_017500.pt \
      --out_dir $E2B/eval_017500 --skip_heavy >>"$LOG" 2>&1 || log "C1 FAILED"
fi
if [ -f "$E2B/checkpoints/ckpt_step_020000.pt" ]; then
  log "C2 heavy eval EXP-002b@20000"
  $PY scripts/04_evaluate_phase1.py --checkpoint $E2B/checkpoints/ckpt_step_020000.pt \
      --out_dir $E2B/eval_full_020000 >>"$LOG" 2>&1 || log "C2 FAILED"
  log "C3 pixel ablation EXP-002b@20000 (n=200)"
  $PY scripts/07_sampler_ablation.py --kind pixel \
      --checkpoint $E2B/checkpoints/ckpt_step_020000.pt \
      --out_dir $E2B --n 200 >>"$LOG" 2>&1 || log "C3 FAILED"
fi
if [ -f "$E3B/checkpoints/ckpt_step_017500.pt" ]; then
  log "C4 fast latent eval EXP-003b@17500"
  $PY scripts/04b_evaluate_latent.py --checkpoint $E3B/checkpoints/ckpt_step_017500.pt \
      --out_dir $E3B/eval_017500 --skip_heavy >>"$LOG" 2>&1 || log "C4 FAILED"
fi
if [ -f "$E3B/checkpoints/ckpt_step_020000.pt" ]; then
  log "C5 heavy latent eval EXP-003b@20000"
  $PY scripts/04b_evaluate_latent.py --checkpoint $E3B/checkpoints/ckpt_step_020000.pt \
      --out_dir $E3B/eval_full_020000 >>"$LOG" 2>&1 || log "C5 FAILED"
  log "C6 latent ablation EXP-003b@20000"
  $PY scripts/07_sampler_ablation.py --kind latent \
      --checkpoint $E3B/checkpoints/ckpt_step_020000.pt \
      --out_dir $E3B --n 200 >>"$LOG" 2>&1 || log "C6 FAILED"
fi

log "D final Phase-1 summarize"
$PY scripts/09_summarize_phase1.py >>"$LOG" 2>&1
log "STAGE 1 DRIVER COMPLETE"

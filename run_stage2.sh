#!/usr/bin/env bash
# Stage 2 GPU chain (to be run after run_stage1.sh completes and the GPU is free):
#   1. smoke-check scripts/11 eval path in smoke dirs (cheap, validates stage-2 code)
#   2. full teacher fine-tune (LoRA masked inpaint) + evals -> EXP_006
#   3. LCD student distill + 1/2/4-step evals -> EXP_007
#   4. rejection gate + D_syn 500 + ablation -> EXP_008
#   5. Weeks 1-4 master report + benchmark matrix
set -uo pipefail
PY=/home/ahmed/miniforge3/envs/edge_diff/bin/python
cd "$(dirname "$0")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
LOG=records/phase2_eval.log
ts() { date +"[%m%d-%H:%M:%S]"; }

echo "$(ts) s2-1 smoke eval path (11)"
$PY -W ignore scripts/11_train_inpaint_and_distill.py --smoke --skip_teacher --skip_distill \
    >> "$LOG" 2>&1 || { echo "$(ts) SMOKE11 FAILED"; exit 1; }

echo "$(ts) s2-2 teacher (11 full)"
rm -rf experiments/EXP_006_masked_inpaint_teacher experiments/EXP_007_fewstep_distill
$PY -W ignore scripts/11_train_inpaint_and_distill.py \
    --teacher_iters 4000 --distill_iters 4200 --warm_iters 300 --batch 32 --gen_n 256 \
    >> "$LOG" 2>&1 || { echo "$(ts) STAGE2 FULL (11) FAILED"; exit 1; }

echo "$(ts) s2-3 rejection gate + D_syn (12)"
$PY -W ignore scripts/12_rejection_gate_and_dsyn.py --n_raw 1000 --n_target 500 \
    >> "$LOG" 2>&1 || { echo "$(ts) STAGE2 GATE (12) FAILED"; exit 1; }

echo "$(ts) s2-4 weeks report (13)"
$PY scripts/13_summarize_weeks1_to_4.py >> "$LOG" 2>&1
echo "$(ts) stage2 done"

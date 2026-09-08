#!/usr/bin/env bash

#SBATCH --job-name=eval-wudi-gemma
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --array=0-4%2
#SBATCH --output=/media/nthuy08/results/slurm-%x-%A_%a.out
#SBATCH --error=/media/nthuy08/results/slurm-%x-%A_%a.err

set -euo pipefail

REPO_ROOT=/media/nthuy08/mergebench2
EVALUATE_SCRIPT="$REPO_ROOT/scripts/evaluate_3t_fit.sh"
MODEL_ROOT=/media/nthuy08/outs
EVAL_OUTPUT_ROOT=/media/nthuy08/results/wudi_ta_gemma_fp32_1_evaluation

ITER_NUMS=(5 10 15 25 200)
ARRAY_TASK_ID="${SLURM_ARRAY_TASK_ID:?This script must be submitted with sbatch}"

if (( ARRAY_TASK_ID < 0 || ARRAY_TASK_ID >= ${#ITER_NUMS[@]} )); then
  echo "Invalid SLURM_ARRAY_TASK_ID: $ARRAY_TASK_ID" >&2
  exit 2
fi

if [[ ! -f "$EVALUATE_SCRIPT" ]]; then
  echo "Evaluation script not found: $EVALUATE_SCRIPT" >&2
  exit 1
fi

ITER_NUM="${ITER_NUMS[$ARRAY_TASK_ID]}"
MODEL="$MODEL_ROOT/wudi_ta_gemma_fp32_1_iter_${ITER_NUM}"
OUTPUT_PATH="$EVAL_OUTPUT_ROOT/iter_${ITER_NUM}"

if [[ ! -d "$MODEL" ]]; then
  echo "Local merged checkpoint not found: $MODEL" >&2
  echo "The checkpoint may have been removed after publishing." >&2
  exit 1
fi

if [[ ! -f "$MODEL/config.json" ]]; then
  echo "Invalid local Hugging Face checkpoint; config.json not found: $MODEL" >&2
  exit 1
fi

mkdir -p "$OUTPUT_PATH"
cd "$REPO_ROOT"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export RAYON_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TOKENIZERS_PARALLELISM=true

echo "Start time:           $(date --iso-8601=seconds)"
echo "Slurm job ID:         ${SLURM_JOB_ID:-not-running-under-slurm}"
echo "Slurm array job ID:   ${SLURM_ARRAY_JOB_ID:-not-running-as-array}"
echo "Slurm array task ID:  $ARRAY_TASK_ID"
echo "Node:                 $(hostname)"
echo "CPUs per task:        ${SLURM_CPUS_PER_TASK:-unknown}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-not-set}"
echo "WUDI iteration count: $ITER_NUM"
echo "Local model:          $MODEL"
echo "Evaluation output:    $OUTPUT_PATH"

nvidia-smi

bash "$EVALUATE_SCRIPT" "$MODEL" "$OUTPUT_PATH"

echo "End time:             $(date --iso-8601=seconds)"

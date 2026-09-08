#!/usr/bin/env bash

#SBATCH --job-name=evaluate-3t
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=/media/nthuy08/results/slurm-%x-%j.out
#SBATCH --error=/media/nthuy08/results/slurm-%x-%j.err

set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: sbatch $0 MODEL OUTPUT_PATH" >&2
  exit 2
fi

MODEL="$1"
OUTPUT_PATH="$2"
REPO_ROOT=/media/nthuy08/mergebench2
EVALUATE_SCRIPT="$REPO_ROOT/scripts/evaluate_3t_fit.sh"

if [[ ! -f "$EVALUATE_SCRIPT" ]]; then
  echo "Evaluation script not found: $EVALUATE_SCRIPT" >&2
  exit 1
fi

mkdir -p "$OUTPUT_PATH"
cd "$REPO_ROOT"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export RAYON_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TOKENIZERS_PARALLELISM=true

echo "Start time:           $(date --iso-8601=seconds)"
echo "Slurm job ID:         $SLURM_JOB_ID"
echo "Node:                 $(hostname)"
echo "CPUs per task:        ${SLURM_CPUS_PER_TASK:-unknown}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-not-set}"
echo "Model:                $MODEL"
echo "Output path:          $OUTPUT_PATH"

nvidia-smi

bash "$EVALUATE_SCRIPT" "$MODEL" "$OUTPUT_PATH"

echo "End time:             $(date --iso-8601=seconds)"

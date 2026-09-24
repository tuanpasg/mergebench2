#!/usr/bin/env bash

#SBATCH --job-name=eval-wudi-gemma
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --array=0-5%2
#SBATCH --output=/media/nthuy08/results/slurm-%x-%A_%a.out
#SBATCH --error=/media/nthuy08/results/slurm-%x-%A_%a.err

set -euo pipefail

REPO_ROOT=/media/nthuy08/mergebench2
EVALUATE_SCRIPT="$REPO_ROOT/scripts/evaluate_3t_fit.sh"
MODEL_ROOT=/media/nthuy08/outs
EVAL_OUTPUT_ROOT=/media/nthuy08/results/evaluate_ta_llama
PERSISTENT_HF_HOME=/media/nthuy08/.cache/huggingface

ITER_NUMS=(10 15 25 50 100 200)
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
MODEL="$MODEL_ROOT/wudi_ta_llama_fp32_1_iter_${ITER_NUM}"
OUTPUT_PATH="$EVAL_OUTPUT_ROOT"

if [[ ! -d "$MODEL" ]]; then
  echo "Local merged checkpoint not found: $MODEL" >&2
  echo "The checkpoint may have been removed after publishing." >&2
  exit 1
fi

if [[ ! -f "$MODEL/config.json" ]]; then
  echo "Invalid local Hugging Face checkpoint; config.json not found: $MODEL" >&2
  exit 1
fi

if ! command -v rsync >/dev/null 2>&1; then
  echo "Required command not found: rsync" >&2
  exit 1
fi

# Every array task gets an independent cache on node-local storage.  Seed it
# from the persistent cache without copying lock or partial-download files.
JOB_TMP_ROOT="${SLURM_TMPDIR:-/tmp/nthuy08-${SLURM_JOB_ID}}"
LOCAL_HF_HOME="$JOB_TMP_ROOT/huggingface"
LOCAL_HF_HUB_CACHE="$LOCAL_HF_HOME/hub"
LOCAL_HF_DATASETS_CACHE="$LOCAL_HF_HOME/datasets"
LOCAL_HF_ASSETS_CACHE="$LOCAL_HF_HOME/assets"

mkdir -p \
  "$OUTPUT_PATH" \
  "$LOCAL_HF_HUB_CACHE" \
  "$LOCAL_HF_DATASETS_CACHE" \
  "$LOCAL_HF_ASSETS_CACHE"

if [[ -d "$PERSISTENT_HF_HOME/datasets" ]]; then
  rsync -a --no-owner --no-group \
    --exclude='*.lock' \
    --exclude='*.incomplete' \
    "$PERSISTENT_HF_HOME/datasets/" \
    "$LOCAL_HF_DATASETS_CACHE/"
else
  echo "Warning: processed dataset seed cache not found: $PERSISTENT_HF_HOME/datasets" >&2
fi

if [[ -d "$PERSISTENT_HF_HOME/hub" ]]; then
  rsync -a --no-owner --no-group --prune-empty-dirs \
    --exclude='*.lock' \
    --exclude='*.incomplete' \
    --include='datasets--*/' \
    --include='datasets--*/***' \
    --exclude='*' \
    "$PERSISTENT_HF_HOME/hub/" \
    "$LOCAL_HF_HUB_CACHE/"
else
  echo "Warning: Hub seed cache not found: $PERSISTENT_HF_HOME/hub" >&2
fi

# evaluate_3t_fit.sh reapplies these paths after sourcing activate_fit_env.sh.
export EVAL_HF_HOME="$LOCAL_HF_HOME"
export EVAL_HF_HUB_CACHE="$LOCAL_HF_HUB_CACHE"
export EVAL_HF_DATASETS_CACHE="$LOCAL_HF_DATASETS_CACHE"
export EVAL_HF_ASSETS_CACHE="$LOCAL_HF_ASSETS_CACHE"

export HF_HOME="$EVAL_HF_HOME"
export HF_HUB_CACHE="$EVAL_HF_HUB_CACHE"
export HF_DATASETS_CACHE="$EVAL_HF_DATASETS_CACHE"
export HF_ASSETS_CACHE="$EVAL_HF_ASSETS_CACHE"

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
echo "Persistent HF seed:   $PERSISTENT_HF_HOME"
echo "Job-local HF cache:   $HF_HOME"

df -h "$JOB_TMP_ROOT" || true

nvidia-smi

bash "$EVALUATE_SCRIPT" "$MODEL" "$OUTPUT_PATH"

echo "End time:             $(date --iso-8601=seconds)"

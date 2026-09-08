#!/usr/bin/env bash

#SBATCH --job-name=wudi-gemma
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --array=0-3
#SBATCH --output=/media/nthuy08/results/slurm-%x-%A_%a.out
#SBATCH --error=/media/nthuy08/results/slurm-%x-%A_%a.err

set -euo pipefail

REPO_ROOT=/media/nthuy08/mergebench2
WUDI_DIR="$REPO_ROOT/merging/wudi"
ACTIVATE_ENV_SCRIPT="$REPO_ROOT/scripts/activate_fit_env.sh"
MAIN_SCRIPT="$WUDI_DIR/main_gemma.py"
PUBLISH_SCRIPT="$WUDI_DIR/hf_publish.sh"
OUTPUT_ROOT=/media/nthuy08/outs
HF_NAMESPACE=tuanpasg

WUDI_ITERS=(5 10 15 25 200)
ARRAY_TASK_ID="${SLURM_ARRAY_TASK_ID:?This script must be submitted with sbatch}"

if (( ARRAY_TASK_ID < 0 || ARRAY_TASK_ID >= ${#WUDI_ITERS[@]} )); then
  echo "Invalid SLURM_ARRAY_TASK_ID: $ARRAY_TASK_ID" >&2
  exit 2
fi

for required_file in "$ACTIVATE_ENV_SCRIPT" "$MAIN_SCRIPT" "$PUBLISH_SCRIPT"; do
  if [[ ! -f "$required_file" ]]; then
    echo "Required file not found: $required_file" >&2
    exit 1
  fi
done

# Load Faculty GPU paths, Conda integration, Hugging Face credentials, and
# node-local temporary-directory settings.
source "$ACTIVATE_ENV_SCRIPT"
conda activate wudi

WUDI_ITER="${WUDI_ITERS[$ARRAY_TASK_ID]}"
MODEL_NAME="wudi_ta_gemma_fp32_1_iter_${WUDI_ITER}"
OUTPUT_DIR="$OUTPUT_ROOT/$MODEL_NAME"
HF_REPO_ID="$HF_NAMESPACE/$MODEL_NAME"
START_TIME="$(date +%s)"

report_total_time() {
  local exit_code=$?
  local end_time elapsed
  end_time="$(date +%s)"
  elapsed=$((end_time - START_TIME))
  echo "Total merge-and-publish time: ${elapsed} seconds"
  exit "$exit_code"
}
trap report_total_time EXIT

mkdir -p "$OUTPUT_ROOT"
cd "$WUDI_DIR"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TOKENIZERS_PARALLELISM=true

echo "Start time:           $(date --iso-8601=seconds)"
echo "Slurm job ID:         ${SLURM_JOB_ID:-not-running-under-slurm}"
echo "Slurm array task ID:  $ARRAY_TASK_ID"
echo "Node:                 $(hostname)"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-not-set}"
echo "Conda environment:    ${CONDA_DEFAULT_ENV:-not-set}"
echo "WUDI iteration count: $WUDI_ITER"
echo "Output directory:     $OUTPUT_DIR"
echo "Hugging Face repo:    $HF_REPO_ID"

nvidia-smi
python3 --version

python3 "$MAIN_SCRIPT" \
  --out "$OUTPUT_DIR" \
  --merge_method wudi_merge \
  --wudi_iter "$WUDI_ITER" \
  --wudi_alpha 1 \
  --wudi_weight_decay 0.0 \
  --wudi_device cuda \
  --exclude ".*embed.*" ".*lm_head.*"

python3 "$PUBLISH_SCRIPT" \
  --repo_id "$HF_REPO_ID" \
  --folder_path "$OUTPUT_DIR"

echo "End time:             $(date --iso-8601=seconds)"

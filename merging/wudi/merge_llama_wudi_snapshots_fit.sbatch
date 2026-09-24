#!/usr/bin/env bash

#SBATCH --job-name=wudi-llama-snapshots
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=/media/nthuy08/results/slurm-%x-%j.out
#SBATCH --error=/media/nthuy08/results/slurm-%x-%j.err

# Create /media/nthuy08/results before submission so Slurm can open its logs.
# Override REPO_ROOT, OUTPUT_DIR, SNAPSHOT_DIR, WUDI_ALPHA as needed.
# Use separate output/snapshot directories for each WUDI or TA-WUDI run.
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/media/nthuy08/mergebench2}"
OUTPUT_DIR="${OUTPUT_DIR:-/media/nthuy08/outs/wudi_llama_iter300}"
SNAPSHOT_DIR="${SNAPSHOT_DIR:-/media/nthuy08/outs/wudi_llama_fp32_trajectory}"
WUDI_ALPHA="${WUDI_ALPHA:-0}"
MAIN_SCRIPT="$REPO_ROOT/merging/wudi/main.py"
ACTIVATE_ENV_SCRIPT="$REPO_ROOT/scripts/activate_fit_env.sh"

for required_file in "$ACTIVATE_ENV_SCRIPT" "$MAIN_SCRIPT"; do
  if [[ ! -f "$required_file" ]]; then
    echo "Required file not found: $required_file" >&2
    exit 1
  fi
done
if [[ -e "$SNAPSHOT_DIR" ]]; then
  echo "Snapshot directory must not already exist: $SNAPSHOT_DIR" >&2
  exit 1
fi

source "$ACTIVATE_ENV_SCRIPT"
conda activate wudi
cd "$REPO_ROOT/merging/wudi"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1

echo "Job: ${SLURM_JOB_ID:-interactive}; node: $(hostname)"
echo "Model output: $OUTPUT_DIR"
echo "Snapshots: $SNAPSHOT_DIR; alpha: $WUDI_ALPHA"

python3 -u "$MAIN_SCRIPT" \
  --out "$OUTPUT_DIR" \
  --merge_method wudi_merge --dtype bfloat16 --scaling 1 \
  --wudi_iter 300 --wudi_lr 1e-5 --wudi_weight_decay 0 \
  --wudi_alpha "$WUDI_ALPHA" --wudi_device cuda \
  --exclude '.*embed.*' '.*lm_head.*' \
  --wudi_snapshot_dir "$SNAPSHOT_DIR"

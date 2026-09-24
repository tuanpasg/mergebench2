#!/usr/bin/env bash

#SBATCH --job-name=wudi-e2-fp32
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=/media/nthuy08/results/slurm-%x-%j.out
#SBATCH --error=/media/nthuy08/results/slurm-%x-%j.err

# Create /media/nthuy08/results before sbatch (Slurm opens logs before this runs).
# Submit from the repository root:
#   sbatch merging/wudi/wudi_e2_fp32_analysis_fit.sbatch
# Optional environment overrides: REPO_ROOT, SNAPSHOT_DIR, OUTPUT_DIR.
# Additional analysis arguments can be passed after the sbatch script filename.
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/media/nthuy08/mergebench2}"
SNAPSHOT_DIR="${SNAPSHOT_DIR:-/media/nthuy08/outs/wudi_ta_gemma_fp32_trajectory}"
OUTPUT_DIR="${OUTPUT_DIR:-/media/nthuy08/results/e5_gemma_fp32}"
ANALYSIS_SCRIPT="$REPO_ROOT/merging/wudi/wudi_e2_fp32_analysis.py"
ACTIVATE_ENV_SCRIPT="$REPO_ROOT/scripts/activate_fit_env.sh"

for required_file in "$ACTIVATE_ENV_SCRIPT" "$ANALYSIS_SCRIPT" "$SNAPSHOT_DIR/manifest.json"; do
  if [[ ! -f "$required_file" ]]; then
    echo "Required file not found: $required_file" >&2
    exit 1
  fi
done

source "$ACTIVATE_ENV_SCRIPT"
conda activate wudi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export NUMEXPR_NUM_THREADS="$OMP_NUM_THREADS"
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1

# All inputs are local FP32 snapshots; the analysis runs on CPU.
mkdir -p "$OUTPUT_DIR"
cd "$REPO_ROOT/merging/wudi"

START_TIME="$(date +%s)"
report_exit() {
  local exit_code=$?
  echo "Exit code: $exit_code; elapsed: $(( $(date +%s) - START_TIME )) seconds"
  exit "$exit_code"
}
trap report_exit EXIT

echo "Start: $(date --iso-8601=seconds)"
echo "Job: ${SLURM_JOB_ID:-interactive}; node: $(hostname)"
echo "Conda: ${CONDA_DEFAULT_ENV:-unset}; CPUs: $OMP_NUM_THREADS"
echo "Snapshots: $SNAPSHOT_DIR"
echo "Output: $OUTPUT_DIR"

python3 -u "$ANALYSIS_SCRIPT" "$SNAPSHOT_DIR" --output-dir "$OUTPUT_DIR" "$@"

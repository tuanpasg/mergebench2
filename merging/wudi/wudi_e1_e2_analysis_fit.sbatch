#!/usr/bin/env bash

#SBATCH --job-name=wudi-e1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=/media/nthuy08/results/slurm-%x-%j.out
#SBATCH --error=/media/nthuy08/results/slurm-%x-%j.err

set -euo pipefail

# All values below can be overridden at submission time with
#   sbatch --export=ALL,NAME=value .../wudi_e1_e2_analysis_fit.sbatch
REPO_ROOT="${REPO_ROOT:-/media/nthuy08/mergebench2}"
WUDI_DIR="$REPO_ROOT/merging/wudi"
ANALYSIS_SCRIPT="$WUDI_DIR/wudi_e1_analysis.py"
ACTIVATE_ENV_SCRIPT="$REPO_ROOT/scripts/activate_fit_env.sh"

FAMILY="${FAMILY:-gemma-2-2b}"
if [[ "$FAMILY" != "llama-3.2-3b" && "$FAMILY" != "gemma-2-2b" ]]; then
  echo "Unsupported FAMILY: $FAMILY (expected llama-3.2-3b or gemma-2-2b)" >&2
  exit 2
fi

OUTPUT_DIR="${OUTPUT_DIR:-/media/nthuy08/results/wudi_e1/${FAMILY}}"

for required_file in "$ACTIVATE_ENV_SCRIPT" "$ANALYSIS_SCRIPT"; do
  if [[ ! -f "$required_file" ]]; then
    echo "Required file not found: $required_file" >&2
    exit 1
  fi
done

# Reuse the established Faculty GPU Conda/cache configuration. The analysis is
# CPU/memory bound, so this job intentionally does not request a GPU.
source "$ACTIVATE_ENV_SCRIPT"
conda activate wudi

mkdir -p "$OUTPUT_DIR"
cd "$WUDI_DIR"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"
export TOKENIZERS_PARALLELISM=false
export MPLBACKEND=Agg

START_TIME="$(date +%s)"
report_total_time() {
  local exit_code=$?
  local end_time elapsed
  end_time="$(date +%s)"
  elapsed=$((end_time - START_TIME))
  echo "Total E1 analysis time: ${elapsed} seconds"
  exit "$exit_code"
}
trap report_total_time EXIT

python3 -c \
  'import matplotlib, numpy, pandas, safetensors, scipy, torch; from huggingface_hub import snapshot_download; print("Python dependencies: OK")'

ANALYSIS_ARGS=(
  --family "$FAMILY"
  --output-dir "$OUTPUT_DIR"
)

if [[ -n "${LAYERS:-}" ]]; then
  ANALYSIS_ARGS+=(--layers "$LAYERS")
fi
if [[ -n "${MODULES:-}" ]]; then
  ANALYSIS_ARGS+=(--modules "$MODULES")
fi
if [[ -n "${MAX_KEYS:-}" ]]; then
  ANALYSIS_ARGS+=(--max-keys "$MAX_KEYS")
fi
if [[ "${PLOT_ALL_SPECTRA:-0}" == "1" ]]; then
  ANALYSIS_ARGS+=(--plot-all-spectra)
fi

echo "Start time:           $(date --iso-8601=seconds)"
echo "Slurm job ID:         ${SLURM_JOB_ID:-not-running-under-slurm}"
echo "Node:                 $(hostname)"
echo "CPUs per task:        ${SLURM_CPUS_PER_TASK:-unknown}"
echo "Conda environment:    ${CONDA_DEFAULT_ENV:-not-set}"
echo "Model family:         $FAMILY"
echo "Analysis output:      $OUTPUT_DIR"
echo "Selected layers:      ${LAYERS:-auto (five depth-spaced layers)}"
echo "Selected modules:     ${MODULES:-script defaults}"

python3 "$ANALYSIS_SCRIPT" "${ANALYSIS_ARGS[@]}"

echo "End time:             $(date --iso-8601=seconds)"

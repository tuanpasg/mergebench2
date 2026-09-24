#!/bin/bash
set -euo pipefail  # safer

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 MODEL OUTPUT_PATH" >&2
  exit 2
fi

MODEL="$1"
OUTPUT_PATH="$2"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Load the permanent FIT paths, Conda integration, and node-local TMPDIR.
source "$SCRIPT_DIR/activate_fit_env.sh"

# A Slurm wrapper may stage the Hugging Face dataset cache on node-local
# storage.  Apply this override after activate_fit_env.sh, which otherwise
# points HF_HOME back to the persistent /media cache.
if [[ -n "${EVAL_HF_HOME:-}" ]]; then
  export HF_HOME="$EVAL_HF_HOME"
  export HF_HUB_CACHE="${EVAL_HF_HUB_CACHE:-$HF_HOME/hub}"
  export HF_DATASETS_CACHE="${EVAL_HF_DATASETS_CACHE:-$HF_HOME/datasets}"
  export HF_ASSETS_CACHE="${EVAL_HF_ASSETS_CACHE:-$HF_HOME/assets}"
  mkdir -p "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$HF_ASSETS_CACHE"
fi

EVAL_START_TIME="$(date +%s)"
report_total_time() {
  local exit_code=$?
  local eval_end_time elapsed
  eval_end_time="$(date +%s)"
  elapsed=$((eval_end_time - EVAL_START_TIME))
  echo "Total evaluating time: ${elapsed} seconds"
  exit "$exit_code"
}
trap report_total_time EXIT

echo "MODEL:        $MODEL"
echo "OUTPUT_PATH:  $OUTPUT_PATH"
echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-not-running-under-slurm}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-not-set}"
echo "HF_HOME:      $HF_HOME"

# Normalize OUTPUT_PATH to absolute (optional but safer)
OUTPUT_PATH="$(readlink -f "$OUTPUT_PATH")"
mkdir -p "$OUTPUT_PATH"

conda --version

# Slurm owns CUDA_VISIBLE_DEVICES. The allocated GPU is cuda:0 inside the job.
DEVICE="cuda:0"

conda activate lmeval

# Math (GSM8K)
lm_eval --model hf \
  --model_args "pretrained=$MODEL" \
  --tasks gsm8k_cot \
  --device "$DEVICE" \
  --batch_size 16 \
  --output_path "$OUTPUT_PATH"

# Instruction (IFEval)
lm_eval --model hf \
  --model_args "pretrained=$MODEL" \
  --tasks ifeval \
  --device "$DEVICE" \
  --batch_size 8 \
  --output_path "$OUTPUT_PATH"

# Generalization Retention (MMLU subset)
lm_eval --model hf \
  --model_args "pretrained=$MODEL" \
  --tasks mmlu \
  --device "$DEVICE" \
  --batch_size 4 \
  --output_path "$OUTPUT_PATH" \
  --num_fewshot 5

conda deactivate

# BigCode eval
conda activate bigcode

LOCAL_TMP="$TMPDIR/bigcode"

mkdir -p "$LOCAL_TMP"
chmod 700 "$LOCAL_TMP"

export TMPDIR="$LOCAL_TMP"
export TMP="$LOCAL_TMP"
export TEMP="$LOCAL_TMP"

BIGCODE_DIR="$HOME/bigcode-evaluation-harness"
if [[ ! -f "$BIGCODE_DIR/main.py" ]]; then
  echo "BigCode harness not found at: $BIGCODE_DIR" >&2
  exit 1
fi
cd "$BIGCODE_DIR"

BIGCODE_OUTPUT_PATH="$OUTPUT_PATH/${MODEL//\//__}"
echo "BigCode OUTPUT_PATH: $BIGCODE_OUTPUT_PATH"
mkdir -p "$BIGCODE_OUTPUT_PATH"

# A100 supports BF16; V100 and older GPUs fall back to FP16.
if python -c 'import torch; raise SystemExit(0 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 1)'; then
  BIGCODE_PRECISION="bf16"
else
  BIGCODE_PRECISION="fp16"
fi
echo "BigCode precision: $BIGCODE_PRECISION"

accelerate launch \
  --num_processes 1 \
  --num_machines 1 \
  --mixed_precision no \
  --dynamo_backend no \
  main.py \
  --model "$MODEL" \
  --max_length_generation 512 \
  --precision "$BIGCODE_PRECISION" \
  --tasks humanevalplus \
  --temperature 0.2 \
  --n_samples 10 \
  --batch_size 10 \
  --allow_code_execution \
  --save_generations \
  --save_generations_path "$BIGCODE_OUTPUT_PATH/generations.json" \
  --metric_output_path "$BIGCODE_OUTPUT_PATH/code_eval.json" \
  --use_auth_token

cd ..
conda deactivate

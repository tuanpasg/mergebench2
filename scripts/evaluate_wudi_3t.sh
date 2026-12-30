#!/usr/bin/env bash
set -euo pipefail

root=${1:-/workspace/outs}
script_dir=$(dirname "$0")
status=0

for model in wudi_ta_gemma_fp32_0.1_iter_300 \
             wudi_ta_gemma_fp32_1_iter_300_anchor_0 \
             wudi_ta_gemma_fp32_cfs; do
  if ! bash "$script_dir/evaluate_3t.sh" "$root/$model" 0 /workspace/results; then
    echo "Evaluation failed: $model" >&2
    status=1
  fi
done

exit "$status"

#!/bin/bash

# Initialize conda for this shell
CONDA_BIN=""
if command -v conda >/dev/null 2>&1; then
  CONDA_BIN="$(command -v conda)"
elif [ -x "/opt/miniforge3/bin/conda" ]; then
  CONDA_BIN="/opt/miniforge3/bin/conda"
elif [ -x "$HOME/miniconda3/bin/conda" ]; then
  CONDA_BIN="$HOME/miniconda3/bin/conda"
fi
CONDA_BASE="$("$CONDA_BIN" info --base)"
echo "[setup_eval] Sourcing conda from: $CONDA_BASE"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda --version

conda create -y -n wudi python=3.10.9
conda activate wudi 

cd /workspace/
git clone https://github.com/tuanpasg/wudi-merging-llama.git

cd /workspace/wudi-merging-llama/llama
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

cd /workspace/wudi-merging-llama/nlp_roberta/llama

# truly close-form solution wudi
python3 main.py \
 --out /workspace/outs/wudi_cfs_e_7\
 --merge_method wudi_merge \
 --wudi_warm_start \
 --wudi_iter 0 \
 --wudi_cfs_ridge 1e-7\
 --wudi_device cuda \
 --exclude ".*embed.*" ".*lm_head.*"

python3 main.py \
 --out /workspace/outs/wudi_warm_start_200 \
 --merge_method wudi_merge \
 --wudi_warm_start \
 --wudi_iter 200 \
 --wudi_device cuda \
 --exclude ".*embed.*" ".*lm_head.*"

# ADAM-WUDI 
python3 main.py \
 --out /workspace/outs/wudi_300 \
 --merge_method wudi_merge \
 --wudi_iter 300 \
 --wudi_device cuda \
 --exclude ".*embed.*" ".*lm_head.*"

# NEW TA-ADAM_WUDI
python3 main.py \
 --out /workspace/outs/wudi_ta_1 \
 --merge_method wudi_merge \
 --wudi_iter 300 \
 --wudi_alpha 1 \
 --wudi_weight_decay 0.0 \
 --wudi_device cuda \
 --exclude ".*embed.*" ".*lm_head.*"

# NEW TA-ADAM_WUDI GEMMA
python3 main_gemma.py \
 --out /workspace/outs/wudi_ta_gemma_fp32_0.1_iter_300 \
 --merge_method wudi_merge \
 --wudi_iter 300 \
 --wudi_alpha 0.1 \
 --wudi_weight_decay 0.0 \
 --wudi_device cuda \
 --exclude ".*embed.*" ".*lm_head.*"

# TA-WUDI-CFS GEMMA 
python3 main_gemma.py \
 --out /workspace/outs/wudi_ta_gemma_fp32_cfs \
 --merge_method wudi_merge \
 --wudi_device cuda \
 --exclude ".*embed.*" ".*lm_head.*"\
 --wudi_warm_start \
 --wudi_alpha 1.0 \
 --wudi_cfs_ridge 0

python3 main.py \
 --out /workspace/outs/wudi_test \
 --merge_method wudi_merge \
 --wudi_device cuda \
 --exclude ".*embed.*" ".*lm_head.*"

python3 main.py \
 --out /workspace/outs/wudi_last_21_layers \
 --merge_method selective_wudi_merge \
 --wudi_variant wudi_last_21_layers\
 --scaling 1 \
 --wudi_device cuda \
 --exclude ".*embed.*" ".*lm_head.*"

 python3 main.py \
 --out /workspace/outs/wudi_sparsed_0.8 \
 --merge_method sparsed_wudi_merge \
 --wudi_K 0.8 \
 --scaling 1 \
 --wudi_device cuda \
 --exclude ".*embed.*" ".*lm_head.*"

  python3 main.py \
 --out /workspace/outs/wudi_sparsed_dare_0.9 \
 --merge_method sparsed_wudi_merge \
 --wudi_sparsify_variant dare_sparsify \
 --wudi_K 0.9 \
 --scaling 1 \
 --wudi_device cuda \
 --exclude ".*embed.*" ".*lm_head.*"

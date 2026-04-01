#!/bin/bash
# Run all TimeVLM experiments sequentially
# Usage: nohup bash run_all.sh > run_all.log 2>&1 &

cd /home/md531-4080/Desktop/essay_imple/ICML25-TimeVLM
source ~/miniconda3/etc/profile.d/conda.sh
conda activate Time-VLM
export TOKENIZERS_PARALLELISM=false

echo "=== [$(date)] Starting long-term 1.0p ==="
bash ./scripts/TimeVLM_long_1.0p.sh
echo "=== [$(date)] Finished long-term 1.0p ==="

echo "=== [$(date)] Starting long-term 0.1p ==="
bash ./scripts/TimeVLM_long_0.1p.sh
echo "=== [$(date)] Finished long-term 0.1p ==="

echo "=== [$(date)] Starting short-term ==="
bash ./scripts/TimeVLM_short.sh
echo "=== [$(date)] Finished short-term ==="

echo "=== [$(date)] Starting transfer ==="
bash ./scripts/TimeVLM_transfer.sh
echo "=== [$(date)] Finished transfer ==="

echo "=== [$(date)] ALL EXPERIMENTS DONE ==="

#!/usr/bin/env bash
# Task 2 (AIIRLab Fusion3 baseline): DeBERTa, Qwen, Llama, then the union, on a GPU machine
# without SLURM, e.g. ant. Needs ~16-24 GB of GPU memory.
# Run inside tmux:   bash bin/run_task2.sh dev      (or: test, for final numbers only)
# Log: logs/task2_<split>_<time>.log
set -euo pipefail
cd "$(dirname "$0")/.."
SPLIT=${1:-dev}
PY=${PYTHON:-python}
export HF_HOME=${HF_HOME:-$PWD/.hf_cache}
# Task 2 data: data/task2/ (README layout), or straight in data/ (task2_train_files_2026/ there)
if [ -z "${COLIEE_TASK2:-}" ] && [ ! -d data/task2 ] && [ -d data/task2_train_files_2026 ]; then
  export COLIEE_TASK2=data
fi
mkdir -p logs
LOG=logs/task2_${SPLIT}_$(date +%Y%m%d_%H%M).log

# Llama is gated: fail now, not after hours of DeBERTa + Qwen training
"$PY" - <<'PY' || { echo "Hugging Face login or Llama licence missing: see README > Hugging Face"; exit 1; }
from huggingface_hub import hf_hub_download   # a tiny file; only works once access is granted
hf_hub_download("meta-llama/Llama-3.1-8B-Instruct", "config.json")
PY

run() { echo "== $(date '+%F %T') $*"; "$PY" -m "$@"; }

{
  echo "task2 data: ${COLIEE_TASK2:-data/task2}"
  run src.task2.nli        --split "$SPLIT"
  run src.task2.llm_scorer --model qwen  --split "$SPLIT"
  run src.task2.llm_scorer --model llama --split "$SPLIT"
  run src.task2.fusion3    --split "$SPLIT"
  echo "== $(date '+%F %T') done: scores in runs/task2/scores/, fused predictions in runs/task2/"
} 2>&1 | tee -a "$LOG"

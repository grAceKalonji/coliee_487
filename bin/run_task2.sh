#!/usr/bin/env bash
# Task 2 (Fusion3-4B: AIIRLab Fusion3 with models under the 4B limit): DeBERTa, Qwen3-4B,
# Phi-3.5-mini, then the union, on a GPU machine without SLURM, e.g. ant. ~16-24 GB GPU memory.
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

# fail now, not after hours of training: pinned transformers + both models reachable
"$PY" - <<'PY' || { echo "Setup problem: see README > Setup (pinned versions, Hugging Face)"; exit 1; }
import transformers
assert transformers.__version__ == "4.51.3", f"transformers {transformers.__version__}, need 4.51.3"
from huggingface_hub import hf_hub_download
for m in ("Qwen/Qwen3-4B", "microsoft/Phi-3.5-mini-instruct"):
    hf_hub_download(m, "config.json")
PY

run() { echo "== $(date '+%F %T') $*"; "$PY" -m "$@"; }

{
  echo "task2 data: ${COLIEE_TASK2:-data/task2}"
  run src.task2.nli        --split "$SPLIT"
  run src.task2.llm_scorer --model qwen3 --split "$SPLIT"
  run src.task2.llm_scorer --model phi   --split "$SPLIT"
  run src.task2.fusion3    --split "$SPLIT" --models qwen3 phi deberta
  echo "== $(date '+%F %T') done: scores in runs/task2/scores/, fused predictions in runs/task2/"
} 2>&1 | tee -a "$LOG"

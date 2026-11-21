#!/usr/bin/env bash
# Task 1 improvements, after bin/run_task1.sh: 1c LambdaMART + dev-tuned cutoffs (CPU), then
# 1b Qwen3-Reranker-4B (GPU). Dev always runs first: it chooses every setting that test reuses.
# Run inside tmux:   bash bin/run_task1_improve.sh        Log: logs/task1_improve_<time>.log
# Reranker scores are cached as they are made, so a crashed run can simply be started again.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
export HF_HOME=${HF_HOME:-$PWD/.hf_cache}
export PYTHONUNBUFFERED=1
mkdir -p logs
LOG=logs/task1_improve_$(date +%Y%m%d_%H%M).log

# fail now, not after hours: pinned transformers + reranker reachable
"$PY" - <<'PY' || { echo "Setup problem: see README > Setup (pinned versions, Hugging Face)"; exit 1; }
import transformers
assert transformers.__version__ == "4.51.3", f"transformers {transformers.__version__}, need 4.51.3"
from huggingface_hub import hf_hub_download
hf_hub_download("Qwen/Qwen3-Reranker-4B", "config.json")
PY

run() { echo "== $(date '+%F %T') $*"; "$PY" -m "$@"; }

{
  run src.jnlp.ltr --split dev                        # CPU: LambdaMART + tuned cutoffs for RF and LTR
  run src.jnlp.ltr --split test
  run src.jnlp.llm_rerank --split dev --limit 5       # GPU smoke test: fails in minutes, not hours
  run src.jnlp.llm_rerank --split dev                 # GPU: score + tune w and the cutoff on dev
  run src.jnlp.llm_rerank --split dev --base ltr      # CPU: reuses the cached reranker scores
  run src.jnlp.llm_rerank --split test
  run src.jnlp.llm_rerank --split test --base ltr
  echo "== $(date '+%F %T') done: results in runs/jnlp/results_{dev,test}_tuned.json"
} 2>&1 | tee -a "$LOG"

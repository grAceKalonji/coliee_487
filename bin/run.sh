#!/usr/bin/env bash
# Reproduce our results (Linux or macOS). Run after bash bin/install.sh, from anywhere, inside tmux.
#
#   bash bin/run.sh          everything (needs a Linux NVIDIA GPU, ~16-24 GB; many hours)
#   bash bin/run.sh task1    Task 1: JNLP baseline, then 1b reranker + 1c LambdaMART, significance
#   bash bin/run.sh task2    Task 2: Fusion3-4B on dev and test, then 2b merge rule, significance
#   bash bin/run.sh cpu      no GPU needed (works on a Mac): unit tests, Task 2 lexical reference
#                            model, Task 1 text extraction
#
# Options: PROMPTED=1 also runs the instructor's notebook at scale (Qwen3-4B zero/one-shot, hours).
# Finished stages are skipped, so a stopped run can be started again. Logs: logs/.
set -euo pipefail
cd "$(dirname "$0")/.."
WHAT=${1:-all}

if [ -z "${VIRTUAL_ENV:-}" ] && [ -f .venv/bin/activate ]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi
export PYTHON=${PYTHON:-python}
export HF_HOME=${HF_HOME:-$PWD/.hf_cache}
export PYTHONUNBUFFERED=1
# Task 2 data: data/task2/ by default, or straight in data/
if [ -z "${COLIEE_TASK2:-}" ] && [ ! -d data/task2 ] && [ -d data/task2_train_files_2026 ]; then
  export COLIEE_TASK2=data
fi

step() { echo; echo "== $(date '+%F %T') $*"; "$PYTHON" -m "$@"; }

need_gpu() {
  "$PYTHON" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null || {
    echo "This part needs a Linux machine with an NVIDIA GPU (CUDA), e.g. ant."
    echo "Without one, run:  bash bin/run.sh cpu"
    exit 1
  }
}

task1() {
  need_gpu
  bash bin/run_task1.sh                         # baseline: extract, T5, embeddings, pairs, RF (dev, test)
  bash bin/run_task1_improve.sh                 # 1c LambdaMART + tuned cutoffs, 1b Qwen3-Reranker-4B
  step src.jnlp.significance --split dev
  step src.jnlp.significance --split test
  step src.jnlp.analyze --split dev             # failure analysis of the baseline
}

task2() {
  need_gpu
  bash bin/run_task2.sh dev                     # Fusion3-4B: DeBERTa, Qwen3-4B, Phi-3.5-mini, union
  bash bin/run_task2.sh test
  step src.task2.fusion_tuned --split dev       # 2b: pick the merge rules on dev / dev_multi (CPU)
  step src.task2.fusion_tuned --split test      # apply once + significance tests
  step src.task2.analyze --split dev
  step src.task2.analyze --split test
  if [ "${PROMPTED:-0}" = 1 ]; then
    step src.task2.prompted --split dev --limit 3   # smoke test, saves nothing
    step src.task2.prompted --split dev
    step src.task2.prompted --split test
  fi
}

cpu() {
  step unittest discover tests
  step src.task2.run                            # Task 2 lexical reference: dev, dev_multi
  step src.task2.run --test
  [ -f data/processed/jnlp/cases_test.pkl ] || step src.jnlp.extract
}

mkdir -p logs
case "$WHAT" in
  all)   task1; task2; step src.paper_numbers --split test ;;
  task1) task1 ;;
  task2) task2 ;;
  cpu)   cpu ;;
  *)     echo "usage: bash bin/run.sh [all|task1|task2|cpu]"; exit 2 ;;
esac

echo
echo "== $(date '+%F %T') finished '$WHAT'. Results:"
for f in runs/jnlp/results_test.json runs/jnlp/results_test_tuned.json runs/jnlp/significance_test.json \
         runs/task2/significance_task2_test.json runs/task2/tuned_fusion.json runs/paper_numbers_test.json; do
  [ -f "$f" ] && echo "  $f"
done
echo "  (numbers are compared with the README's Results tables)"

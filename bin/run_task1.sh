#!/usr/bin/env bash
# Task 1 (JNLP baseline): every stage in order on a GPU machine without SLURM, e.g. ant.
# Run inside tmux from anywhere:   bash bin/run_task1.sh
# Stages already done are skipped (delete their output to redo one). Log: logs/task1_<time>.log
# Options (environment variables):
#   FULL_POOL=1   also build + score the full dev pool (no dev answers used, see src/jnlp/pairs.py)
#   SKIP_TEST=1   stop after the dev results (test labels are for final numbers only)
#   PYTHON=...    python to use (default: python from the active venv)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
export HF_HOME=${HF_HOME:-$PWD/.hf_cache}
OUT=data/processed/jnlp
mkdir -p logs
LOG=logs/task1_$(date +%Y%m%d_%H%M).log

run() { echo "== $(date '+%F %T') $*"; "$PY" -m "$@"; }

{
  [ -f "$OUT/cases_test.pkl" ]            || run src.jnlp.extract
  [ -f checkpoints/jnlp/t5/config.json ]  || run src.jnlp.t5
  [ -f "$OUT/neural_test.pkl" ]           || run src.jnlp.neural
  for pool in train dev test; do
    [ -f "$OUT/pairs_$pool.pkl" ]         || run src.jnlp.pairs --pool "$pool"
  done
  run src.jnlp.model --split dev
  if [ "${FULL_POOL:-0}" = 1 ]; then
    [ -f "$OUT/pairs_dev_full.pkl" ]      || run src.jnlp.pairs --pool dev --full-pool
    run src.jnlp.model --split dev --full-pool
  fi
  [ "${SKIP_TEST:-0}" = 1 ] || run src.jnlp.model --split test
  echo "== $(date '+%F %T') done: results in runs/jnlp/"
} 2>&1 | tee -a "$LOG"

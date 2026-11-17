#!/bin/bash
# JNLP reproduction (COLIEE 2026 Task 1 baseline) on the university GPU.
# Submit from the repo root, giving our cluster's GPU partition and account:
#   sbatch -p <gpu-partition> -A <account> slurm/task1_jnlp.sbatch
# Needs on the cluster: data/task1_* (COLIEE files) and data/umnlp/t5_train_data.csv
# (UMNLP's T5 examples, MIT, from github.com/dzcurran/COLIEE_2024_Task1 files/).
# Stages already done are skipped; delete their output to redo one.
#SBATCH --job-name=t1-jnlp
#SBATCH --gres=gpu:1                 # ~8 GB GPU memory is enough (t5-base, mpnet, xlm-roberta)
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G                    # train embeddings are a few GB in memory
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
# module load cuda/<version>          # if the cluster uses environment modules
source .venv/bin/activate
export HF_HOME=${HF_HOME:-$PWD/.hf_cache}
OUT=data/processed/jnlp

[ -f $OUT/cases_test.pkl ]    || python -m src.jnlp.extract
[ -f checkpoints/jnlp/t5/config.json ] || python -m src.jnlp.t5
[ -f $OUT/neural_test.pkl ]   || python -m src.jnlp.neural
for pool in train dev test; do
  [ -f $OUT/pairs_$pool.pkl ] || python -m src.jnlp.pairs --pool $pool
done
python -m src.jnlp.model --split dev
python -m src.jnlp.model --split test

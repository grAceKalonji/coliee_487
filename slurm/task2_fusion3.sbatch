#!/bin/bash
# Fusion3 reproduction (COLIEE 2026 Task 2 baseline) on the university GPU.
# Submit from the repo root, giving our cluster's GPU partition and account:
#   sbatch -p <gpu-partition> -A <account> slurm/task2_fusion3.sbatch dev
# Find them with:  sinfo -s   (partitions)   and   sacctmgr show assoc user=$USER format=account,partition
# Leave out -A if the cluster has no accounts. Add --gres=gpu:<type>:1 to ask for a specific GPU.
#SBATCH --job-name=t2-fusion3
#SBATCH --gres=gpu:1                 # needs ~16-24 GB GPU memory (8B model, 4-bit QLoRA)
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
SPLIT=${1:-dev}                       # dev = train split -> dev cases; test = all train -> 2026 test

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
# module load cuda/<version>          # if the cluster uses environment modules
source .venv/bin/activate
export HF_HOME=${HF_HOME:-$PWD/.hf_cache}   # model downloads
# export HF_TOKEN=...                 # needed for meta-llama/Llama-3.1-8B-Instruct (gated); better: huggingface-cli login once

python -m src.task2.nli        --split "$SPLIT"
python -m src.task2.llm_scorer --model qwen  --split "$SPLIT"
python -m src.task2.llm_scorer --model llama --split "$SPLIT"
python -m src.task2.fusion3    --split "$SPLIT"

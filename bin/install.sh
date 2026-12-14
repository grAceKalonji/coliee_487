#!/usr/bin/env bash
# One-time setup on Linux or macOS.
#   Linux + NVIDIA GPU (e.g. ant): everything, including the GPU stages.
#   macOS, or Linux without a GPU: installs everything that runs there; the QLoRA / reranker
#   stages need a Linux NVIDIA GPU (bitsandbytes 4-bit is CUDA-only, so it is skipped on macOS).
#   bash bin/install.sh            everything: venv, PyTorch, packages, spaCy model, UMNLP T5 data
#   CPU_ONLY=1 bash bin/install.sh  only the CPU packages + unit tests (no model code)
# Then put the COLIEE data under data/ (README > Setup) and run:  bash bin/run.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}

echo "== Python"
"$PY" - <<'PY' || { echo "Need Python 3.10 or newer (set PYTHON=/path/to/python3.x)"; exit 1; }
import sys
assert sys.version_info >= (3, 10), sys.version
print(sys.version.split()[0])
PY

echo "== Virtual environment (.venv)"
[ -d .venv ] || "$PY" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install -q --upgrade pip

OS=$(uname -s)
echo "== PyTorch ($OS)"
if [ "$OS" = Darwin ]; then
  pip install -q torch                          # macOS wheels: CPU / Apple GPU (no CUDA)
elif [ "${CPU_ONLY:-0}" != 1 ] && command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
  pip install -q torch                          # Linux wheels from PyPI include CUDA
else
  echo "no usable NVIDIA GPU (or CPU_ONLY=1): installing the CPU build"
  pip install -q torch --index-url https://download.pytorch.org/whl/cpu
fi

echo "== Packages"
pip install -q -r requirements.txt
if [ "${CPU_ONLY:-0}" != 1 ]; then
  if [ "$OS" = Darwin ]; then                   # bitsandbytes 4-bit needs CUDA
    grep -v '^bitsandbytes' requirements-gpu.txt > .venv/requirements-mac.txt
    pip install -q -r .venv/requirements-mac.txt
  else
    pip install -q -r requirements-gpu.txt
  fi
  python -m spacy download en_core_web_sm -q
fi

echo "== UMNLP proposition examples (MIT licence) -> data/umnlp/t5_train_data.csv"
mkdir -p data/umnlp
if [ ! -s data/umnlp/t5_train_data.csv ]; then
  curl -fsSL -o data/umnlp/t5_train_data.csv \
    https://raw.githubusercontent.com/dzcurran/COLIEE_2024_Task1/main/files/t5_train_data.csv \
    || echo "download failed: copy files/t5_train_data.csv from github.com/dzcurran/COLIEE_2024_Task1 by hand"
fi

echo "== Unit tests"
python -m unittest discover tests 2>&1 | tail -n 3

echo "== COLIEE data (licensed, not in the repo)"
missing=0
for p in data/task1_train_files_2026/cases data/task1_train_files_2026/clean_task1_train_labels_2026.json \
         data/task1_test_files_2026 data/task1_test_no_labels_2026.json data/task1_test_labels_2026.json; do
  if [ -e "$p" ]; then echo "  ok       $p"; else echo "  MISSING  $p"; missing=1; fi
done
T2=${COLIEE_TASK2:-data/task2}
[ -d "$T2" ] || { [ -d data/task2_train_files_2026 ] && T2=data; }
for p in "$T2/task2_train_files_2026" "$T2/task2_test_files_2026" "$T2/task2_test_labels_2026.json"; do
  if [ -e "$p" ]; then echo "  ok       $p"; else echo "  MISSING  $p"; missing=1; fi
done
[ "$missing" = 0 ] || echo "Put the missing COLIEE files in place (README > Setup) before bash bin/run.sh"

echo "== Done. Next: source .venv/bin/activate && bash bin/run.sh   (inside tmux: it takes hours)"

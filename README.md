# COLIEE 2026 Tasks 1 & 2: Legal Case Retrieval and Entailment

Given a query case (a Federal Court of Canada decision), find the earlier cases it cites ("noticed cases") from a pool of candidate cases. Everything runs in the terminal.

Team: Grace Kalonji, Jack Bergin

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Put the COLIEE files in `data/` (they are not in git):

```
data/
├── task1_train_files_2026/
│   ├── cases/                          # 7,708 .txt cases
│   └── clean_task1_train_labels_2026.json
├── task1_test_files_2026/              # 1,848 .txt cases
├── task1_test_labels_2026.json         # for final scoring only
└── task1_test_no_labels_2026.json
```

## Pipeline

Run from the repo root, in order:

```bash
python -m src.preprocess          # 1. clean cases, pull years and citation contexts, make the dev split
python -m src.bm25                # 2. baseline: BM25 over full text + filters
python -m src.citation_queries    # 3. BM25 using text around each <FRAGMENT_SUPPRESSED>
python -m src.rerank              # 4. combine rankings (RRF / LightGBM)
python -m src.cutoff              # 5. choose how many cases to return, write submission
python -m src.evaluate runs/<file>.json   # micro precision / recall / F1
```

Each stage reads the previous stage's output from `data/processed/` or `runs/`.

## Layout

```
src/        one file per pipeline stage
tests/      unit tests: python -m unittest discover tests
data/       COLIEE data + processed files (ignored)
runs/       rankings and submissions (ignored)
```

## Evaluation

Prepare and validate the Task 1 dev split without running unfinished preprocessing:

```bash
python -m src.validate_data
```

This checks training query and relevant-case files, saves the seed-2026 split in
`data/processed/split.json`, and writes counts to `runs/task1_data_audit.json`.
All training cases remain in the retrieval pool. Dev evaluation uses the saved
dev query IDs; missing predictions count as misses and unexpected query IDs are rejected.
An existing split with different contents is left unchanged and reported as an error.

The official COLIEE metric is **micro-averaged F1**: count true positives, false positives and false negatives over all queries, then compute precision, recall and F1 once. All tuning uses the dev split carved out of Train. Test labels are only used for final numbers.

## Task 1 baseline: JNLP 2026 reproduction (`src/jnlp`)

JNLP (COLIEE 2026, best F1 0.4126) builds on UMNLP's proposition framework
(Curran & Conway 2024, [code](https://github.com/dzcurran/COLIEE_2024_Task1), MIT).
We reimplement UMNLP's text processing and 26 pair features and add JNLP's changes:
BM25 candidate filter (top-500 train / top-200 test), positive oversampling,
RandomForest / XGBoost / ensemble.

Data: link the COLIEE Task 1 files under `data/` (paths in `src/preprocess.py`) and put
UMNLP's `files/t5_train_data.csv` at `data/umnlp/t5_train_data.csv`.

```bash
pip install -r requirements-gpu.txt && python -m spacy download en_core_web_sm
sbatch -p <gpu-partition> -A <account> slurm/task1_jnlp.sbatch      # all stages
# or one by one:
python -m src.jnlp.extract                # spaCy: paragraphs, citation sections, sentences
python -m src.jnlp.t5                     # [GPU] proposition model
python -m src.jnlp.neural                 # [GPU] propositions, English filter, embeddings
python -m src.jnlp.pairs --pool train     # also --pool dev, --pool test
python -m src.jnlp.model --split dev      # then --split test, once
```

## Task 2: Legal Case Entailment

Given a decision fragment and the paragraphs of a noticed case, return the paragraphs that entail it.
Code is in `src/task2/`. Data goes in `data/task2/` (or set `COLIEE_TASK2`):

```
data/task2/
├── task2_train_files_2026/{cases/, task2_train_labels_2026.json}
├── task2_test_files_2026/
└── task2_test_labels_2026.json      # final scoring only
```

**Baseline: Fusion3 reproduction** (AIIRLab, COLIEE 2026: QLoRA Llama-3.1-8B + Qwen2.5-7B
YES/NO scorers and a DeBERTa-v3 NLI cross-encoder, union of their selections). Needs a GPU:

```bash
pip install -r requirements-gpu.txt
sbatch slurm/task2_fusion3.sbatch dev     # trains + scores the 3 models, then fuses (fill in cluster values first)
python -m src.task2.fusion3 --split dev   # re-run fusion from saved scores, CPU is fine
```

`meta-llama/Llama-3.1-8B-Instruct` is gated: accept Meta's license on Hugging Face and log in first.
Scores are saved to `runs/task2/scores/<model>_<split>.json`.

**Lexical reference** (CPU only): BM25 + features -> LightGBM -> cutoff.

```bash
python -m src.task2.run           # reports dev and dev_multi
python -m src.task2.run --test    # final numbers on the 2026 test set
```

Train labels mix lists and comma-joined strings; `normalize_labels` turns them into lists.
The cutoff keeps paragraphs scoring at least `r` x the case's best score (at most `max_n`),
tuned on out-of-fold scores of the training cases. `dev_multi` holds dev cases with 2+ gold
paragraphs, because the 2026 test set averages 2.94 gold paragraphs per case versus 1.28 in train.

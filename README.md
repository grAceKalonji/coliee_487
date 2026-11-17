# COLIEE 2026: Legal Case Retrieval (Task 1) and Entailment (Task 2)

Team: Grace Kalonji, Jack Bergin

- **Task 1 — retrieval.** Given a Federal Court of Canada decision (the query), find the earlier
  cases it cites ("noticed cases") in a pool of candidate cases.
- **Task 2 — entailment.** Given a fragment of a decision and the paragraphs of a case it cites,
  find the paragraphs that support (entail) the fragment.

Both tasks are scored with **micro F1** (true/false positives and misses summed over all queries,
then precision, recall and F1 computed once).

**Approach.** For each task we reproduce a strong COLIEE 2026 system as our baseline, find where
it fails, and improve on it. Only open-source / open-weight models are used.

| Task | Baseline we reproduce | Its 2026 test F1 | 2026 winner |
|---|---|---|---|
| 1 | JNLP (on UMNLP's proposition features) — `src/jnlp/` | 0.4126 | NOWJ 0.4220 |
| 2 | AIIRLab Fusion3 (Llama + Qwen + DeBERTa) — `src/task2/` | 0.4706 | IAI 0.4899 |

---

## Contents

1. [Repository layout](#repository-layout)
2. [Setup](#setup)
3. [Task 1: JNLP baseline](#task-1-jnlp-baseline)
4. [Task 2: Fusion3 baseline](#task-2-fusion3-baseline)
5. [Running on the GPU cluster](#running-on-the-gpu-cluster)
6. [Evaluation rules](#evaluation-rules)
7. [Results so far](#results-so-far)
8. [References](#references)

---

## Repository layout

```
src/
├── jnlp/                 Task 1 baseline: JNLP reproduction (5 stages, see below)
├── task2/                Task 2: Fusion3 baseline + CPU lexical reference model
├── preprocess.py         Task 1 data paths, tokenizer, dev split   (shared)
├── evaluate.py           micro P / R / F1 scorer                   (shared)
├── validate_data.py      checks Task 1 files, writes the dev split
├── bm25.py, citation_queries.py, rerank.py, cutoff.py
│                         Task 1 lexical pipeline (in progress, some TODOs)
slurm/                    job scripts for the university GPU cluster
tests/                    unit tests:  python -m unittest discover tests
requirements.txt          CPU packages
requirements-gpu.txt      GPU / model packages (both baselines)

Not in git (see .gitignore):
data/                     COLIEE data (licensed — never commit), processed files
runs/                     predictions and scores
checkpoints/              trained models
logs/                     cluster job logs
```

## Setup

**Python.** Use Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt    # CPU-only parts
pip install -r requirements-gpu.txt
python -m spacy download en_core_web_sm
```

On a GPU machine, install the CUDA build of PyTorch first (command from
[pytorch.org](https://pytorch.org/get-started/locally/) for the machine's CUDA version).

**Data.** The COLIEE data is licensed to us. Never commit it or share it outside the team.
Put it under `data/` like this:

```
data/
├── task1_train_files_2026/
│   ├── cases/                              7,708 cases
│   └── clean_task1_train_labels_2026.json  2,001 queries
├── task1_test_files_2026/                  1,848 cases
├── task1_test_no_labels_2026.json          400 test queries
├── task1_test_labels_2026.json             final scoring only
├── task2/
│   ├── task2_train_files_2026/{cases/, task2_train_labels_2026.json}   925 cases
│   ├── task2_test_files_2026/                                          100 cases
│   └── task2_test_labels_2026.json                                     final scoring only
└── umnlp/t5_train_data.csv     UMNLP's 2,201 proposition examples (MIT), from
                                github.com/dzcurran/COLIEE_2024_Task1 → files/
```

`data/task2` can live elsewhere: set `COLIEE_TASK2=/path/to/task2`.

**Hugging Face.** Task 2 uses `meta-llama/Llama-3.1-8B-Instruct`, which is gated: accept Meta's
license on its Hugging Face page, then run `huggingface-cli login` once on the machine.

## Task 1: JNLP baseline

JNLP's 2026 system builds on UMNLP's framework (Curran & Conway 2024). JNLP released no code, so we
reimplement UMNLP's public code and add JNLP's three changes:

1. BM25 keeps the top 500 candidates per query for training and the top 200 at test.
2. Correct pairs are oversampled (~1 positive per 100 rows).
3. RandomForest / XGBoost / ensemble classifiers instead of UMNLP's neural net.

**How it works.** Each citation in a query is hidden by a `FRAGMENT_SUPPRESSED`-style marker. A
fine-tuned T5 reads the text around each marker and writes the *proposition* the cited case stands
for. Each (query, candidate) pair then gets 26 features — mainly how well the query's propositions
match the candidate's sentences and paragraphs (embedding cosine, word overlap), plus entity / word
overlap, TF-IDF, shared quotes, years and judges. A classifier scores each pair and a cutoff rule
picks the answers.

| Stage | Command | What it does | Needs |
|---|---|---|---|
| 1 | `python -m src.jnlp.extract` | paragraphs, citation sections, sentences, entities, quotes, judge, year | CPU + spaCy |
| 2 | `python -m src.jnlp.t5` | fine-tune t5-base to write propositions | GPU |
| 3 | `python -m src.jnlp.neural` | write propositions, drop non-English text, mpnet embeddings | GPU |
| 4 | `python -m src.jnlp.pairs --pool train` (then `dev`, `test`) | BM25 candidates + 26 features per pair | GPU (faster) |
| 5 | `python -m src.jnlp.model --split dev` (then `test`, once) | RF / XGB / MLP / ensemble, cutoffs, F1 | CPU |

Intermediate files go to `data/processed/jnlp/`, the T5 model to `checkpoints/jnlp/t5/`,
predictions and scores to `runs/jnlp/` (`results_dev.json`, `pred_<split>_<model>_<rule>.json`).

All stages in one cluster job (stages already done are skipped):

```bash
sbatch -p <partition> -A <account> slurm/task1_jnlp.sbatch
```

**Candidate pools.** train = all train queries × all 5,857 cited train cases (top 500);
dev = dev queries × the cases dev queries cite (top 200); test = test queries × test cases that
are not queries (top 200).

## Task 2: Fusion3 baseline

AIIRLab's Fusion3 runs three scorers over every (fragment, paragraph) pair and returns the union of
what each one selects:

- **Llama-3.1-8B-Instruct** and **Qwen2.5-7B-Instruct**, fine-tuned with QLoRA to answer YES/NO
  ("does this paragraph entail the fragment?"); score = log P(YES) − log P(NO), keep if > 0.
- **DeBERTa-v3 NLI** cross-encoder, fine-tuned; keep if P(entailment) > 0.9.
- If a model keeps nothing for a case, it keeps its top paragraph.

```bash
sbatch -p <partition> -A <account> slurm/task2_fusion3.sbatch dev    # trains + scores all 3, then fuses
python -m src.task2.fusion3 --split dev                              # re-fuse saved scores (CPU)
python -m src.task2.fusion3 --split dev --models llama deberta       # try a subset
```

Single models: `python -m src.task2.nli --split dev`,
`python -m src.task2.llm_scorer --model qwen --split dev` (`--no-truncate` drops the 800/1000-character
limit; `--score-only` reuses a trained adapter). Scores are saved to
`runs/task2/scores/<model>_<split>.json`, adapters to `checkpoints/task2/`.

**Lexical reference model** (CPU, a cheap comparison row — not the baseline):
BM25 + simple features → LightGBM → relative cutoff.

```bash
python -m src.task2.run           # reports dev and dev_multi
python -m src.task2.run --test    # final numbers on the 2026 test set
```

Notes: train labels mix lists and comma-joined strings (`normalize_labels` fixes this). The 2026
test set averages 2.94 gold paragraphs per case versus 1.28 in train, so we also report
**dev_multi** (dev cases with 2+ gold paragraphs), which looks more like the test set.

## Running on the GPU cluster

Jobs run through SLURM. Replace `USER@CLUSTER`, `<partition>` and `<account>` with our values
(`sinfo -s` lists partitions; `sacctmgr show assoc user=$USER format=account,partition` lists accounts).

**1. Get the code onto the cluster (once).**

```bash
ssh USER@CLUSTER
git clone https://github.com/grAceKalonji/coliee_487.git
cd coliee_487
mkdir -p data/task2 data/umnlp data/processed/jnlp
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-gpu.txt
python -m spacy download en_core_web_sm
huggingface-cli login            # for Llama (Task 2)
```

**2. Copy the data from your laptop** (PowerShell; paths are where the data sits on your machine):

```powershell
scp -r <Task1 folder>\task1_train_files_2026 <Task1 folder>\task1_test_files_2026 <Task1 folder>\task1_test_labels_2026.json <Task1 folder>\task1_test_no_labels_2026.json USER@CLUSTER:coliee_487/data/
scp -r <Task2 folder>\* USER@CLUSTER:coliee_487/data/task2/
scp <path to>\t5_train_data.csv USER@CLUSTER:coliee_487/data/umnlp/
```

**3. Submit, watch, collect.**

```bash
git pull                                              # latest code
sbatch -p <partition> -A <account> slurm/task1_jnlp.sbatch
sbatch -p <partition> -A <account> slurm/task2_fusion3.sbatch dev
squeue -u $USER                                       # queued / running jobs
tail -f logs/t1-jnlp-<jobid>.out                      # live log
scancel <jobid>                                       # stop a job
```

```powershell
scp -r USER@CLUSTER:coliee_487/runs .\runs_cluster    # bring results back to the laptop
```

## Evaluation rules

- **Dev split:** 20% of train queries/cases, seed 2026. Task 1: `python -m src.validate_data`
  writes `data/processed/split.json`. Task 2 splits are made in `src/task2/data.py`.
- All tuning (thresholds, cutoffs, features) uses train/dev only.
- **Test labels are used once per final system**, for the numbers we report. Never tune on test.
- Score any Task 1 prediction file `{query: [case, ...]}`:

```bash
python -m src.evaluate runs/<file>.json           # dev
python -m src.evaluate runs/<file>.json --test    # test (final numbers only)
```

## Results so far

**Task 1 — BM25 candidate recall** (share of gold cited cases inside the pool the classifier sees;
caps the system's recall):

| Pool | Top 200 | Top 500 |
|---|---|---|
| train (2,001 queries) | 0.538 | 0.650 (JNLP reports 0.723) |
| dev (400 queries) | 0.723 | 0.863 |
| test (400 queries) | 0.664 | 0.795 |

JNLP F1 reproduction: pending (cluster run).

**Task 2 — lexical reference model** (F1):

| Config | dev | dev_multi | test |
|---|---|---|---|
| BM25 top-1 | 0.504 | 0.319 | 0.274 |
| LightGBM top-1 | 0.552 | 0.372 | 0.289 |
| LightGBM tuned on multi-gold cases | 0.471 | 0.462 | 0.392 |

Fusion3 reproduction: pending (cluster run).

## References

- JNLP @ COLIEE 2026 — Task 1 system (RandomForest on UMNLP features, F1 0.4126). COLIEE 2026 proceedings.
- D. Curran, M. Conway. *Similarity Ranking of Case Law Using Propositions as Features.*
  JSAI-isAI 2024. Code (MIT): https://github.com/dzcurran/COLIEE_2024_Task1
- AIIRLab @ COLIEE 2026 — Task 2 Fusion3 (F1 0.4706). COLIEE 2026 proceedings.
- COLIEE competition: https://coliee.org

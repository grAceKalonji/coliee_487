# COLIEE 2026: Legal Case Retrieval (Task 1) and Case Entailment (Task 2)

Team: Grace Kalonji, Jack Bergin

- **Task 1 (retrieval):** given a Federal Court of Canada decision, find the earlier cases it cites.
- **Task 2 (entailment):** given a fragment of a decision and the paragraphs of a case it cites, find
  the paragraphs that support the fragment.

Both are scored with **micro F1** (hits, wrong picks and misses summed over all queries, then one F1).
For each task we rebuilt a strong COLIEE 2026 system, found where it fails, and improved it using
**only open-weight models of 4B parameters or fewer**.

| Task | Baseline (paper F1) | Our rebuild | Our best (test F1) | 2026 winner |
|---|---|---|---|---|
| 1 | JNLP: RandomForest on UMNLP's proposition features (0.4126) | 0.4204 | **0.4373**, 1b: + Qwen3-Reranker-4B | NOWJ 0.4220 |
| 2 | AIIRLab Fusion3: Llama-8B + Qwen-7B + DeBERTa (0.4706) | 0.3778 (Fusion3-4B) | **0.4901**, 2b: merge rule tuned on dev_multi | IAI 0.4899 |

- **Task 1:** adding Qwen3-Reranker-4B's score to the classifier is the change that helped: +0.017 on
  test (p = 0.009; 0.028 after Holm correction over the 8 runs compared). LambdaMART and a tuned
  cutoff did not help.
- **Task 2:** with 4B models, Fusion3's "union of every model's picks" drops to 0.3778, below
  Qwen3-4B alone (0.4504). Replacing the union with a merge rule tuned on dev_multi gives 0.4901
  (+0.112 over the union, p = 0.004). The same search tuned on plain dev gets only 0.3943 on test.

## Quick start (reproduce)

Linux or macOS. The full run needs a Linux machine with an NVIDIA GPU (16-24 GB, e.g. ant) and takes
many hours, so start it inside `tmux`.

```bash
git clone https://github.com/grAceKalonji/coliee_487.git && cd coliee_487
bash bin/install.sh        # venv, PyTorch, packages, spaCy model, UMNLP T5 data, unit tests, data check
# put the COLIEE data under data/ (layout in Setup below), then:
bash bin/run.sh            # everything: Task 1 + Task 2, baselines, improvements, significance tests
```

| Command | What it runs | Needs |
|---|---|---|
| `bash bin/run.sh task1` | JNLP baseline, 1b reranker, 1c LambdaMART, significance, failure analysis | NVIDIA GPU |
| `bash bin/run.sh task2` | Fusion3-4B on dev and test, 2b merge rule, significance, failure analysis | NVIDIA GPU |
| `bash bin/run.sh cpu` | unit tests, Task 2 lexical reference model, Task 1 text extraction | CPU only (Mac OK) |
| `PROMPTED=1 bash bin/run.sh task2` | also the instructor's notebook at scale (Qwen3-4B zero/one-shot) | NVIDIA GPU |

Finished stages are skipped, so a stopped run can be restarted. Logs go to `logs/`, results to
`runs/`; compare them with each task's Results table. `CPU_ONLY=1 bash bin/install.sh` installs
just enough for the unit tests. On macOS, bitsandbytes (4-bit QLoRA, CUDA-only) is skipped.

**Contents:** [Setup](#setup) · [Task 1](#task-1-jnlp--improvements) · [Task 2](#task-2-fusion3-4b--improvements) ·
[Running on the servers](#running-on-the-servers) · [Evaluation](#evaluation) ·
[Limitations](#limitations) · [Course requirements](#course-requirements) · [Layout](#repository-layout) ·
[References](#references)

---

## Setup

Python 3.10 or newer. On a GPU machine, install the CUDA build of PyTorch first
([pytorch.org](https://pytorch.org/get-started/locally/)).

`bash bin/install.sh` does all of this. By hand:

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt                       # CPU parts + unit tests
pip install -r requirements-gpu.txt                   # model code (pinned versions)
python -m spacy download en_core_web_sm
python -m unittest discover tests                     # CPU, no data needed
```

`requirements-gpu.txt` pins `transformers==4.51.3`, `peft==0.15.2`, `datasets==3.6.0`. With
transformers 5.x the Qwen scorer crashes and DeBERTa silently trains into NaN; the run scripts check
the version first.

**Data** (licensed: never commit it or share it outside the team):

```
data/
├── task1_train_files_2026/{cases/, clean_task1_train_labels_2026.json}   7,708 cases, 2,001 queries
├── task1_test_files_2026/                     1,848 cases
├── task1_test_no_labels_2026.json             400 test queries
├── task1_test_labels_2026.json                final scoring only
├── task2/                                     or set COLIEE_TASK2=/path (COLIEE_TASK2=data if flat)
│   ├── task2_train_files_2026/{cases/, task2_train_labels_2026.json}     925 cases
│   ├── task2_test_files_2026/                 100 cases
│   └── task2_test_labels_2026.json            final scoring only
└── umnlp/t5_train_data.csv                    UMNLP's 2,201 proposition examples (MIT),
                                               github.com/dzcurran/COLIEE_2024_Task1 → files/
```

All models are ungated on Hugging Face (no login). On the USM servers put the cache on netstore:
`export HF_HOME=/path/on/netstore/hf_cache`; clean up with `huggingface-cli delete-cache`.

| Model | Size | Used for |
|---|---|---|
| t5-base | 0.22B | Task 1 propositions |
| all-mpnet-base-v2 | 0.11B | Task 1 embeddings; picks the paragraph the reranker reads |
| xlm-roberta-base-language-detection | 0.28B | Task 1 drops non-English text |
| Qwen3-Reranker-4B | 4.0B | Task 1 reranker (1b) |
| Qwen3-4B | 4.0B | Task 2 scorer; the instructor's notebook |
| Phi-3.5-mini-instruct | 3.8B | Task 2 scorer |
| DeBERTa-v3-base-mnli-fever-anli | 0.18B | Task 2 NLI scorer |

---

## Task 1: JNLP + improvements

### Baseline

JNLP released no code, so we rebuilt it on UMNLP's public code (Curran & Conway 2024) plus JNLP's
three changes: BM25 candidate filter (top 500 train / top 200 test), positive oversampling (~1:100),
and RandomForest / XGBoost / ensemble instead of a neural net.

A fine-tuned T5 reads the text around each hidden citation (`FRAGMENT_SUPPRESSED`) and writes the
*proposition* the cited case stands for. Each (query, candidate) pair gets 26 features (mostly how
well the propositions match the candidate's sentences and paragraphs), a classifier scores it, and a
cutoff rule picks the answers.

```bash
bash bin/run_task1.sh          # all 5 stages, dev then test; finished stages are skipped
```

| Stage | Command | Needs |
|---|---|---|
| 1 | `python -m src.jnlp.extract`: paragraphs, citation sections, sentences, entities, year | CPU + spaCy |
| 2 | `python -m src.jnlp.t5`: fine-tune the proposition writer | GPU |
| 3 | `python -m src.jnlp.neural`: propositions, English filter, embeddings | GPU |
| 4 | `python -m src.jnlp.pairs --pool train` (then `dev`, `test`): BM25 pool + 26 features | GPU (faster) |
| 5 | `python -m src.jnlp.model --split dev` (then `test`): classifiers, cutoffs, F1 | CPU |

Outputs: `data/processed/jnlp/`, `checkpoints/jnlp/t5/`, `runs/jnlp/`. If you change BM25 settings
or pools, delete `data/processed/jnlp/pairs_*.pkl` first.

- **Baseline setting:** RF (JNLP's best) + `infer2` (picked on dev: 0.3450 vs 0.3444 for `infer1`).
- **BM25:** k1 = 3.0, b = 1.0 (TQM, COLIEE 2024 winner). Train recall@500 is 0.750 (JNLP reports
  0.723; Pyserini defaults gave 0.650). Stemming and dropping the case header both lowered recall.
- **Pools:** dev = dev queries × the cases they cite; test = test queries × non-query test cases,
  which mirrors the official test set. `--full-pool` (on `pairs` and `model`) builds pools from every
  case instead; `model` then also reports `infer1_nofb` / `infer2_nofb` (no fallback rule).

### Improvements

```bash
bash bin/run_task1_improve.sh                       # after run_task1.sh; dev first, then test
python -m src.jnlp.significance --split test        # randomization tests vs RF + infer2
```

| Code | Idea |
|---|---|
| `tune.py` | Tuned cutoff: top-k or score thresholds, with/without fallback, picked on dev |
| `ltr.py` (1c) | LightGBM LambdaMART on the same 26 features instead of RF |
| `llm_rerank.py` (1b) | Qwen3-Reranker-4B reads (proposition, best-matching candidate paragraph) for the top 50 + 50 candidates; final score = classifier + w × reranker; w and cutoff picked on dev. Scores are cached, so a crashed run resumes |

### Results

| System | dev F1 | test F1 | test gain | 95% interval | p (Holm) |
|---|---|---|---|---|---|
| JNLP paper (RF) | | 0.4126 | | | |
| **RF + infer2 (our baseline)** | 0.3450 | 0.4204 | | | |
| RF + tuned cutoff | 0.3473 | 0.4215 | +0.001 | -0.005 to +0.007 | 0.71 |
| 1c LambdaMART + tuned cutoff | 0.3268 | 0.3830 | -0.037 | -0.061 to -0.014 | 0.008 (worse) |
| **1b RF + Qwen3-Reranker-4B** (w = 0.1) | **0.3697** | **0.4373** | **+0.017** | +0.005 to +0.029 | **0.028** |
| 1b LambdaMART + reranker | 0.3464 | 0.3839 | -0.037 | -0.059 to -0.014 | 0.005 (worse) |

p (Holm) is the randomization-test p corrected over the 8 runs `significance.py` compares with the
baseline: the 4 systems above, each with and without the fallback rule. 1b's uncorrected p is 0.009.

- **The reranker helps precision and recall** (test P 0.429 → 0.443, R 0.414 → 0.431). Gold
  candidates average 0.849 reranker score on dev vs 0.502 for the rest; the mpnet features show no
  such gap.
- **It works as a nudge:** dev F1 is 0.370 at w = 0.1, 0.353 at w = 1, 0.299 at w = 100 (reranker only).
- **The gain is the reranker, not the cutoff:** with the same tuned cutoff on both sides it is still
  +0.016 (p = 0.006).
- **Most of it goes through the fallback rule:** without fallback on either side, +0.005
  (0.3956 → 0.4005, p = 0.22).
- **The per-query t-test is not significant** (p = 0.17): the gain sits in queries with many gold
  cases, which micro F1 weighs more.
- **LambdaMART is worse than RF:** reordering can't help when the features can't separate missed gold
  from wrong picks. Its scores aren't 0 to 1 like RF's, so the reranker barely moves its order
  (without fallback, 0.3307 with and without the reranker).

<details>
<summary>Failure analysis and BM25 recall (Task 1)</summary>

`python -m src.jnlp.analyze` on the baseline's dev predictions (400 queries, 1,580 gold pairs):

| Gold pairs | Count | Share |
|---|---|---|
| Found | 535 | 34% |
| Never in the BM25 top 200 | 282 | 18% |
| In the pool, not picked | 763 | 48% |

- 530 of the 763 are ranked below 10th, so ranking is the problem, not the cutoff: an oracle cutoff
  only lifts F1 from 0.345 to 0.367.
- The best embedding feature can't separate missed gold from wrong picks (`prop_max_cos_sim_paras`
  0.648 vs 0.649): mpnet sees topic, not support. That is what a cross-encoder reranker (1b) targets.
- 115 of 400 dev queries get nothing right. `infer2`'s "probability > 0.65" part never fires with RF.
- The fallback ("best query for every candidate") makes 1,121 picks (792 wrong), but its 329 right
  ones are why infer2 (0.345) beats infer2 without it (0.208).
- 54 gold pairs have the cited case dated after the query (year-extraction noise).

BM25 candidate recall (caps the system's recall):

| Pool | Candidates | Top 200 | Top 500 |
|---|---|---|---|
| train (2,001 queries) | 5,857 | 0.655 | 0.750 |
| dev (400) | 1,414 | 0.822 | |
| dev, full pool | 7,708 | 0.637 | |
| test (400) | 1,448 | 0.751 | |
| test, full pool | 1,848 | 0.739 | |

Other baseline rows: RF + infer1 0.3444 / 0.4087, MLP + infer2 0.3588 / 0.3757, ensemble + infer1
0.3565 / 0.4127 (dev / test). Dev F1 is lower than test for every model because the dev pool is
built differently.

</details>

---

## Task 2: Fusion3-4B + improvements

### Baseline

The original Fusion3 uses 8B and 7B models, over the course limit, so our baseline is **Fusion3-4B**:
Llama-3.1-8B → Phi-3.5-mini (3.8B), Qwen2.5-7B → Qwen3-4B, DeBERTa-v3 NLI unchanged. We did not run
the original.

- The two LLMs are fine-tuned with QLoRA (4-bit, r = 16, alpha = 32, 3 epochs, lr 2e-4) to answer
  YES/NO; keep a paragraph if log P(YES) − log P(NO) > 0. DeBERTa keeps P(entailment) > 0.9.
- A model that keeps nothing keeps its top paragraph. Fusion3 returns the **union** of all picks.
- Gotchas: DeBERTa must run in fp32 (fp16 gives NaN scores without an error); Qwen3 needs
  `enable_thinking=False`.

```bash
bash bin/run_task2.sh dev                                       # trains + scores all 3, then fuses
bash bin/run_task2.sh test
python -m src.task2.fusion3 --split dev --models qwen3 deberta  # re-fuse saved scores, any subset (CPU)
python -m src.task2.llm_scorer --model qwen3 --split dev        # one model (qwen3 | phi); --score-only
python -m src.task2.nli --split dev                             # DeBERTa
```

Scores: `runs/task2/scores/<model>_<split>.json`; adapters: `checkpoints/task2/`.
**dev_multi** = dev cases with 2+ gold paragraphs (33 cases), closer to the 2026 test set
(2.94 gold per case vs 1.28 in train).

### Improvements

```bash
python -m src.task2.fusion_tuned --split dev      # 2b: search merge rules, save the dev and dev_multi picks (CPU)
python -m src.task2.fusion_tuned --split test     # apply both once + significance tests
python -m src.task2.prompted --split dev          # the instructor's notebook at scale (GPU; --limit 3 = smoke test)
python -m src.task2.analyze --split test          # failure analysis (CPU)
```

- **2b:** turn every score into a probability, then search two rule families on dev and on
  dev_multi: a union with a tuned threshold per model, or the mean of any subset of models kept by
  an absolute threshold or a ratio of the case's best paragraph.
- **Prompted (`prompted.py`):** `LLM1_SampleQwen.ipynb` over the whole task: Qwen3-4B loaded the
  notebook's way, Fusion3's prompt, *not* fine-tuned, zero-shot (cell 1) and one-shot (cell 2).

### Results

| System | dev | dev_multi | test |
|---|---|---|---|
| DeBERTa alone (AIIRLab paper: 0.33) | 0.3937 | 0.2769 | 0.3094 |
| Phi-3.5-mini alone | 0.4862 | 0.4222 | 0.4427 |
| Qwen3-4B alone | 0.5288 | 0.4551 | 0.4504 |
| Qwen3-4B prompted, zero-shot | | | |
| Qwen3-4B prompted, one-shot | | | |
| **Fusion3-4B (union)** | 0.3813 | 0.3846 | 0.3778 |
| 2b tuned on dev: mean(Qwen3, Phi) ≥ 0.95 × best | 0.6391 | 0.4882 | 0.3943 |
| **2b tuned on dev_multi: mean(Qwen3, Phi) ≥ 0.7 × best** | 0.5989 | **0.5644** | **0.4901** |
| Original Fusion3, 8B + 7B (paper) | | | 0.4706 |
| 2026 winner (IAI) | | | 0.4899 |

| 2b on test | vs | Gain | 95% interval | p | p (Holm, 4 tests) |
|---|---|---|---|---|---|
| tuned on dev_multi | Fusion3-4B union | **+0.112** | +0.047 to +0.179 | 0.004 | **0.015** |
| tuned on dev_multi | Qwen3-4B alone | +0.040 | +0.005 to +0.076 | 0.033 | 0.099 |
| tuned on dev | Fusion3-4B union | +0.017 | -0.064 to +0.096 | 0.80 | 0.80 |
| tuned on dev | Qwen3-4B alone | -0.056 | -0.106 to -0.004 | 0.037 | 0.099 |

- **The union is worse than its best model** on every split (test P 0.283, R 0.568). Qwen3-4B alone
  is within 0.02 of the original 8B/7B Fusion3.
- **Both searches picked the same rule family:** mean of Qwen3 and Phi, DeBERTa dropped, keep
  paragraphs within a ratio of the case's best. Only the ratio differs.
- **The ratio is what matters.** The dev rule (within 5% of the best) keeps ~1 paragraph, so test
  recall falls to 0.282. The dev_multi rule (within 30%) reaches test P 0.521, R 0.463.
- **dev_multi beats the union significantly** and lands above the original Fusion3 and level with
  the winner; vs Qwen3-4B alone the gain is not significant after correction.

<details>
<summary>Failure analysis (Task 2)</summary>

Dev: 185 cases, 32 paragraphs and 1.25 gold per case. Test: 100 cases, 47 paragraphs and 2.94 gold.

**The union keeps too much, mostly through single models (mostly DeBERTa).**

| Union picks made by | dev picks | dev precision | test picks | test precision |
|---|---|---|---|---|
| 1 model | 361 | 0.075 | 367 | 0.142 |
| 2 models | 147 | 0.197 | 130 | 0.315 |
| all 3 | 220 | 0.577 | 93 | 0.796 |

The union keeps 3.94 paragraphs per dev case against 1.25 gold. Of single-model wrong picks, DeBERTa
makes 213 on dev (Phi 77, Qwen3 44) and 183 on test (Phi 100, Qwen3 32). It keeps 2.89 paragraphs
per dev case (Qwen3 1.94).

**On test the models are less sure about gold.** Mean probability, gold vs other paragraphs:

| Model | dev gold | dev other | test gold | test other |
|---|---|---|---|---|
| Qwen3-4B | 0.633 | 0.062 | 0.401 | 0.049 |
| Phi-3.5-mini | 0.644 | 0.074 | 0.472 | 0.106 |
| DeBERTa | 0.749 | 0.144 | 0.480 | 0.173 |

43% of test gold paragraphs (127 of 294) are kept by no model (21% on dev); Qwen3 keeps nothing in 24
of 100 test cases. Most are close: some model ranks 61 of the 127 between 2nd and 5th.

**Cases with 3+ gold paragraphs** (68 of 100 on test, 3.46 gold on average; 8 of 185 on dev):

| System | kept per case | P | R | F1 |
|---|---|---|---|---|
| Fusion3-4B union | 7.16 | 0.263 | 0.545 | 0.355 |
| Qwen3-4B alone | 2.51 | 0.491 | 0.357 | 0.414 |
| 2b tuned on dev | 1.31 | 0.640 | 0.243 | 0.352 |
| 2b tuned on dev_multi | 2.91 | 0.500 | 0.421 | 0.457 |

152 of 185 dev cases have one gold paragraph, so the dev rule learned to keep about one (1.19 per
case on those, F1 0.697). Phi is the
only model to keep 31 of the test gold paragraphs (6 on dev).

**Lexical reference model** (CPU, `python -m src.task2.run [--test]`: BM25 features → LightGBM →
relative cutoff): BM25 top-1 0.504 / 0.319 / 0.274; LightGBM top-1 0.552 / 0.372 / 0.289; LightGBM
tuned on multi-gold cases 0.471 / 0.462 / 0.392 (dev / dev_multi / test).

</details>

---

## Running on the servers

**USM servers (ant, mosquito, wasp, locust): no job queue, use tmux.**

```bash
ssh firstname.lastname@ant.cs.usm.maine.edu
nvidia-smi                                   # is the GPU free?
git clone https://github.com/grAceKalonji/coliee_487.git && cd coliee_487
bash bin/install.sh
# copy data/ in (FileZilla, scp or rsync), then:
tmux new -s coliee
bash bin/run.sh                              # or: bash bin/run.sh task1 | task2
```

Detach `Ctrl+b d`, reattach `tmux attach -t coliee`. Logs go to `logs/`; finished stages are skipped,
so a crashed run can just be restarted.

- **One GPU job at a time:** Task 2 and the reranker each need most of the A5000's 24 GB.
- `ps -u $USER -o pid,etime,cmd | grep python` shows your jobs on the GPU.
- "Driver/library version mismatch" from `nvidia-smi` means that server needs a reboot: use another.

<details>
<summary>SLURM cluster instead</summary>

```bash
ssh USER@CLUSTER
git clone https://github.com/grAceKalonji/coliee_487.git && cd coliee_487
mkdir -p data/task2 data/umnlp && python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-gpu.txt && python -m spacy download en_core_web_sm
sbatch -p <partition> -A <account> slurm/task1_jnlp.sbatch
sbatch -p <partition> -A <account> slurm/task2_fusion3.sbatch dev
squeue -u $USER; tail -f logs/t1-jnlp-<jobid>.out; scancel <jobid>
```

From the laptop (PowerShell): `scp -r <Task1 folder>\task1_* USER@CLUSTER:coliee_487/data/`,
`scp -r <Task2 folder>\* USER@CLUSTER:coliee_487/data/task2/`, and results back with
`scp -r USER@CLUSTER:coliee_487/runs .\runs_cluster`. `sinfo -s` lists partitions.

</details>

---

## Evaluation

- **Dev split:** 20% of train queries (Task 1, 400) or cases (Task 2), seed 2026
  (`python -m src.validate_data` writes Task 1's; Task 2's is in `src/task2/data.py`).
- **Everything is tuned on dev.** Test labels are used once per final system.
- **Score a Task 1 prediction file:** `python -m src.evaluate runs/<file>.json [--test]`.
- **Significance:** approximate randomization test on micro F1 (Yeh 2000; 10,000 rounds swapping the
  two systems' answers per query), plus a paired bootstrap 95% interval, a per-query t-test, and Holm
  correction when several systems share a baseline. Test p-values are the ones we report.
- **Unit tests:** `python -m unittest discover tests`; GitHub runs them on every push and pull request.
- **Provenance:** `python -m src.run_info` writes `runs/run_info.json` (versions, GPU, commit, result
  file hashes). Our runs: ant, RTX A5000 24 GB, Python 3.12.3, torch 2.14.1 (CUDA 12.6),
  transformers 4.51.3, peft 0.15.2, lightgbm 4.7.0, scikit-learn 1.10.0, xgboost 3.4.1.
- **Paper numbers:** `python -m src.paper_numbers --split test` (per-query wins/losses, worked examples).

## Limitations

- **Fallback rule (Task 1).** UMNLP's "best query for every candidate", and most of the reranker's
  gain, relies on every pool candidate being cited by some query: true for the official test pool,
  not for real search. The dev pool is also built from dev answers, so dev F1 isn't comparable to test.
- **Not run: 1a and 1d.** 1a (Qwen3-4B writing propositions) would mean rebuilding every downstream
  stage, and the analysis put most errors in ranking (48%) rather than in the pool (18%), so we did
  1b first; missed gold cases do have a much lower `max_overall` (0.148 vs 0.612 for found ones), so
  better propositions are the obvious next step. 1d (wider candidate search) targets the 18% that BM25 never finds.
- **Year extraction:** 54 dev gold pairs have the cited case dated after the query.
- **The original Fusion3 was not run** (over the 4B limit); we compare with its published number.
- **2b rests on dev_multi, only 33 cases.** We used it because test has far more gold per case
  (2.94 vs 1.28); that figure comes from the test labels, so choosing dev_multi used one fact about
  test, though not its answers. The plain-dev rule is reported next to it.
- **Pre-processing:** we kept our own extraction and did not compare with the instructor's code.

## Course requirements

| Requirement | Where |
|---|---|
| Open-weight models, ≤ 4B | All models above; Fusion3's 8B/7B models swapped for 3.8B/4B |
| Start from the instructor's `LLM1_SampleQwen.ipynb` | [`notebooks/`](notebooks/LLM1_SampleQwen.ipynb) with Qwen3-4B; at scale in `src/task2/prompted.py` |
| Study winners, run their code, find failures, extend | JNLP and Fusion3 rebuilt; failure analyses chose the improvements |
| Pre-processing | Ours (`src/jnlp/extract.py`, `src/task2/data.py`): it reproduces both papers (BM25 recall 0.750 vs 0.723; F1 0.4204 vs 0.4126; DeBERTa 0.3094 vs 0.33), and errors sit in ranking, not extraction |
| BM25 for first candidates | Task 1 pools (k1 = 3.0, b = 1.0); Task 2 lexical reference |
| Neural / LLM / learning-to-rank / query expansion | Neural: T5, mpnet, DeBERTa. LLM: Qwen3-Reranker-4B (1b), QLoRA Qwen3-4B and Phi, prompted Qwen3-4B. LTR: RF, XGBoost, LambdaMART (1c). Query expansion: T5 propositions |
| Deliverables | This repo; paper (9 pages); presentation (15 minutes) |

## Repository layout

```
src/
├── jnlp/            Task 1: extract, t5, neural, pairs, model (baseline); analyze, tune,
│                    ltr (1c), llm_rerank (1b), significance
├── task2/           Task 2: data, llm_scorer, nli, fusion3 (baseline); fusion_tuned (2b),
│                    prompted, analyze; run, features, select (lexical reference)
├── preprocess.py    Task 1 paths, tokenizer, dev split     evaluate.py   micro P / R / F1
├── validate_data.py checks Task 1 files                    run_info.py   provenance
├── paper_numbers.py per-query numbers for the paper        bm25.py       BM25 (Task 2 lexical model)
└── citation_queries.py, rerank.py, cutoff.py               first Task 1 plan, not in the results
bin/                 install.sh, run.sh (one-command setup and reproduction); run_task1.sh,
                     run_task1_improve.sh, run_task2.sh (the stages run.sh calls)
slurm/               SLURM versions
notebooks/           the instructor's notebook with Qwen3-4B
tests/               unit tests
.github/workflows/   runs the tests on GitHub
Not in git: data/ (licensed), runs/, checkpoints/, logs/, docs/
```

## References

- JNLP @ COLIEE 2026, Task 1 (RF on UMNLP features, F1 0.4126). COLIEE 2026 proceedings.
- D. Curran, M. Conway. *Similarity Ranking of Case Law Using Propositions as Features.* JSAI-isAI
  2024. Code (MIT): https://github.com/dzcurran/COLIEE_2024_Task1
- AIIRLab @ COLIEE 2026, Task 2 Fusion3 (F1 0.4706). COLIEE 2026 proceedings.
- COLIEE: https://coliee.org
- Qwen Team. *Qwen3 Technical Report.* arXiv:2505.09388, 2025.
- Y. Zhang et al. *Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation
  Models.* arXiv:2506.05176, 2025.
- Microsoft. Phi-3.5-mini-instruct: https://huggingface.co/microsoft/Phi-3.5-mini-instruct
- C. J. C. Burges. *From RankNet to LambdaRank to LambdaMART: An Overview.* MSR-TR-2010-82, 2010.
- G. Ke et al. *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS 2017.
- A. Yeh. *More accurate tests for the statistical significance of result differences.* COLING 2000.
- S. Holm. *A Simple Sequentially Rejective Multiple Test Procedure.* Scand. J. Statistics, 1979.

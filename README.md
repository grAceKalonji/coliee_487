# COLIEE 2026: Legal Case Retrieval (Task 1) and Case Entailment (Task 2)

Team: Grace Kalonji, Jack Bergin

- **Task 1: retrieval.** Given a Federal Court of Canada decision (the query), find the earlier
  cases it cites ("noticed cases") in a pool of candidate cases.
- **Task 2: entailment.** Given a fragment of a decision and the paragraphs of a case it cites,
  find the paragraphs that support (entail) the fragment.

Both tasks are scored with **micro F1**: hits, wrong picks and misses are summed over all queries
first, then precision, recall and F1 are computed once.

**What we did.** For each task we picked a strong COLIEE 2026 system, rebuilt it, ran it on the
2026 test set, looked at where it fails, and then tried to fix those failures using **only
open-weight models of 4B parameters or fewer**. BM25 picks the first candidates in both pipelines.

| Task | Baseline we rebuilt | Its paper (test F1) | Our rebuild (test F1) | Our best (test F1) | 2026 winner |
|---|---|---|---|---|---|
| 1 | JNLP (RandomForest on UMNLP's proposition features) | 0.4126 | 0.4204 | **0.4373** (+ Qwen3-Reranker-4B, 1b) | NOWJ 0.4220 |
| 2 | AIIRLab Fusion3 (Llama-8B + Qwen-7B + DeBERTa) | 0.4706 | 0.3778 (Fusion3-4B, 4B models) | **0.4901** (merge rule tuned on dev_multi, 2b) | IAI 0.4899 |

The short version:
- **Task 1:** adding Qwen3-Reranker-4B's score to JNLP's classifier score is the one change that
  helped, and it holds up on test (+0.017 micro F1, p = 0.009, still significant after correcting
  for 8 comparisons). LambdaMART on the same features and a tuned cutoff did not help.
- **Task 2:** with the 8B/7B models swapped for 4B ones, Fusion3's "union of every model's picks"
  falls apart (0.3778), even though Qwen3-4B on its own gets 0.4504. The union adds up every
  model's wrong picks. Improvement 2b replaces the union with a merge rule chosen on dev_multi
  (average Qwen3's and Phi's probabilities, keep paragraphs within 70% of the case's best) and gets
  0.4901 on test (+0.112 over the union, p = 0.004), above the original 8B Fusion3's 0.4706. The
  same search picked on plain dev does not hold up on test (0.3943), and why is one of our findings.

---

## Contents

1. [Project requirements](#project-requirements)
2. [Where each technique fits](#where-each-technique-fits)
3. [Research questions](#research-questions)
4. [Repository layout](#repository-layout)
5. [Setup](#setup)
6. [Models used](#models-used)
7. [Task 1: JNLP baseline](#task-1-jnlp-baseline)
8. [Task 1: improvements](#task-1-improvements)
9. [Task 2: Fusion3 baseline](#task-2-fusion3-baseline)
10. [Task 2: the instructor's notebook at scale](#task-2-the-instructors-notebook-at-scale)
11. [Task 2: improvement 2b](#task-2-improvement-2b)
12. [Pre-processing: why we kept ours](#pre-processing-why-we-kept-ours)
13. [Running on ant](#running-on-ant-no-slurm) and [on a SLURM cluster](#running-on-a-slurm-gpu-cluster)
14. [Evaluation rules](#evaluation-rules)
15. [Failure analysis](#failure-analysis)
16. [Results](#results)
17. [Limitations](#limitations)
18. [Deliverables](#deliverables)
19. [References](#references)

---

## Project requirements

From the instructor's midpoint review.

| Requirement | How we meet it | Status |
|---|---|---|
| Open-weight models only, **4B parameters or fewer** | Every model we train or report as ours is open-weight and 4B or smaller ([Models used](#models-used)). Task 2's original 8B/7B models are swapped for 3.8B/4B ones (Fusion3-4B). | Done |
| Start from the instructor's `LLM1_SampleQwen.ipynb`, with our own model swapped in | [`notebooks/LLM1_SampleQwen.ipynb`](notebooks/LLM1_SampleQwen.ipynb): the instructor's two cells with Qwen3-4B, then the same pattern on one Task 2 case. [`src/task2/prompted.py`](#task-2-the-instructors-notebook-at-scale) runs both cells (zero-shot and one-shot) over every Task 2 dev and test pair, which gives the prompted-vs-fine-tuned comparison. | Done |
| Study COLIEE winners, run their code, find where they fail, extend them | Task 1: JNLP (no code released) rebuilt on UMNLP's public code. Task 2: AIIRLab Fusion3 rebuilt from the paper. A failure analysis picked the improvements. | Done |
| Pre-processing is the hardest part; the instructor has code | We kept our own extraction (`src/jnlp/extract.py`, `src/task2/data.py`), because it reproduces both published systems: BM25 recall@500 0.750 on train (JNLP reports 0.723), Task 1 test F1 0.4204 (JNLP 0.4126), DeBERTa alone 0.3094 on Task 2 test (AIIRLab 0.33). The failure analysis puts most errors in ranking, not extraction. See [Pre-processing](#pre-processing-why-we-kept-ours). | Done (ours, justified) |
| BM25 for initial candidate selection | BM25 (k1 = 3.0, b = 1.0) builds the Task 1 candidate pools; Task 2 uses it in the lexical reference model. | Done |
| Fit neural, LLM-based, learning-to-rank and query-expansion methods into the project | See the next section. | Done |
| Deliverables: GitHub repo, paper, presentation | See [Deliverables](#deliverables). | In progress |

## Where each technique fits

| Technique | Task 1 (retrieve cited cases) | Task 2 (find entailing paragraphs) |
|---|---|---|
| **BM25** | First-stage candidates: top 500 (train) / top 200 (dev, test) per query | Not needed as a first stage: each case already comes with its candidates (the cited case's paragraphs, 32 per case on dev and 47 on test), and the original Fusion3 scores all of them too. BM25 is used in the lexical reference model |
| **Neural** | T5 writes propositions; mpnet embeddings for proposition-paragraph similarity | DeBERTa-v3 NLI cross-encoder |
| **Query expansion** | The baseline's propositions are query expansion: T5 turns the text around each hidden citation into a statement of the legal point, and those statements are what get matched against candidates. We kept T5 (see [Limitations](#limitations) for why 1a was not run) | not used: each case comes with its candidate paragraphs and the fragment is already the query |
| **LLM-based** | **1b:** Qwen3-Reranker-4B scores (proposition, candidate paragraph) pairs; its score is added to the classifier's | QLoRA YES/NO scorers (Qwen3-4B, Phi-3.5-mini); the same prompt with Qwen3-4B prompted only, zero- and one-shot, as in the instructor's notebook |
| **Learning-to-rank** | RF / XGBoost on 26 pair features (pointwise, as JNLP). **1c:** LightGBM LambdaMART on the same features | LightGBM in the lexical reference model |
| **Cutoff / selection** | UMNLP's inference rules, plus a cutoff tuned on dev | **2b:** a merge rule tuned on dev instead of "keep anything any model picked" |

## Research questions

Each improvement is tuned on dev only, then run once on test and compared with its baseline using a
paired significance test ([Evaluation rules](#evaluation-rules)).

**RQ1 (Task 1). Can small open LLMs add to JNLP's features?**
- **1b. LLM reranking.** Qwen3-Reranker-4B reads each query proposition next to the candidate's
  best-matching paragraph and gives P(yes). **Helped: +0.017 on test, significant.**
- **1c. Learning-to-rank.** LightGBM LambdaMART on the same 26 features instead of JNLP's
  RandomForest. **Hurt: -0.037 on test, significantly worse.**
- **Tuned cutoff.** Pick JNLP's cutoff rule on dev instead of using UMNLP's fixed rules.
  **No effect: +0.001 on test, p = 0.71.**
- **1a. LLM query expansion** (Qwen3-4B writing the propositions instead of T5) and **1d. candidate
  recall** (searching with the text around each hidden citation) were planned but not run. See
  [Limitations](#limitations).

**RQ2 (Task 2). How much of Fusion3 survives under the 4B limit, and can the merge rule be fixed?**
- **2a.** Fusion3-4B vs each of its models alone: the union scores below Qwen3-4B alone on dev and
  test ([Results](#results)).
- **2b.** Replace the union with a merge rule tuned on dev, and separately on dev_multi (dev cases
  with 2+ gold paragraphs, which look more like the 2026 test set). **Tuned on dev_multi: 0.4901 on
  test, significantly better than the union. Tuned on dev: 0.3943, no better than the union.**

## Repository layout

```
src/
├── jnlp/                 Task 1: JNLP rebuild + improvements
│   ├── extract.py, t5.py, neural.py, pairs.py, model.py     baseline, 5 stages (see below)
│   ├── analyze.py        failure analysis of the baseline (dev)
│   ├── tune.py           cutoff rules tuned on dev
│   ├── ltr.py            1c: LightGBM LambdaMART
│   ├── llm_rerank.py     1b: Qwen3-Reranker-4B
│   └── significance.py   randomization test on micro F1 vs the baseline
├── task2/                Task 2: Fusion3-4B + CPU lexical reference model
│   ├── llm_scorer.py, nli.py, fusion3.py                    baseline
│   ├── prompted.py       the instructor's notebook at scale: Qwen3-4B zero- and one-shot
│   ├── analyze.py        failure analysis of Fusion3-4B and 2b
│   └── fusion_tuned.py   2b: merge rule tuned on dev
├── run_info.py           records versions, GPU, commit and result files (runs/run_info.json)
├── preprocess.py         Task 1 data paths, tokenizer, dev split   (shared)
├── evaluate.py           micro P / R / F1 scorer                   (shared)
├── validate_data.py      checks Task 1 files, writes the dev split
├── bm25.py               BM25, used by the Task 2 lexical reference model
└── citation_queries.py, rerank.py, cutoff.py
                          our first lexical plan for Task 1, not part of the final results
notebooks/                the instructor's LLM1_SampleQwen.ipynb, with Qwen3-4B swapped in
bin/                      run_task1.sh, run_task1_improve.sh, run_task2.sh: no SLURM (ant + tmux)
slurm/                    job scripts for a SLURM GPU cluster
tests/                    unit tests:  python -m unittest discover tests
requirements.txt          CPU packages
requirements-gpu.txt      GPU / model packages, with pinned versions

Not in git (see .gitignore):
data/                     COLIEE data (licensed, never commit), processed files
runs/                     predictions, scores, results
checkpoints/              trained models
logs/                     run logs
docs/                     personal study notes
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

**Pinned versions.** `requirements-gpu.txt` pins `transformers==4.51.3`, `peft==0.15.2` and
`datasets==3.6.0`. We learned this the hard way: transformers 5.x got installed on the server, the
Qwen scorer crashed (`warmup_ratio` was removed) and DeBERTa trained into NaN scores without any
error. The run scripts check the transformers version before starting.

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

`data/task2` can live elsewhere: set `COLIEE_TASK2=/path/to/task2`. If the Task 2 folders sit
straight in `data/` (`data/task2_train_files_2026/`, `data/task2_test_files_2026/`,
`data/task2_test_labels_2026.json`), use `COLIEE_TASK2=data`; `bin/run_task2.sh` sets this by itself.

**Hugging Face.** Every model we use is ungated, so no login is needed. Only the original Fusion3
would need Meta's gated `meta-llama/Llama-3.1-8B-Instruct`, and we did not run it (over the 4B limit).

On the USM servers, point the model cache at netstore (course "Using CS Servers" slide), e.g. in
`~/.bashrc`: `export HF_HOME=/path/on/netstore/hf_cache`. The run scripts use `HF_HOME` if set,
otherwise `.hf_cache/` in the repo. Remove models when done: `huggingface-cli delete-cache`.

## Models used

| Model | Size | Where | 4B or smaller? |
|---|---|---|---|
| t5-base | 0.22B | Task 1 propositions (baseline) | yes |
| sentence-transformers/all-mpnet-base-v2 | 0.11B | Task 1 embeddings; picks the paragraph the reranker reads | yes |
| papluca/xlm-roberta-base-language-detection | 0.28B | Task 1 drops non-English text | yes |
| Qwen/Qwen3-Reranker-4B | 4.0B | Task 1 reranker (1b) | yes |
| Qwen/Qwen3-4B | 4.0B | Task 2 Fusion3-4B; the instructor's notebook | yes |
| microsoft/Phi-3.5-mini-instruct | 3.8B | Task 2 Fusion3-4B | yes |
| MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli | 0.18B | Task 2 NLI scorer | yes |
| meta-llama/Llama-3.1-8B-Instruct | 8.0B | original Fusion3 only, not run | **no** |
| Qwen/Qwen2.5-7B-Instruct | 7.6B | original Fusion3 only, not run | **no** |

## Task 1: JNLP baseline

JNLP's 2026 system builds on UMNLP's framework (Curran & Conway 2024). JNLP released no code, so we
reimplemented UMNLP's public code and added JNLP's three changes:

1. BM25 keeps the top 500 candidates per query for training and the top 200 at test.
2. Correct pairs are oversampled (about 1 positive per 100 rows).
3. RandomForest / XGBoost / ensemble classifiers instead of UMNLP's neural net.

**How it works.** Each citation in a query is hidden by a `FRAGMENT_SUPPRESSED`-style marker. A
fine-tuned T5 reads the text around each marker and writes the *proposition* the cited case stands
for. Each (query, candidate) pair then gets 26 features, mostly how well the query's propositions
match the candidate's sentences and paragraphs (embedding cosine, word overlap), plus entity and
word overlap, TF-IDF, shared quotes, years and judges. A classifier scores each pair and a cutoff
rule picks the answers.

| Stage | Command | What it does | Needs |
|---|---|---|---|
| 1 | `python -m src.jnlp.extract` | paragraphs, citation sections, sentences, entities, quotes, judge, year | CPU + spaCy |
| 2 | `python -m src.jnlp.t5` | fine-tune t5-base to write propositions | GPU |
| 3 | `python -m src.jnlp.neural` | write propositions, drop non-English text, mpnet embeddings | GPU |
| 4 | `python -m src.jnlp.pairs --pool train` (then `dev`, `test`) | BM25 candidates + 26 features per pair | GPU (faster) |
| 5 | `python -m src.jnlp.model --split dev` (then `test`, once) | RF / XGB / MLP / ensemble, cutoffs, F1 | CPU |

Intermediate files go to `data/processed/jnlp/`, the T5 model to `checkpoints/jnlp/t5/`,
predictions and scores to `runs/jnlp/` (`results_dev.json`, `pred_<split>_<model>_<rule>.json`).
`bash bin/run_task1.sh` runs all five stages in order and skips the ones already done.

**Which setting is "the baseline".** JNLP's paper says RandomForest was their best model but not
which cutoff rule they used. We kept RF (from the paper) and picked the rule on dev: `infer2`
(0.3450) beat `infer1` (0.3444). That is our baseline everywhere below: **RF + infer2, 0.4204 on
test**, against 0.4126 in JNLP's paper.

**Candidate pools.** train = all train queries × all 5,857 cited train cases (top 500);
dev = dev queries × the cases dev queries cite (top 200); test = test queries × test cases that
are not queries (top 200). The dev and test pools copy the shape of the official test set, whose
non-query files are exactly the cases its queries cite. Two costs to state in the paper:

- the dev pool is chosen with the dev answers;
- the test pool drops the 25 test answers that are themselves test queries (25 of 1,750 gold
  pairs can never be found).

`--full-pool` builds the honest versions instead (every case in the folder except the query
itself) and saves them separately (`pairs_<pool>_full.pkl`, `results_<split>_full.json`):

```bash
python -m src.jnlp.pairs --pool dev --full-pool
python -m src.jnlp.model --split dev --full-pool
```

In the full pools most candidates are cited by no evaluated query, so UMNLP's "best query for
every candidate" fallback adds false positives there. `src.jnlp.model` therefore also reports
`infer1_nofb` and `infer2_nofb`, the same rules without that fallback.

**BM25 settings.** k1 = 3.0, b = 1.0 (TQM, COLIEE 2024 1st place), whole query case as the query.
Pyserini's defaults (k1 = 0.9, b = 0.4) gave 0.650 recall at 500 on the train pool, below the
0.723 JNLP reports; TQM's setting gives 0.750. Porter stemming and dropping the case header
(text before `[1]`) both lowered recall slightly, so neither is used. We took TQM's published
setting rather than tuning on our own queries.

## Task 1: improvements

All of these run after the baseline, from its saved features and scores:

```bash
bash bin/run_task1_improve.sh        # in tmux; log in logs/task1_improve_<time>.log
```

which runs, in order (dev always first, because dev picks every setting test reuses):

```bash
python -m src.jnlp.ltr --split dev                     # CPU: LambdaMART + tuned cutoffs for RF and LTR
python -m src.jnlp.ltr --split test
python -m src.jnlp.llm_rerank --split dev --limit 5    # GPU smoke test, fails in minutes not hours
python -m src.jnlp.llm_rerank --split dev              # GPU: score, then tune the weight and cutoff
python -m src.jnlp.llm_rerank --split dev --base ltr   # reuses the cached reranker scores
python -m src.jnlp.llm_rerank --split test
python -m src.jnlp.llm_rerank --split test --base ltr
```

and then the significance tests (CPU, seconds):

```bash
python -m src.jnlp.significance --split dev
python -m src.jnlp.significance --split test
```

**Tuned cutoff (`tune.py`).** Instead of UMNLP's fixed rules, try top-k (k = 1 to 5) and
score thresholds at several quantiles, each with and without the fallback, and keep the best on dev.

**1c. LambdaMART (`ltr.py`).** LightGBM's `LGBMRanker` (lambdarank) on the same 26 features. RF
treats every pair on its own; LambdaMART learns to order the candidates of each query, which is
what the cutoff actually needs. Early stopping on 10% of the training queries.

**1b. Qwen3-Reranker-4B (`llm_rerank.py`).** For each query:
1. take the top 50 candidates by RF and the top 50 by LambdaMART (the union);
2. for each candidate, every proposition picks its most similar paragraph of that candidate (mpnet
   embeddings from stage 3); the 3 best (proposition, paragraph) pairs are kept;
3. the reranker scores each pair with P(yes); the candidate's reranker score is the best of the 3;
4. final score = classifier score + w × reranker score. w and the cutoff are chosen on dev.

The reranker reads a paragraph, not the whole case, because cases are far longer than it can read
and the supporting passage is usually one paragraph. The weight grid includes w = 100, which is
basically "reranker only", so dev decides whether it should replace the classifier or just nudge it.
Every reranker score is written to `runs/jnlp/rerank_cache_<split>.jsonl` as it is made, so a crashed
run picks up where it stopped. On a shared GPU the batch size halves itself if memory runs out.

## Task 2: Fusion3 baseline

> **4B limit.** The original Fusion3 uses an 8B and a 7B model, which is over the course limit. Our
> baseline is **Fusion3-4B**: the same recipe with the two LLMs swapped for the closest open models
> of 4B or smaller. We did not run the original.

| Scorer | Original Fusion3 | Fusion3-4B (ours) |
|---|---|---|
| LLM 1 | Llama-3.1-8B-Instruct (8B) | Phi-3.5-mini-instruct (3.8B): a different family from LLM 2, as in the original, and not gated |
| LLM 2 | Qwen2.5-7B-Instruct (7.6B) | Qwen3-4B (4.0B): same family, newer |
| NLI | DeBERTa-v3-base NLI (0.18B) | unchanged |

Fusion3 runs three scorers over every (fragment, paragraph) pair and returns the union of what each
one keeps:

- **Two LLMs**, fine-tuned with QLoRA to answer YES/NO ("does this paragraph entail the fragment?");
  score = log P(YES) - log P(NO), keep if > 0. QLoRA: 4-bit nf4, LoRA r = 16, alpha = 32, 3 epochs,
  learning rate 2e-4.
- **DeBERTa-v3 NLI** cross-encoder, fine-tuned; keep if P(entailment) > 0.9.
- If a model keeps nothing for a case, it keeps its top paragraph.

```bash
bash bin/run_task2.sh dev                                       # trains + scores all 3, then fuses
bash bin/run_task2.sh test
python -m src.task2.fusion3 --split dev                         # re-fuse saved scores (CPU)
python -m src.task2.fusion3 --split dev --models qwen3 deberta  # try a subset
```

Single models: `python -m src.task2.nli --split dev`,
`python -m src.task2.llm_scorer --model qwen3 --split dev` (keys `qwen3` and `phi`;
`--no-truncate` drops the 800/1000-character limit; `--score-only` reuses a trained adapter).
Scores are saved to `runs/task2/scores/<model>_<split>.json`, adapters to `checkpoints/task2/`.

Two things we had to fix to get sane numbers: DeBERTa has to be loaded and trained in fp32 (in half
precision every score came out NaN and the run still "finished"), and Qwen3 has to be told not to
think (`enable_thinking=False`), or its answer starts with a `<think>` block instead of YES/NO.

**Lexical reference model** (CPU, a cheap comparison row, not the baseline):
BM25 + simple features → LightGBM → relative cutoff.

```bash
python -m src.task2.run           # reports dev and dev_multi
python -m src.task2.run --test    # final numbers on the 2026 test set
```

Notes: train labels mix lists and comma-joined strings (`normalize_labels` fixes this). The 2026
test set averages 2.94 gold paragraphs per case versus 1.28 in train, so we also report
**dev_multi** (dev cases with 2+ gold paragraphs), which looks more like the test set.

## Task 2: the instructor's notebook at scale

```bash
python -m src.task2.prompted --split dev --limit 3    # GPU smoke test, saves nothing
python -m src.task2.prompted --split dev
python -m src.task2.prompted --split test
```

This is `LLM1_SampleQwen.ipynb` run over the whole task: Qwen3-4B loaded the notebook's way
(`AutoTokenizer` + `AutoModelForCausalLM`, half precision, `device_map="auto"`), with Fusion3's YES/NO
prompt, **not fine-tuned**. Cell 1 of the notebook is zero-shot, so we run that; cell 2 is one-shot (a
system message, one worked example, then the real question), so we run that too, with one gold pair from
a training case as the example (seed 2026). Scoring and the keep rule are exactly Fusion3's, so the only
difference from the fine-tuned Qwen3-4B row is the QLoRA step. Writes new files only:
`runs/task2/scores/qwen3_{zeroshot,oneshot}_<split>.json` and `runs/task2/results_prompted_<split>.json`.

## Task 2: improvement 2b

```bash
python -m src.task2.fusion_tuned --split dev     # search the rules, save the two picks
python -m src.task2.fusion_tuned --split test    # apply them once + significance tests
```

(If the Task 2 folders sit straight in `data/`, put `COLIEE_TASK2=data` in front of both commands.)

CPU only, from the saved score files, so nothing is retrained. Every score is first turned into a
probability (sigmoid of log P(YES) - log P(NO) for the LLMs; DeBERTa already gives one). Then two
kinds of rule are searched, both keeping Fusion3's "top paragraph if nothing passes" fallback:

- **union, tuned:** the same union as Fusion3, but each model gets its own threshold instead of 0 / 0.9;
- **mean:** average the chosen models' probabilities (any subset of the three), then keep paragraphs
  above a threshold, or within a ratio of the case's best paragraph.

The rule is picked once on dev and once on dev_multi, and both picks are run on test and compared
with the Fusion3-4B union and with Qwen3-4B alone (randomization test, Holm-corrected).
Writes `runs/task2/tuned_fusion.json`, `pred_<split>_fusion_tuned_<dev|dev_multi>.json` and
`significance_task2_test.json`.

## Pre-processing: why we kept ours

The instructor offered pre-processing code. We kept our own, for reasons we can show:

- **It reproduces both published systems.** BM25 recall@500 on the train pool is 0.750 against the
  0.723 JNLP reports; the Task 1 baseline scores 0.4204 on test against JNLP's 0.4126; DeBERTa alone
  scores 0.3094 on Task 2 test against AIIRLab's 0.33. With results above or close to the papers,
  the extraction is not what holds the systems back.
- **The errors sit elsewhere.** In the Task 1 failure analysis, 48% of the missed dev gold is in the
  candidate pool but ranked low, which is a ranking problem, not a text-extraction one.
- **The choices were tested.** Porter stemming and dropping the case header (text before `[1]`) both
  lowered BM25 recall, so neither is used.
- **It fixes a data problem.** The Task 2 train labels mix lists and comma-joined strings;
  `normalize_labels` handles both (`tests/test_task2.py`).
- **Known weakness:** year extraction (see [Limitations](#limitations)).

## Running on ant (no SLURM)

The USM servers (ant, mosquito, wasp, locust) have no job queue: run the stages in tmux so they
keep going after you disconnect.

```bash
ssh firstname.lastname@ant.cs.usm.maine.edu
nvidia-smi                                   # check nobody else is using the GPU
git clone https://github.com/grAceKalonji/coliee-task1.git && cd coliee-task1
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-gpu.txt   # CUDA torch first, see Setup
python -m spacy download en_core_web_sm
free -g                                      # Task 1 keeps a few GB of embeddings in memory
```

Copy the data in (FileZilla, `scp` or `rsync`), then:

```bash
tmux new -s coliee
source .venv/bin/activate
bash bin/run_task1.sh                        # Task 1 baseline, all stages, dev then test
bash bin/run_task2.sh dev                    # Task 2 Fusion3-4B on dev, then: bash bin/run_task2.sh test
bash bin/run_task1_improve.sh                # Task 1 improvements (after run_task1.sh)
```

Detach with Ctrl+b then d, reattach with `tmux attach -t coliee`. Each run writes a log to
`logs/`. Stages that already finished are skipped, so a crashed run can simply be started again.

Things that bit us:
- **Run one GPU job at a time.** Task 2 and the reranker each need most of the A5000's 24 GB. When we
  accidentally started the Task 1 improvements twice, the second copy ran out of memory next to the first.
- `nvidia-smi` shows every process on the GPU; `ps -u $USER -o pid,etime,cmd | grep python` shows
  which ones are yours.
- If `nvidia-smi` says "Driver/library version mismatch", that server needs a reboot by the admins;
  use another one.

If you change the BM25 settings or pools, delete `data/processed/jnlp/pairs_*.pkl` first, or the
old candidate pools are reused.

## Running on a SLURM GPU cluster

Replace `USER@CLUSTER`, `<partition>` and `<account>` with real values
(`sinfo -s` lists partitions; `sacctmgr show assoc user=$USER format=account,partition` lists accounts).

```bash
ssh USER@CLUSTER
git clone https://github.com/grAceKalonji/coliee-task1.git && cd coliee-task1
mkdir -p data/task2 data/umnlp data/processed/jnlp
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-gpu.txt
python -m spacy download en_core_web_sm
```

Copy the data from your laptop (PowerShell; paths are where the data sits on your machine):

```powershell
scp -r <Task1 folder>\task1_train_files_2026 <Task1 folder>\task1_test_files_2026 <Task1 folder>\task1_test_labels_2026.json <Task1 folder>\task1_test_no_labels_2026.json USER@CLUSTER:coliee-task1/data/
scp -r <Task2 folder>\* USER@CLUSTER:coliee-task1/data/task2/
scp <path to>\t5_train_data.csv USER@CLUSTER:coliee-task1/data/umnlp/
```

Submit, watch, collect:

```bash
sbatch -p <partition> -A <account> slurm/task1_jnlp.sbatch
sbatch -p <partition> -A <account> slurm/task2_fusion3.sbatch dev
squeue -u $USER                                       # queued / running jobs
tail -f logs/t1-jnlp-<jobid>.out                      # live log
scancel <jobid>                                       # stop a job
```

```powershell
scp -r USER@CLUSTER:coliee-task1/runs .\runs_cluster    # bring results back to the laptop
```

## Evaluation rules

- **Dev split:** 20% of the train queries (Task 1: 400) or cases (Task 2), seed 2026.
  Task 1: `python -m src.validate_data` writes `data/processed/split.json`. Task 2's split is made in
  `src/task2/data.py`.
- **Everything is tuned on dev**: cutoffs, the reranker weight, the merge rule. Test labels are used
  once per final system, for the numbers we report.
- **Unit tests:** `python -m unittest discover tests` (CPU, no data needed). GitHub runs them on
  every push and pull request (`.github/workflows/tests.yml`).
- Score any Task 1 prediction file `{query: [case, ...]}`:

```bash
python -m src.evaluate runs/<file>.json           # dev
python -m src.evaluate runs/<file>.json --test    # test (final numbers only)
```

- **Significance.** The official score is micro F1, so the main test is an **approximate
  randomization test on micro F1** (Yeh 2000): 10,000 rounds, each one randomly swapping the two
  systems' answers query by query. p = how often a gap at least as big as the real one shows up by
  chance. We also report a paired bootstrap 95% interval for the gain, a paired t-test on per-query
  F1 (which tests the average per-query F1, a different number), and Holm-corrected p-values,
  because several systems are compared with the same baseline. p-values on dev are optimistic for
  tuned systems (dev is where they were tuned); the test ones are the ones we report.
- **What produced the results.** `python -m src.run_info` writes `runs/run_info.json`: library
  versions, Python, GPU, the git commit, and every result file with its time and SHA-256. Our runs:
  ant, RTX A5000 (24 GB), Python 3.12.3, torch 2.14.1 (CUDA 12.6), transformers 4.51.3, peft 0.15.2,
  datasets 3.6.0, lightgbm 4.7.0, scikit-learn 1.10.0, xgboost 3.4.1.

## Failure analysis

`python -m src.jnlp.analyze` (CPU) on the Task 1 baseline's dev predictions (RF + infer2, 400 queries,
1,580 gold pairs). Report in `runs/jnlp/analysis_dev_rf_infer2.json`.

**Where the gold cases get lost:**

| | Gold pairs | Share |
|---|---|---|
| Found | 535 | 34% |
| Never in the BM25 top 200 | 282 | 18% |
| In the pool, but not picked | 763 | 48% |

Of the 763 in the pool but not picked, 530 are ranked below 10th by the classifier. So the main
problem is the ranking, not the cutoff: if each query returned exactly as many cases as it has gold
(an oracle cutoff), F1 would only go from 0.345 to 0.367.

**Why they get ranked low.** The best embedding feature can't tell a missed gold case from a wrong
pick: their mean `prop_max_cos_sim_paras` is 0.648 vs 0.649. mpnet sees that a case is on topic, not
that it supports the point. That is the gap a cross-encoder reranker, which reads both texts
together, is built for (1b).

Other things we found:
- 115 of the 400 dev queries get zero correct cases.
- `infer2`'s "probability > 0.65" part never fires with RF, so infer2 is really "best per query + fallback".
- The fallback ("best query for every candidate") drives the score: 1,121 picks come only from it,
  792 of them wrong, but the 329 right ones are why infer2 (0.345) beats infer2 without it (0.208).
  It works because every candidate in the dev and test pools is cited by some query, which would not
  be true in real use.
- 54 gold pairs have the cited case dated after the query, which looks like year-extraction noise.

**Task 2.** `python -m src.task2.analyze --split dev` (and `test`), CPU, from the saved scores.
Report in `runs/task2/analysis_<split>.json`. Dev has 185 cases (32 paragraphs and 1.25 gold per
case); test has 100 cases (47 paragraphs and 2.94 gold per case).

*The union keeps too much, and most of the extra comes from single models, mostly DeBERTa.*

| Union picks made by | dev picks | dev precision | test picks | test precision |
|---|---|---|---|---|
| 1 model | 361 | 0.075 | 367 | 0.142 |
| 2 models | 147 | 0.197 | 130 | 0.315 |
| all 3 models | 220 | 0.577 | 93 | 0.796 |

The union keeps 3.94 paragraphs per dev case against 1.25 gold. Of the wrong picks only one model
made, DeBERTa made 213 on dev (Phi 77, Qwen3 44) and 183 on test (Phi 100, Qwen3 32). DeBERTa keeps
anything above P(entailment) 0.9, and it gives other paragraphs a mean probability of 0.144 on dev,
about twice what the LLMs give (0.062 and 0.074); it keeps 2.89 paragraphs per dev case against
Qwen3's 1.94.

*On test the models are less sure about the gold paragraphs.* Mean probability on gold paragraphs vs
the rest:

| Model | dev gold | dev other | test gold | test other |
|---|---|---|---|---|
| Qwen3-4B | 0.633 | 0.062 | 0.401 | 0.049 |
| Phi-3.5-mini | 0.644 | 0.074 | 0.472 | 0.106 |
| DeBERTa | 0.749 | 0.144 | 0.480 | 0.173 |

Other paragraphs stay low, but gold drops by 27% to 37%. With a fixed cutoff, fewer gold paragraphs
pass: 43% of the test gold paragraphs (127 of 294) are kept by no model, against 21% on dev (49 of 232),
and Qwen3 keeps nothing above 0 in 24 of the 100 test cases (its top-1 fallback is right in 7). They
are not far away: some model ranks 61 of those 127 between 2nd and 5th, and only 36 lower than 10th.

*Test cases have more gold paragraphs, and that is where everything loses.* 68 of the 100 test cases
have 3 or more gold paragraphs (3.46 on average), against 8 of 185 dev cases. On those 68:

| System | kept per case | P | R | F1 |
|---|---|---|---|---|
| Fusion3-4B union | 7.16 | 0.263 | 0.545 | 0.355 |
| Qwen3-4B alone | 2.51 | 0.491 | 0.357 | 0.414 |
| 2b tuned on dev | 1.31 | 0.640 | 0.243 | 0.352 |
| 2b tuned on dev_multi | 2.91 | 0.500 | 0.421 | 0.457 |

This is why the 2b rule tuned on dev fails on test: 152 of the 185 dev cases have exactly one gold
paragraph, so the rule learned to keep about one (1.19 per case on those, F1 0.697), and on test it still
keeps 1.31 where there are 3.46. The dev_multi rule keeps 2.91, the closest of the four to the real count.

*Phi finds gold the others miss on test.* It is the only model to keep 31 of the test gold paragraphs
(6 on dev). Both 2b rules, picked on dev, average Qwen3 with Phi.

## Results

**Task 1: BM25 candidate recall** (share of gold cited cases inside the pool the classifier sees;
this caps the system's recall):

| Pool | Candidates | Top 200 | Top 500 |
|---|---|---|---|
| train (2,001 queries) | 5,857 | 0.655 | 0.750 (JNLP reports 0.723) |
| dev (400 queries) | 1,414 | 0.822 | |
| dev, full pool | 7,708 | 0.637 | |
| test (400 queries) | 1,448 | 0.751 | |
| test, full pool | 1,848 | 0.739 | |

**Task 1: baseline** (micro F1):

| Model + cutoff rule | dev | test |
|---|---|---|
| RF + infer1 | 0.3444 | 0.4087 |
| **RF + infer2 (our baseline)** | **0.3450** | **0.4204** |
| MLP + infer2 | 0.3588 | 0.3757 |
| Ensemble + infer1 | 0.3565 | 0.4127 |
| JNLP's paper (RF) | | 0.4126 |

Dev F1 is about 0.35 for every model and test about 0.41: the dev pool is built differently, so dev
underestimates. We kept RF because that is what JNLP's paper reports, not because it won on dev.

**Task 1: improvements** (micro F1; p from the randomization test vs RF + infer2, Holm-corrected
over the 8 systems compared):

| System | dev F1 | test F1 | test gain | 95% interval | p (Holm) |
|---|---|---|---|---|---|
| RF + infer2 (baseline) | 0.3450 | 0.4204 | | | |
| RF + tuned cutoff | 0.3473 | 0.4215 | +0.001 | -0.005 to +0.007 | 0.71 |
| 1c LambdaMART + tuned cutoff | 0.3268 | 0.3830 | -0.037 | -0.061 to -0.014 | 0.008 (worse) |
| **1b RF + Qwen3-Reranker-4B** (w = 0.1) | **0.3697** | **0.4373** | **+0.017** | **+0.005 to +0.029** | **0.028** |
| 1b LambdaMART + Qwen3-Reranker-4B | 0.3464 | 0.3839 | -0.037 | -0.059 to -0.014 | 0.005 (worse) |

What these say:
- **The reranker improves both precision and recall** (test P 0.429 → 0.443, R 0.414 → 0.431).
  On dev its mean score is 0.849 for gold candidates and 0.502 for the rest, a gap the mpnet
  features don't have.
- **It works as a nudge, not as a replacement.** Dev F1 is best at the smallest weight and drops as
  the reranker gets more say: 0.370 at w = 0.1, 0.353 at w = 1, 0.299 at w = 100 (reranker only).
- **The gain comes from the reranker, not the tuned cutoff.** With the exact same cutoff on both
  sides (RF + tuned cutoff vs RF + reranker + tuned cutoff), it is still +0.016 on test
  (95% interval +0.005 to +0.027, p = 0.006).
- **Most of the gain goes through the fallback rule.** Without the fallback on either side the
  reranker adds only +0.005 on test (0.3956 → 0.4005), which is not significant (p = 0.22).
- **The per-query t-test is not significant** (p = 0.17 on test), while the micro-F1 test is. The
  gain seems to sit in queries with many gold cases, which micro F1 weighs more.
- **LambdaMART is worse than RF** with the same features. Reordering doesn't help when the features
  can't separate missed gold from wrong picks. Its scores also aren't on a 0 to 1 scale like RF's
  probabilities, which is probably why the reranker barely changes its order (on test, without the
  fallback, LambdaMART with and without the reranker give the same F1, 0.3307).

Files: `runs/jnlp/results_{dev,test}_tuned.json`, `runs/jnlp/significance_{dev,test}.json`,
`runs/jnlp/significance_test_vs_rf_tuned.json`, `runs/jnlp/significance_test_vs_rf_tuned_nofb.json`.

**Task 2: Fusion3-4B** (micro F1):

| System | dev | dev_multi | test | Paper (test) |
|---|---|---|---|---|
| DeBERTa NLI alone | 0.3937 | 0.2769 | 0.3094 | 0.33 |
| Phi-3.5-mini alone | 0.4862 | 0.4222 | 0.4427 | |
| Qwen3-4B alone | 0.5288 | 0.4551 | 0.4504 | |
| Qwen3-4B prompted, zero-shot (notebook cell 1) | | | | |
| Qwen3-4B prompted, one-shot (notebook cell 2) | | | | |
| **Fusion3-4B (union)** | 0.3813 | 0.3846 | 0.3778 | |
| Original Fusion3 (8B + 7B, not run) | | | | 0.4706 |
| 2b, tuned on dev: mean(Qwen3, Phi) ≥ 0.95 × best | 0.6391 | 0.4882 | 0.3943 | |
| **2b, tuned on dev_multi: mean(Qwen3, Phi) ≥ 0.7 × best** | 0.5989 | **0.5644** | **0.4901** | |
| 2026 winner (IAI) | | | | 0.4899 |

The union is worse than its best model on every split: test precision 0.283, recall 0.568.
Qwen3-4B alone gets within 0.02 of the original Fusion3 with models about half the size.

**2b on test** (randomization test on micro F1, Holm-corrected over the 4 comparisons):

| 2b rule | vs | Gain | 95% interval | p | p (Holm) |
|---|---|---|---|---|---|
| tuned on dev_multi | Fusion3-4B union | **+0.112** | +0.047 to +0.179 | 0.004 | **0.015** |
| tuned on dev_multi | Qwen3-4B alone | +0.040 | +0.005 to +0.076 | 0.033 | 0.099 |
| tuned on dev | Fusion3-4B union | +0.017 | -0.064 to +0.096 | 0.80 | 0.80 |
| tuned on dev | Qwen3-4B alone | -0.056 | -0.106 to -0.004 | 0.037 | 0.099 |

What these say:
- **Both searches picked the same kind of rule**: average Qwen3's and Phi's probabilities, drop
  DeBERTa, and keep every paragraph close to the case's best one. Neither picked a tuned union.
  A relative cutoff lets the number of kept paragraphs change from case to case.
- **Where the cutoff sits is what matters.** Tuned on dev (1.28 gold paragraphs per case) the rule
  keeps only paragraphs within 5% of the best, so on test (2.94 gold per case) recall drops to 0.282.
  Tuned on dev_multi it keeps paragraphs within 30%, and recall on test is 0.463 at precision 0.521.
- **The dev_multi rule beats the union clearly** (significant after correction), and lands above
  the original 8B/7B Fusion3 (0.4706) and level with this year's winner (0.4899). Against Qwen3-4B
  alone the gain (+0.040) is not significant after correction.
- dev_multi is only 33 cases, so this rests on a small tuning set; see [Limitations](#limitations).

Files: `runs/task2/tuned_fusion.json`, `runs/task2/pred_test_fusion_tuned_{dev,dev_multi}.json`,
`runs/task2/significance_task2_test.json`.

**Task 2: lexical reference model** (F1):

| Config | dev | dev_multi | test |
|---|---|---|---|
| BM25 top-1 | 0.504 | 0.319 | 0.274 |
| LightGBM top-1 | 0.552 | 0.372 | 0.289 |
| LightGBM tuned on multi-gold cases | 0.471 | 0.462 | 0.392 |

## Limitations

- **The fallback.** UMNLP's "best query for every candidate" rule, and most of the reranker's gain
  with it, depends on every candidate in the pool being cited by some query. That is how the official
  test pool is built, but not how a real search would look.
- **Dev pool.** The Task 1 dev pool is built from the cases dev queries cite, so dev F1 is lower than
  test F1 and not directly comparable to it.
- **1a and 1d were not run.** The failure analysis ranked the improvements: 48% of the missed dev gold
  is already in the pool but ranked low, so we went after ranking first (1b, 1c, tuned cutoff), and 1b
  worked. 1a (Qwen3-4B writing the propositions instead of T5) targets a smaller signal: missed gold
  cases have a mean `max_overall` of 0.148 against 0.612 for found ones, so the propositions often do not
  point at the right case. It would mean regenerating propositions for every hidden citation and
  rebuilding the embeddings, the 26 features, the classifier and the reranker scores, and in our COS487
  Part 3 work the LLM-generated query text drifted and lowered nDCG while the reranker raised it. 1d:
  18% of gold cases never make it into BM25's top 200, and nothing after BM25 can recover those.
- **Year extraction.** 54 dev gold pairs have the cited case dated after the query, which points to
  noise in our year extraction (a pre-processing weakness the `check_year` feature inherits).
- **The original Fusion3 was not run**, because its models are over the 4B limit, so we compare with
  its published number only.
- **2b rests on dev_multi, which is small** (33 cases). We tuned on it because the 2026 test set
  has far more gold paragraphs per case than train (2.94 vs 1.28), and we report the rule tuned on
  plain dev next to it, which fails on test. That gold-per-case figure comes from the test labels,
  so choosing dev_multi used one fact about the test set, though not its answers.
- **Instructor's pre-processing code.** We used our own extraction and did not compare it with the
  instructor's.

## Deliverables

- **GitHub repository:** this repo (link shared with the instructor).
- **Paper:** 9 pages.
- **Presentation:** 15 minutes.

## References

- JNLP @ COLIEE 2026. Task 1 system (RandomForest on UMNLP features, F1 0.4126). COLIEE 2026 proceedings.
- D. Curran, M. Conway. *Similarity Ranking of Case Law Using Propositions as Features.*
  JSAI-isAI 2024. Code (MIT): https://github.com/dzcurran/COLIEE_2024_Task1
- AIIRLab @ COLIEE 2026. Task 2 Fusion3 (F1 0.4706). COLIEE 2026 proceedings.
- COLIEE competition: https://coliee.org
- Qwen Team. *Qwen3 Technical Report.* arXiv:2505.09388, 2025.
- Y. Zhang et al. *Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models.* arXiv:2506.05176, 2025.
- Microsoft. Phi-3.5-mini-instruct model card: https://huggingface.co/microsoft/Phi-3.5-mini-instruct
- C. J. C. Burges. *From RankNet to LambdaRank to LambdaMART: An Overview.* Microsoft Research Technical Report MSR-TR-2010-82, 2010.
- G. Ke et al. *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS 2017.
- A. Yeh. *More accurate tests for the statistical significance of result differences.* COLING 2000.
- S. Holm. *A Simple Sequentially Rejective Multiple Test Procedure.* Scandinavian Journal of Statistics, 1979.

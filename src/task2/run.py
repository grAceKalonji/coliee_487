"""Task 2 lexical reference model (not the baseline): BM25 + simple features -> LightGBM -> relative cutoff.

The Task 2 baseline is the Fusion3 reproduction (src/task2/fusion3.py). This CPU-only model is a
cheap comparison row, and its features are reused when model scores are fused.

Run:
    python -m src.task2.run            # train on split "train", report on dev + dev_multi
    python -m src.task2.run --test     # train on all train cases, score the 2026 test set (final numbers only)

How the cutoff is tuned without touching dev:
    5-fold out-of-fold (OOF) scores on the training cases -> grid-search (ratio, max_n) on them.
    Two tunings are reported: on all training cases, and on training cases with 2+ gold
    paragraphs ("multi"), which look more like the test set (DECISIONS.md D8).
Writes:  runs/task2/pred_{dev,test}_<config>.json   {case: [pid, ...]}
"""
import argparse
import random

import lightgbm as lgb
import numpy as np

from src.evaluate import micro_f1
from src.preprocess import load_json, save_json
from src.task2 import features, select
from src.task2.data import (PROCESSED, RUNS, TEST_DIR, TEST_LABELS, TRAIN_DIR, TRAIN_LABELS,
                            load_cases, make_splits, normalize_labels)

SEED = 2026
FOLDS = 5
PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=20,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
              random_state=SEED, verbose=-1)


def fit(data):
    model = lgb.LGBMClassifier(**PARAMS)
    model.fit(np.asarray(data["X"]), data["y"])
    return model


def case_scores(data, values):
    """Group per-row values into {case: {pid: value}}."""
    out = {}
    for c, p, v in zip(data["case"], data["pid"], values):
        out.setdefault(c, {})[p] = float(v)
    return out


def subset(data, keep_cases):
    keep = set(keep_cases)
    idx = [i for i, c in enumerate(data["case"]) if c in keep]
    return {k: ([data[k][i] for i in idx] if data[k] is not None else None) for k in data}


def oof_scores(data, case_ids):
    """Out-of-fold model probabilities for every training case (folds split by case)."""
    ids = sorted(case_ids)
    random.Random(SEED).shuffle(ids)
    out = {}
    for k in range(FOLDS):
        held = ids[k::FOLDS]
        model = fit(subset(data, set(ids) - set(held)))
        part = subset(data, held)
        out.update(case_scores(part, model.predict_proba(np.asarray(part["X"]))[:, 1]))
    return out


def bm25_scores(data):
    """BM25-only baseline score: the fragment BM25 ratio feature."""
    col = features.FEATURES.index("bm25_frag_ratio")
    return case_scores(data, [row[col] for row in data["X"]])


def report(name, preds, gold_sets):
    parts = []
    for label, gold in gold_sets.items():
        s = micro_f1({c: preds[c] for c in gold}, gold)
        parts.append(f"{label}: P={s['precision']:.3f} R={s['recall']:.3f} F1={s['f1']:.4f}")
    print(f"{name:<34} " + " | ".join(parts))


def evaluate_configs(train_scores, eval_scores, labels, gold_sets, tag):
    """Tune cutoffs on train_scores, apply to eval_scores, print rows, return predictions."""
    multi = {c: s for c, s in train_scores.items() if len(labels[c]) >= 2}
    configs = {"top1": (1.0, 1)}
    r, m, _ = select.tune(train_scores, labels)
    configs["tuned_all"] = (r, m)
    r, m, _ = select.tune(multi, labels)
    configs["tuned_multi"] = (r, m)
    out = {}
    for name, (r, m) in configs.items():
        preds = select.predict(eval_scores, r, m)
        report(f"{tag} {name} (r={r}, max={m})", preds, gold_sets)
        out[f"{tag}_{name}"] = preds
    return out


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="final run on the 2026 test set")
    args = parser.parse_args(argv)

    labels = normalize_labels(load_json(TRAIN_LABELS))
    train_cases = load_cases(TRAIN_DIR)

    if args.test:
        fit_ids = sorted(labels)
        eval_cases = load_cases(TEST_DIR)
        eval_labels = normalize_labels(load_json(TEST_LABELS))
        gold_sets = {"test": eval_labels}
        split_name = "test"
    else:
        split = make_splits(labels)
        save_json(split, PROCESSED / "split.json")
        fit_ids = split["train"]
        eval_cases = train_cases
        eval_labels = labels
        gold_sets = {"dev": {c: labels[c] for c in split["dev"]},
                     "dev_multi": {c: labels[c] for c in split["dev_multi"]}}
        split_name = "dev"
    eval_ids = sorted(next(iter(gold_sets.values())))

    train_data = features.build(train_cases, fit_ids, labels)
    eval_data = features.build(eval_cases, eval_ids)
    all_labels = {**labels, **eval_labels}

    print(f"train cases={len(fit_ids)} rows={len(train_data['X'])} pos={sum(train_data['y'])} | "
          f"{split_name} cases={len(eval_ids)}")

    runs = {}
    runs.update(evaluate_configs(bm25_scores(train_data), bm25_scores(eval_data),
                                 all_labels, gold_sets, "bm25"))
    oof = oof_scores(train_data, fit_ids)
    model = fit(train_data)
    eval_scores = case_scores(eval_data, model.predict_proba(np.asarray(eval_data["X"]))[:, 1])
    runs.update(evaluate_configs(oof, eval_scores, all_labels, gold_sets, "lgbm"))

    imp = sorted(zip(features.FEATURES, model.feature_importances_), key=lambda x: -x[1])
    print("feature importance (splits):", ", ".join(f"{n}={v}" for n, v in imp))

    for name, preds in runs.items():
        save_json(preds, RUNS / f"pred_{split_name}_{name}.json")


if __name__ == "__main__":
    main()

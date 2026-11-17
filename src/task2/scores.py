"""Shared helpers for model score files and the train/eval case lists.

Every scorer (LLM, NLI, later monoT5) writes  runs/task2/scores/<name>_<split>.json
as {case_id: {paragraph_id: score}}, so fusion and evaluation can run on any machine.

split = "dev":  models trained on the "train" split, scored on dev cases.
split = "test": models trained on all train cases, scored on the 2026 test cases.
"""
import random

from src.preprocess import load_json, save_json
from src.task2.data import (RUNS, TEST_DIR, TEST_LABELS, TRAIN_DIR, TRAIN_LABELS, load_cases,
                            make_splits, normalize_labels)

SCORES = RUNS / "scores"


def score_path(name, split):
    return SCORES / f"{name}_{split}.json"


def save_scores(scores, name, split):
    save_json(scores, score_path(name, split))


def load_scores(name, split):
    return load_json(score_path(name, split))


def setup(split):
    """Return (train_cases, train_labels, fit_ids, eval_cases, gold_sets) for a split.

    gold_sets maps a report name to {case: [gold pids]}.
    """
    labels = normalize_labels(load_json(TRAIN_LABELS))
    train_cases = load_cases(TRAIN_DIR)
    if split == "test":
        eval_cases = load_cases(TEST_DIR)
        test_labels = normalize_labels(load_json(TEST_LABELS))
        return train_cases, labels, sorted(labels), eval_cases, {"test": test_labels}
    if split != "dev":
        raise ValueError("split must be 'dev' or 'test'")
    s = make_splits(labels)
    gold_sets = {"dev": {c: labels[c] for c in s["dev"]},
                 "dev_multi": {c: labels[c] for c in s["dev_multi"]}}
    return train_cases, labels, s["train"], train_cases, gold_sets


def hold_out(case_ids, fraction=0.1, seed=2026):
    """Split case ids into (fit, val) for early stopping, by case."""
    ids = sorted(case_ids)
    random.Random(seed).shuffle(ids)
    n_val = max(1, int(len(ids) * fraction))
    return sorted(ids[n_val:]), sorted(ids[:n_val])


def pairs(cases, labels, case_ids, neg_ratio, seed=2026):
    """Training pairs (case, pid, label) with gold positives and random negatives.

    For each positive, up to neg_ratio non-gold paragraphs of the same case are sampled
    at random, as in AIIRLab Fusion3 (3:1 for the LLMs, 5:1 for DeBERTa).
    """
    rng = random.Random(seed)
    out = []
    for c in sorted(case_ids):
        gold = set(labels[c])
        pids = sorted(cases[c]["paragraphs"])
        negatives = [p for p in pids if p not in gold]
        rng.shuffle(negatives)
        n_neg = min(len(negatives), neg_ratio * len(gold))
        out += [(c, p, 1) for p in sorted(gold) if p in cases[c]["paragraphs"]]
        out += [(c, p, 0) for p in negatives[:n_neg]]
    return out


def select_threshold(scores, threshold):
    """Paragraphs with score > threshold; if none, the single best one (fallback)."""
    if not scores:
        return []
    keep = sorted((p for p, s in scores.items() if s > threshold), key=lambda p: (-scores[p], p))
    return keep or [max(sorted(scores), key=lambda p: scores[p])]

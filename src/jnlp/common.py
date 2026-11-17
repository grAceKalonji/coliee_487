"""Paths, case lists and storage shared by the JNLP stages."""
import os
import pickle
from pathlib import Path

from src.preprocess import (PROCESSED, RUNS, TEST_CASES, TEST_LABELS, TEST_QUERIES, TRAIN_CASES,
                            TRAIN_LABELS, load_json, make_dev_split)

OUT = PROCESSED / "jnlp"
RUN_DIR = RUNS / "jnlp"
CHECKPOINTS = Path("checkpoints/jnlp")
# UMNLP's 2,201 hand-written proposition examples (files/t5_train_data.csv in their repo)
T5_DATA = Path(os.environ.get("UMNLP_T5_DATA", "data/umnlp/t5_train_data.csv"))

SETS = {"train": TRAIN_CASES, "test": TEST_CASES}


def save_pickle(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def train_labels():
    return load_json(TRAIN_LABELS)


def test_queries():
    return sorted(load_json(TEST_QUERIES))


def queries(set_name):
    return sorted(train_labels()) if set_name == "train" else test_queries()


def split_queries(split):
    """(fit queries, eval queries, eval labels or None) for split "dev" or "test"."""
    labels = train_labels()
    if split == "dev":
        s = make_dev_split(labels.keys())
        return s["train"], s["dev"], {q: labels[q] for q in s["dev"]}
    if split == "test":
        test_labels = load_json(TEST_LABELS) if Path(TEST_LABELS).exists() else None
        return sorted(labels), test_queries(), test_labels
    raise ValueError("split must be 'dev' or 'test'")

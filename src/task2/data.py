"""Task 2 data: load cases, fix labels, make dev splits.

Each case folder holds:
    base_case.txt          the query case, with the fragment's spot suppressed
    entailed_fragment.txt  the decision fragment we must find support for
    paragraphs/NNN.txt     paragraphs of the noticed case (the candidates)

Run:  python -m src.task2.data
Writes:  data/processed/task2/split.json  {"train": [...], "dev": [...], "dev_multi": [...]}

Data location: data/task2/ by default, or set COLIEE_TASK2 to another folder.
"""
import os
import random
import re
from pathlib import Path

from src.preprocess import CITATION_MARK, DATE_MARK, load_json, save_json

TASK2 = Path(os.environ.get("COLIEE_TASK2", "data/task2"))
TRAIN_DIR = TASK2 / "task2_train_files_2026" / "cases"
TRAIN_LABELS = TASK2 / "task2_train_files_2026" / "task2_train_labels_2026.json"
TEST_DIR = TASK2 / "task2_test_files_2026"
TEST_LABELS = TASK2 / "task2_test_labels_2026.json"

PROCESSED = Path("data/processed/task2")
RUNS = Path("runs/task2")

# a paragraph file starts with its own number, e.g. "[12]"
PARA_NUMBER = re.compile(r"^\s*\[\d+\]")
SPACES = re.compile(r"\s+")


def normalize_labels(raw):
    """Return {case_id: sorted list of paragraph ids}.

    Train labels mix lists and comma-joined strings ("036.txt, 037.txt");
    test labels are all strings. Calling len() on a string counts characters,
    so everything is turned into a list here once.
    """
    out = {}
    for case_id, value in raw.items():
        items = value.split(",") if isinstance(value, str) else value
        out[case_id] = sorted({x.strip() for x in items if x.strip()})
    return out


def read_text(path):
    with open(path, encoding="utf-8", errors="ignore") as f:
        return f.read()


def clean(text):
    """Drop suppression markers and the leading paragraph number, squash whitespace.

    The fragment and paragraphs are NOT truncated (see docs/DECISIONS.md D10).
    """
    text = PARA_NUMBER.sub(" ", text)
    text = DATE_MARK.sub(" ", CITATION_MARK.sub(" ", text))
    return SPACES.sub(" ", text).strip()


def base_context(base_text, window=100):
    """Words around every suppressed spot in the base case, joined.

    Most base cases have one marker, ~10% have 2+, ~3% have none (-> "").
    """
    pieces = CITATION_MARK.split(base_text)
    windows = []
    for i in range(1, len(pieces)):
        before = pieces[i - 1].split()
        after = pieces[i].split()
        windows.append(" ".join(before[-window:] + after[:window]))
    return " ".join(windows)


def load_case(folder):
    """One case -> {"fragment", "context", "paragraphs": {pid: text}} (pids sorted)."""
    folder = Path(folder)
    paragraphs = {p.name: clean(read_text(p)) for p in sorted((folder / "paragraphs").glob("*.txt"))}
    return {
        "fragment": clean(read_text(folder / "entailed_fragment.txt")),
        "context": clean(base_context(read_text(folder / "base_case.txt"))),
        "paragraphs": paragraphs,
    }


def load_cases(cases_dir):
    """{case_id: case} for every case folder under cases_dir."""
    return {d.name: load_case(d) for d in sorted(Path(cases_dir).iterdir()) if d.is_dir()}


def make_splits(labels, dev_fraction=0.2, seed=2026):
    """Random dev split plus "dev_multi": dev cases with 2+ gold paragraphs.

    dev_multi mimics the 2026 test set (2.94 gold per case vs 1.28 in train),
    see docs/DECISIONS.md D8.
    """
    ids = sorted(labels)
    random.Random(seed).shuffle(ids)
    n_dev = int(len(ids) * dev_fraction)
    dev = sorted(ids[:n_dev])
    return {
        "train": sorted(ids[n_dev:]),
        "dev": dev,
        "dev_multi": [c for c in dev if len(labels[c]) >= 2],
    }


def main():
    labels = normalize_labels(load_json(TRAIN_LABELS))
    split = make_splits(labels)
    save_json(split, PROCESSED / "split.json")
    print({k: len(v) for k, v in split.items()})


if __name__ == "__main__":
    main()

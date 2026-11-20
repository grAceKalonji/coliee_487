"""Fusion3 (AIIRLab @ COLIEE 2026): union of three models' selections. Task 2 baseline.

Each model selects its own paragraphs, then the union is returned:
    qwen3, phi (Fusion3-4B) and llama, qwen (original):
                  log P(YES) - log P(NO) > 0, else top-1   (DECISIONS.md D21)
    deberta:      P(entailment) > 0.9, else top-1           (paper)
Reads the score files written by src.task2.llm_scorer and src.task2.nli; runs on CPU.

Run:
    python -m src.task2.fusion3 --split dev
    python -m src.task2.fusion3 --split test             # final numbers only
    python -m src.task2.fusion3 --split dev --models qwen_full llama_full deberta
    (default --models: qwen3 phi deberta = Fusion3-4B)
Writes:  runs/task2/pred_<split>_fusion3.json
"""
import argparse

from src.evaluate import micro_f1
from src.preprocess import load_json, save_json
from src.task2.data import RUNS, TEST_LABELS, TRAIN_LABELS, make_splits, normalize_labels
from src.task2.scores import load_scores, select_threshold

THRESHOLDS = {"qwen3": 0.0, "phi": 0.0, "llama": 0.0, "qwen": 0.0, "deberta": 0.9}


def threshold_for(name):
    return THRESHOLDS[name.split("_")[0]]


def union(selections):
    """selections: list of {case: [pid]} -> {case: sorted union}."""
    out = {}
    for sel in selections:
        for c, pids in sel.items():
            out.setdefault(c, set()).update(pids)
    return {c: sorted(p) for c, p in out.items()}


def gold_sets(split):
    if split == "test":
        return {"test": normalize_labels(load_json(TEST_LABELS))}
    labels = normalize_labels(load_json(TRAIN_LABELS))
    s = make_splits(labels)
    return {"dev": {c: labels[c] for c in s["dev"]},
            "dev_multi": {c: labels[c] for c in s["dev_multi"]}}


def report(name, preds, golds):
    parts = []
    for label, gold in golds.items():
        s = micro_f1({c: preds.get(c, []) for c in gold}, gold)
        parts.append(f"{label}: P={s['precision']:.3f} R={s['recall']:.3f} F1={s['f1']:.4f}")
    print(f"{name:<22} " + " | ".join(parts))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--models", nargs="+", default=["qwen3", "phi", "deberta"])   # Fusion3-4B
    args = ap.parse_args(argv)

    golds = gold_sets(args.split)
    selections = []
    for name in args.models:
        sel = {c: select_threshold(s, threshold_for(name))
               for c, s in load_scores(name, args.split).items()}
        report(name, sel, golds)
        selections.append(sel)
    fused = union(selections)
    report("fusion3 (union)", fused, golds)
    save_json(fused, RUNS / f"pred_{args.split}_fusion3.json")


if __name__ == "__main__":
    main()

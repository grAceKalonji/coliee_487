"""Task 2 cutoff: decide which paragraphs to return for each case.

Relative rule (DECISIONS.md D13): keep paragraphs whose score >= ratio * case max,
at least 1, at most max_n. Top-1 is the special case ratio=1.0, max_n=1.
"""
from src.evaluate import micro_f1

RATIOS = [round(0.05 * i, 2) for i in range(4, 21)]   # 0.20 .. 1.00
MAX_NS = [1, 2, 3, 4, 5, 6]


def select(scores, ratio, max_n, min_n=1):
    """scores: {pid: score >= 0}. Returns chosen pids, best first."""
    order = sorted(scores, key=lambda p: (-scores[p], p))
    if not order:
        return []
    top = scores[order[0]]
    keep = [p for p in order if scores[p] >= ratio * top][:max_n]
    return keep if len(keep) >= min_n else order[:min_n]


def predict(case_scores, ratio, max_n):
    """case_scores: {case: {pid: score}} -> {case: [pid, ...]}."""
    return {c: select(s, ratio, max_n) for c, s in case_scores.items()}


def tune(case_scores, labels, ratios=RATIOS, max_ns=MAX_NS):
    """Grid-search (ratio, max_n) by micro F1 over the cases in case_scores.

    Returns (ratio, max_n, f1). Ties go to the first setting tried.
    """
    gold = {c: labels[c] for c in case_scores}
    best = None
    for r in ratios:
        for m in max_ns:
            f1 = micro_f1(predict(case_scores, r, m), gold)["f1"]
            if best is None or f1 > best[2]:
                best = (r, m, f1)
    return best

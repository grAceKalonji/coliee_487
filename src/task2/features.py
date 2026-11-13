"""Task 2 features: one row per (case, paragraph).

Cheap, CPU-only signals (step 1 baseline). Later models (monoT5, LLM, NLI) are
added as extra columns, so the learned fusion sees everything (DECISIONS.md D12).

Each case is its own small BM25 collection: the paragraphs of the noticed case.
"""
from collections import Counter
from statistics import median

from src.bm25 import build_index, score
from src.preprocess import tokenize

FEATURES = [
    "bm25_frag", "bm25_frag_ratio", "bm25_frag_rank", "bm25_frag_rr",
    "bm25_ctx", "bm25_ctx_ratio", "bm25_ctx_rank",
    "overlap_frag", "overlap_ctx",
    "neighbor_frag_ratio",
    "length_chars", "length_rel", "n_paragraphs",
    "position", "is_first", "is_last",
]


def ranks(scores):
    """{pid: rank} with rank 1 = highest score (ties broken by pid)."""
    order = sorted(scores, key=lambda p: (-scores[p], p))
    return {p: i for i, p in enumerate(order, start=1)}


def ratio(scores):
    """{pid: score / case max}; 0 when the case max is 0."""
    top = max(scores.values(), default=0.0)
    return {p: (s / top if top > 0 else 0.0) for p, s in scores.items()}


def overlap(query_tokens, para_tokens):
    """Share of the query's distinct words that appear in the paragraph."""
    q = set(query_tokens)
    return len(q & set(para_tokens)) / len(q) if q else 0.0


def case_features(case):
    """Return (pids, rows) for one case; rows[i] follows FEATURES order."""
    pids = list(case["paragraphs"])
    tokens = {p: tokenize(case["paragraphs"][p]) for p in pids}
    index = build_index({p: {"tokens": t} for p, t in tokens.items()})
    frag_tokens = tokenize(case["fragment"])
    ctx_tokens = tokenize(case["context"])

    def bm25(query_tokens):
        found = score(Counter(query_tokens), index) if query_tokens else {}
        return {p: found.get(p, 0.0) for p in pids}

    frag = bm25(frag_tokens)
    ctx = bm25(ctx_tokens)
    frag_ratio, frag_rank = ratio(frag), ranks(frag)
    ctx_ratio, ctx_rank = ratio(ctx), ranks(ctx)

    lengths = {p: len(case["paragraphs"][p]) for p in pids}
    mid = median(lengths.values()) or 1
    n = len(pids)

    rows = []
    for i, p in enumerate(pids):
        neighbors = [frag_ratio[pids[j]] for j in (i - 1, i + 1) if 0 <= j < n]
        rows.append([
            frag[p], frag_ratio[p], frag_rank[p], 1.0 / frag_rank[p],
            ctx[p], ctx_ratio[p], ctx_rank[p],
            overlap(frag_tokens, tokens[p]), overlap(ctx_tokens, tokens[p]),
            max(neighbors, default=0.0),
            lengths[p], lengths[p] / mid, n,
            i / (n - 1) if n > 1 else 0.0, float(i == 0), float(i == n - 1),
        ])
    return pids, rows


def build(cases, case_ids, labels=None):
    """Stack features for many cases.

    Returns {"X": rows, "y": 0/1 or None, "case": case id per row, "pid": paragraph id per row}.
    """
    X, y, case_col, pid_col = [], [], [], []
    for c in case_ids:
        pids, rows = case_features(cases[c])
        gold = set(labels.get(c, [])) if labels else set()
        for p, row in zip(pids, rows):
            X.append(row)
            y.append(int(p in gold))
            case_col.append(c)
            pid_col.append(p)
    return {"X": X, "y": y if labels else None, "case": case_col, "pid": pid_col}

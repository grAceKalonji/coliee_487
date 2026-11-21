"""Cutoff rules tuned on dev, then applied unchanged to test (CPU).

UMNLP's fixed rules (top-2 per query, probability > 0.65) were made for their neural net; with
RandomForest the 0.65 threshold never fires (failure analysis). Here every scorer gets the same
grid, chosen by dev micro F1:
    top-k     the k best candidates per query                      k = 1..5
    thr-q     every candidate scoring above the q-quantile of all  q = 0.90 .. 0.995
              pair scores, plus the best candidate per query
each with and without UMNLP's "best query for every candidate" fallback. The fallback only makes
sense when every pool candidate is cited by some evaluated query (the default dev/test pools),
so the best rule WITH and the best rule WITHOUT it are both kept and reported.
Thresholds are quantiles of the split's own scores (no labels), so the same rule transfers
from dev to test even if a model's score scale shifts a little.
"""
import numpy as np

from src.evaluate import micro_f1
from src.jnlp.model import infer1, infer2, to_predictions

TOP_K = (1, 2, 3, 4, 5)
QUANTILES = (0.90, 0.95, 0.97, 0.98, 0.99, 0.995)


def rule_grid():
    for fb in (True, False):
        for k in TOP_K:
            yield {"kind": "top", "k": k, "fallback": fb}
        for q in QUANTILES:
            yield {"kind": "thr", "q": q, "fallback": fb}


def rule_name(cfg):
    base = f"top{cfg['k']}" if cfg["kind"] == "top" else f"thr{cfg['q']}"
    return base + ("" if cfg["fallback"] else "_nofb")


def apply_rule(ev, scores, cfg):
    """Boolean pick mask for one rule. ev must have a 0..n-1 index."""
    if cfg["kind"] == "top":
        return infer1(ev, scores, per_query=cfg["k"], fallback=cfg["fallback"])
    return infer2(ev, scores, threshold=float(np.quantile(scores, cfg["q"])), fallback=cfg["fallback"])


def predict(ev, scores, eval_q, cfg):
    return to_predictions(ev, apply_rule(ev, scores, cfg), eval_q)


def tune(ev, scores, eval_q, labels):
    """Score every rule on this split. Returns (rows sorted by F1, best with fallback, best without)."""
    rows = []
    for cfg in rule_grid():
        s = micro_f1(predict(ev, scores, eval_q, cfg), labels)
        rows.append({"rule": rule_name(cfg), "cfg": cfg, **{k: round(s[k], 4) for k in ("precision", "recall", "f1")}})
    rows.sort(key=lambda r: -r["f1"])
    best_fb = next(r for r in rows if r["cfg"]["fallback"])
    best_nofb = next(r for r in rows if not r["cfg"]["fallback"])
    return rows, best_fb, best_nofb


def per_query_f1(pred, labels):
    """F1 per query (for paired significance tests)."""
    out = {}
    for q, gold in labels.items():
        p, g = set(pred.get(q, [])), set(gold)
        tp = len(p & g)
        prec = tp / len(p) if p else 0.0
        rec = tp / len(g) if g else 0.0
        out[q] = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return out

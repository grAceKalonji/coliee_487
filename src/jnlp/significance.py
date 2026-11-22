"""Paired significance tests for Task 1: is a system's F1 really better than the baseline's, or luck?

COLIEE's score is micro F1 (hits and misses summed over all queries, then one F1), so a t-test on
per-query F1 tests a different number (macro F1). The main test is therefore approximate
randomization on micro F1 itself (Yeh 2000, the usual test for F1):
  for each of R rounds, every query's predictions are swapped between the two systems with
  probability 0.5 and the micro-F1 difference is recomputed; p = share of rounds whose difference
  is at least as large (either direction) as the real one.
Also reported: a paired bootstrap 95% interval for the difference, and a paired t-test on per-query
F1 (the test COS487 used), plus Holm-adjusted p-values because several systems are compared with
the same baseline.

Run:   python -m src.jnlp.significance --split dev
       python -m src.jnlp.significance --split test
       (--baseline rf_infer2 and --systems rerank_rf_tuned ... to pick files; default: every *tuned* run)
Reads: runs/jnlp/pred_<split>_<name>.json
Writes: runs/jnlp/significance_<split>.json (significance_<split>_vs_<baseline>.json for another baseline)
"""
import argparse

import numpy as np

ROUNDS = 10000
SEED = 2026


def counts(pred, labels):
    """Per query (in sorted order): true positives, false positives, false negatives."""
    qs = sorted(labels)
    tp, fp, fn = [], [], []
    for q in qs:
        p, g = set(pred.get(q, [])), set(labels[q])
        tp.append(len(p & g))
        fp.append(len(p - g))
        fn.append(len(g - p))
    return np.array([tp, fp, fn], dtype=np.int64)          # shape (3, n queries)


def micro_f1(tp, fp, fn):
    """Works on plain sums or on arrays of sums (one per round)."""
    tp, fp, fn = (np.asarray(x, dtype=float) for x in (tp, fp, fn))
    p = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    r = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    return np.divide(2 * p * r, p + r, out=np.zeros_like(tp), where=(p + r) > 0)


def randomization_p(a, b, rounds=ROUNDS, seed=SEED):
    """a, b: counts() of two systems on the same queries. Two-sided p for micro F1(b) - F1(a)."""
    observed = micro_f1(*b.sum(1)) - micro_f1(*a.sum(1))
    rng = np.random.default_rng(seed)
    swap = rng.random((rounds, a.shape[1])) < 0.5
    sa = np.stack([np.where(swap, b[i], a[i]).sum(1) for i in range(3)])
    sb = np.stack([np.where(swap, a[i], b[i]).sum(1) for i in range(3)])
    diffs = micro_f1(*sb) - micro_f1(*sa)
    # +1 on both sides: the real assignment counts as one of the rounds, so p is never exactly 0
    return float(observed), float((np.sum(np.abs(diffs) >= abs(observed) - 1e-12) + 1) / (rounds + 1))


def bootstrap_ci(a, b, rounds=ROUNDS, seed=SEED):
    """95% interval for micro F1(b) - F1(a), resampling queries with replacement."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.shape[1], (rounds, a.shape[1]))
    diffs = micro_f1(*(b[i][idx].sum(1) for i in range(3))) - micro_f1(*(a[i][idx].sum(1) for i in range(3)))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi)


def per_query(c):
    return micro_f1(*c)                                     # F1 of each query on its own


def ttest_p(a, b):
    from scipy.stats import ttest_rel
    fa, fb = per_query(a), per_query(b)
    if np.allclose(fa, fb):
        return 1.0
    return float(ttest_rel(fb, fa).pvalue)


def holm(pvals):
    """Holm step-down adjustment (controls the chance of any false win across all comparisons)."""
    order = np.argsort(pvals)
    m, adj, running = len(pvals), [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def main():
    from src.jnlp.common import RUN_DIR, split_queries
    from src.preprocess import load_json, save_json

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--baseline", default="rf_infer2", help="JNLP reproduction: RF + infer2")
    ap.add_argument("--systems", nargs="*", help="pred file names without pred_<split>_ (default: all *tuned*)")
    args = ap.parse_args()

    _, _, labels = split_queries(args.split)
    if not labels:
        raise SystemExit(f"no labels for {args.split}")
    names = args.systems or sorted(p.stem[len(f"pred_{args.split}_"):]
                                   for p in RUN_DIR.glob(f"pred_{args.split}_*tuned*.json"))
    load = lambda n: counts(load_json(RUN_DIR / f"pred_{args.split}_{n}.json"), labels)
    base = load(args.baseline)
    base_f1 = float(micro_f1(*base.sum(1)))

    rows = []
    for n in names:
        c = load(n)
        diff, p = randomization_p(base, c)
        lo, hi = bootstrap_ci(base, c)
        rows.append({"system": n, "f1": float(micro_f1(*c.sum(1))), "diff": diff,
                     "ci95": [lo, hi], "p_randomization": p, "p_ttest_per_query": ttest_p(base, c)})
    for r, adj in zip(rows, holm([r["p_randomization"] for r in rows])):
        r["p_holm"] = adj

    print(f"\n{args.split}: {len(labels)} queries, baseline {args.baseline} F1={base_f1:.4f}, "
          f"{ROUNDS} rounds\n")
    print(f"{'system':28s} {'F1':>7s} {'diff':>8s} {'95% CI':>19s} {'p':>7s} {'p Holm':>7s} {'p t-test':>8s}")
    for r in sorted(rows, key=lambda r: -r["f1"]):
        star = " *" if r["p_holm"] < 0.05 else ""
        print(f"{r['system']:28s} {r['f1']:7.4f} {r['diff']:+8.4f} "
              f"[{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] {r['p_randomization']:7.4f} "
              f"{r['p_holm']:7.4f} {r['p_ttest_per_query']:8.4f}{star}")
    print("\n* = better or worse than the baseline at p < 0.05 after Holm correction")
    suffix = "" if args.baseline == "rf_infer2" else f"_vs_{args.baseline}"   # extra comparisons keep their own file
    out = RUN_DIR / f"significance_{args.split}{suffix}.json"
    save_json({"baseline": args.baseline, "baseline_f1": base_f1, "rounds": ROUNDS, "seed": SEED,
               "n_queries": len(labels), "systems": rows}, out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()

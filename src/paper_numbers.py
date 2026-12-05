"""Numbers and worked examples for the paper [CPU]. Reads saved results only; changes no file.

Task 1 (1b, the reranker, vs the RF baseline):
  - per-query wins / losses / ties against RF + infer2 and against RF + the same tuned cutoff
  - F1 by how many cases a query cites (1, 2-3, 4-10, more than 10)
  - gold cases found or lost, and how many right picks came from the main rule vs the fallback
  - where gold cases sit in the ranking before and after reranking (moved to 1st, moved up from 10th or lower)
  - the 3 queries that gained most and the 3 that lost most, with the ranks of their gold cases
Task 2 (2b tuned on dev_multi and the prompted rows, vs the Fusion3-4B union and Qwen3-4B alone):
  - per-case wins / losses / ties, and the 3 biggest gains and losses with kept vs gold counts

Run:   python -m src.paper_numbers --split test        (needs the Task 1 and Task 2 runs)
       (Task 2 folders straight in data/: put COLIEE_TASK2=data in front)
Writes: runs/paper_numbers_<split>.json
"""
import argparse
import json
from collections import Counter

import numpy as np

GOLD_BUCKETS = [(1, 1, "1"), (2, 3, "2-3"), (4, 10, "4-10"), (11, 10 ** 6, ">10")]


# ---------------- small helpers (pure, tested) ----------------

def f1_of(pred, gold):
    p, g = set(pred), set(gold)
    tp = len(p & g)
    if not tp:
        return 0.0
    prec, rec = tp / len(p), tp / len(g)
    return 2 * prec * rec / (prec + rec)


def wins_losses(pred_a, pred_b, labels):
    """Per query: does b score higher, lower or the same F1 as a?"""
    c = Counter()
    for q, g in labels.items():
        d = f1_of(pred_b.get(q, []), g) - f1_of(pred_a.get(q, []), g)
        c["b higher" if d > 1e-12 else ("b lower" if d < -1e-12 else "same")] += 1
    return dict(c)


def micro(pred, labels):
    tp = fp = fn = 0
    for q, g in labels.items():
        p, gs = set(pred.get(q, [])), set(g)
        tp += len(p & gs); fp += len(p - gs); fn += len(gs - p)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0}


def by_gold_count(systems, labels, buckets=GOLD_BUCKETS):
    out = {}
    for lo, hi, name in buckets:
        sub = {q: g for q, g in labels.items() if lo <= len(g) <= hi}
        if sub:
            out[name] = {"queries": len(sub), **{s: micro(p, sub) for s, p in systems.items()}}
    return out


def found_and_lost(pred_a, pred_b, labels):
    """Gold pairs b finds that a missed, and gold pairs a found that b loses."""
    new = lost = 0
    for q, g in labels.items():
        gs, a, b = set(g), set(pred_a.get(q, [])), set(pred_b.get(q, []))
        new += len((b - a) & gs)
        lost += len((a - b) & gs)
    return {"gold found only after": new, "gold lost after": lost}


def ranks(ev, scores):
    """Rank (1 = best) of every row within its query, ties broken by pool order."""
    return ev.assign(_s=scores).groupby("query")["_s"].rank(ascending=False, method="first").to_numpy().astype(int)


def rank_moves(r_before, r_after, is_gold):
    rb, ra = r_before[is_gold], r_after[is_gold]
    return {"gold in pool": int(is_gold.sum()),
            "moved up": int((ra < rb).sum()), "moved down": int((ra > rb).sum()), "same": int((ra == rb).sum()),
            "at rank 1 before": int((rb == 1).sum()), "at rank 1 after": int((ra == 1).sum()),
            "from rank 10 or lower to rank 1": int(((rb >= 10) & (ra == 1)).sum()),
            "from rank 10 or lower into the top 5": int(((rb >= 10) & (ra <= 5)).sum()),
            "from the top 5 to below 10": int(((rb <= 5) & (ra > 10)).sum())}


# ---------------- Task 1 ----------------

def task1(split):
    from src.jnlp.analyze import probabilities
    from src.jnlp.common import OUT, RUN_DIR, load_pickle
    from src.jnlp.llm_rerank import candidate_scores, candidates_per_query, load_cache, select_pairs
    from src.jnlp.tune import apply_rule, rule_name
    from src.preprocess import load_json

    ev, p_rf, eval_q, labels, _ = probabilities(split, "rf", False, False)
    p_ltr_path = RUN_DIR / f"scores_{split}_ltr.pkl"
    bases = [p_rf] + ([load_pickle(p_ltr_path)["p"]] if p_ltr_path.exists() else [])
    set_name = "train" if split == "dev" else "test"
    neural = load_pickle(OUT / f"neural_{set_name}.pkl")
    cases = load_pickle(OUT / f"cases_{set_name}.pkl")
    per_q = candidates_per_query(ev, bases)
    jobs = [(q, c, i, j) for q in sorted(per_q) for c, i, j in select_pairs(q, per_q[q], neural, cases)]
    rr, _ = candidate_scores(ev, jobs, load_cache(RUN_DIR / f"rerank_cache_{split}.jsonl"))

    tuned_rr = load_json(RUN_DIR / "tuned_rerank_rf.json")["with_fallback"]
    tuned_rf = load_json(RUN_DIR / "tuned_rf.json")["with_fallback"]
    w, cfg_rr, cfg_rf = tuned_rr["w"], tuned_rr["cfg"], tuned_rf
    combined = p_rf + w * rr
    gold_sets = {q: set(g) for q, g in labels.items()}          # the test pool has no "match" column
    is_gold = np.array([c in gold_sets.get(q, ()) for q, c in zip(ev["query"], ev["candidate"])])

    preds = {"RF + infer2 (baseline)": load_json(RUN_DIR / f"pred_{split}_rf_infer2.json"),
             "RF + tuned cutoff": load_json(RUN_DIR / f"pred_{split}_rf_tuned.json"),
             "RF + reranker (1b)": load_json(RUN_DIR / f"pred_{split}_rerank_rf_tuned.json")}
    base, tuned, rer = preds.values()

    def fallback_split(scores, cfg):
        """Right / wrong picks made by the main rule vs added only by the fallback."""
        with_fb = apply_rule(ev, scores, cfg)
        main = apply_rule(ev, scores, {**cfg, "fallback": False})
        only_fb = with_fb & ~main
        return {"main rule picks": int(main.sum()), "main rule right": int((main & is_gold).sum()),
                "fallback-only picks": int(only_fb.sum()), "fallback-only right": int((only_fb & is_gold).sum())}

    r_before, r_after = ranks(ev, p_rf), ranks(ev, combined)
    gains = sorted(((f1_of(rer.get(q, []), labels[q]) - f1_of(base.get(q, []), labels[q]), q) for q in labels),
                   key=lambda x: (-x[0], x[1]))

    def example(q):
        g = set(labels[q])
        rows = np.where((ev["query"] == q).to_numpy() & is_gold)[0]
        return {"query": q, "gold cases": len(g), "gold in pool": len(rows),
                "baseline picks": len(base.get(q, [])), "baseline hits": len(set(base.get(q, [])) & g),
                "1b picks": len(rer.get(q, [])), "1b hits": len(set(rer.get(q, [])) & g),
                "f1 before": round(f1_of(base.get(q, []), g), 3), "f1 after": round(f1_of(rer.get(q, []), g), 3),
                "gold ranks (RF -> RF + reranker, reranker score)": [
                    (ev["candidate"].iat[i], int(r_before[i]), int(r_after[i]), round(float(rr[i]), 3)) for i in rows]}

    return {"split": split, "queries": len(labels), "w": w, "rule 1b": rule_name(cfg_rr), "rule rf tuned": rule_name(cfg_rf),
            "micro": {k: micro(v, labels) for k, v in preds.items()},
            "per-query vs baseline": wins_losses(base, rer, labels),
            "per-query vs same tuned cutoff": wins_losses(tuned, rer, labels),
            "found and lost vs baseline": found_and_lost(base, rer, labels),
            "by number of cited cases": by_gold_count(preds, labels),
            "main rule vs fallback": {"RF + tuned cutoff": fallback_split(p_rf, cfg_rf),
                                      "RF + reranker (1b)": fallback_split(combined, cfg_rr)},
            "gold rank moves (RF -> RF + reranker)": rank_moves(r_before, r_after, is_gold),
            "reranker score": {"gold": round(float(rr[is_gold & (rr > 0)].mean()), 3),
                               "other": round(float(rr[~is_gold & (rr > 0)].mean()), 3)},
            "biggest gains": [example(q) for d, q in gains[:3] if d > 0],
            "biggest losses": [example(q) for d, q in reversed(gains[-3:]) if d < 0]}


# ---------------- Task 2 ----------------

def task2(split):
    from src.preprocess import load_json
    from src.task2.data import RUNS
    from src.task2.fusion3 import THRESHOLDS, gold_sets, threshold_for, union
    from src.task2.scores import load_scores, score_path, select_threshold

    gold = gold_sets(split)["test" if split == "test" else "dev"]
    raw = {m: load_scores(m, split) for m in ["qwen3", "phi", "deberta"]}
    systems = {"Fusion3-4B union": union([{c: select_threshold(raw[m].get(c, {}), threshold_for(m)) for c in gold}
                                          for m in raw]),
               "Qwen3-4B fine-tuned": {c: select_threshold(raw["qwen3"].get(c, {}), THRESHOLDS["qwen3"]) for c in gold}}
    for name in ["qwen3_zeroshot", "qwen3_oneshot"]:
        if score_path(name, split).exists():
            s = load_scores(name, split)
            systems[f"Qwen3-4B prompted, {name.split('_')[1]}"] = {c: select_threshold(s.get(c, {}), 0.0) for c in gold}
    for obj in ["dev", "dev_multi"]:
        p = RUNS / f"pred_{split}_fusion_tuned_{obj}.json"
        if p.exists():
            systems[f"2b tuned on {obj}"] = load_json(p)

    out = {"split": split, "cases": len(gold), "micro": {k: micro(v, gold) for k, v in systems.items()}, "per-case": {}}
    best = "2b tuned on dev_multi"
    if best in systems:
        for other in ["Fusion3-4B union", "Qwen3-4B fine-tuned"]:
            out["per-case"][f"{best} vs {other}"] = wins_losses(systems[other], systems[best], gold)
        diffs = sorted(((f1_of(systems[best].get(c, []), g) - f1_of(systems["Qwen3-4B fine-tuned"].get(c, []), g), c)
                        for c, g in gold.items()), key=lambda x: (-x[0], x[1]))

        def example(c):
            g = set(gold[c])
            return {"case": c, "gold": len(g), "paragraphs": len(raw["qwen3"].get(c, {})),
                    **{f"{k}: kept/hits": (len(v.get(c, [])), len(set(v.get(c, [])) & g)) for k, v in systems.items()}}
        out["2b vs Qwen3 biggest gains"] = [example(c) for d, c in diffs[:3] if d > 0]
        out["2b vs Qwen3 biggest losses"] = [example(c) for d, c in reversed(diffs[-3:]) if d < 0]
    if "Qwen3-4B prompted, zeroshot" in systems:
        out["per-case"]["fine-tuned vs prompted zero-shot"] = wins_losses(
            systems["Qwen3-4B prompted, zeroshot"], systems["Qwen3-4B fine-tuned"], gold)
    return out


def main(argv=None):
    from src.preprocess import save_json
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    args = ap.parse_args(argv)
    report = {"task1": task1(args.split), "task2": task2(args.split)}
    print(json.dumps(report, indent=1, default=str))
    out = Path("runs") / f"paper_numbers_{args.split}.json"
    save_json(report, out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()

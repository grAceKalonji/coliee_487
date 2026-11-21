"""Failure analysis of the Task 1 JNLP baseline (CPU, dev only by default).

Where does each gold cited case get lost?
    (a) never in the BM25 pool            -> candidate selection problem (improvement 1d)
    (b) in the pool, ranked too low        -> scoring problem (1a propositions, 1b reranker, 1c LTR)
    (c) wrong cases picked instead         -> false positives, split by which part of the cutoff
                                              rule picked them
plus recall by number of propositions and by number of gold cases per query, feature means for
found vs missed vs wrong pairs, RF feature importances, the oracle cutoff (how good the ranking
is if we knew how many cases each query cites), and worked examples to read by hand.

Run on ant (needs data/processed/jnlp/pairs_{train,dev}.pkl and neural_train.pkl):
    python -m src.jnlp.analyze                        # RF + infer2 on dev (our JNLP reproduction)
    python -m src.jnlp.analyze --model ens --rule infer1
Writes:
    runs/jnlp/probs_<split>_<model>.pkl          pair probabilities (reused on later runs)
    runs/jnlp/analysis_<split>_<model>_<rule>.json  all counts + examples
Same random seed as src.jnlp.model, so the F1 printed first must match results_<split>.json.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from src.evaluate import micro_f1
from src.jnlp.common import OUT, RUN_DIR, load_pickle, save_pickle, split_queries
from src.jnlp.model import (RULES, THRESHOLD, add_judge_ratio, best_per_candidate, make,
                            oversample, to_predictions)
from src.jnlp.pairs import FEATURES, pool_file
from src.preprocess import save_json

KEY_FEATURES = ["prop_max_cos_sim_paras", "prop_max_cos_sim_sents", "prop_max_overlap_paras",
                "tfidf_sentences_en_string", "entity_set_jaccard", "max_overall", "check_year",
                "judge_match", "quotes_any"]
RANK_EDGES = (1, 2, 3, 5, 10, 20, 50, 100, 200, 500)


def bucket(n, edges=RANK_EDGES):
    for e in edges:
        if n <= e:
            return f"<={e}"
    return f">{edges[-1]}"


def bucket_order(label):
    """Sort key for "<=5" / ">500" style labels."""
    n = int(label.lstrip("<=>"))
    return n + (0.5 if label.startswith(">") else 0)


def size_bucket(n, edges=(0, 2, 5, 10, 20)):
    for e in edges:
        if n <= e:
            return f"<={e}"
    return f">{edges[-1]}"


def probabilities(split, model, full, refit):
    """Fit exactly as src.jnlp.model does and return (eval pairs, probs, eval queries, labels, importances)."""
    tag = split + ("_full" if full else "")
    cache = RUN_DIR / f"probs_{tag}_{model}.pkl"
    fit_q, eval_q, labels = split_queries(split)
    ev = load_pickle(pool_file(split, full))["pairs"].reset_index(drop=True)
    if cache.exists() and not refit:
        saved = load_pickle(cache)
        print(f"loaded {cache}")
        return ev, saved["p"], eval_q, labels, saved["importances"]
    train = load_pickle(pool_file("train"))["pairs"]
    fit = train[train["query"].isin(set(fit_q))].reset_index(drop=True)
    add_judge_ratio(fit, ev)
    fit = oversample(fit)
    X, y = np.asarray(fit[FEATURES], dtype=np.float32), fit["match"].to_numpy()
    Xe = np.asarray(ev[FEATURES], dtype=np.float32)
    probs, importances = [], {}
    for name in (["rf", "xgb", "mlp"] if model == "ens" else [model]):
        m = make(name).fit(X, y)
        probs.append(m.predict_proba(Xe)[:, 1])
        if hasattr(m, "feature_importances_"):
            importances[name] = {f: round(float(v), 4) for f, v in
                                 sorted(zip(FEATURES, m.feature_importances_), key=lambda x: -x[1])}
        print(f"  fitted {name}")
    p = np.mean(probs, axis=0)
    save_pickle({"p": p, "importances": importances}, cache)
    return ev, p, eval_q, labels, importances


def rule_parts(ev, p, rule):
    """Which part of the cutoff rule picked each row (for the false-positive breakdown)."""
    parts = {}
    if rule.startswith("infer1"):
        top = ev.assign(p=p).sort_values("p", ascending=False, kind="stable").groupby("query").head(2)
        m = np.zeros(len(ev), dtype=bool); m[top.index.to_numpy()] = True
        parts["top-2 per query"] = m
    else:
        parts[f"prob > {THRESHOLD}"] = p > THRESHOLD
        m = np.zeros(len(ev), dtype=bool); m[ev.assign(p=p).groupby("query")["p"].idxmax().to_numpy()] = True
        parts["best per query"] = m
    if not rule.endswith("_nofb"):
        m = np.zeros(len(ev), dtype=bool); m[best_per_candidate(ev, p)] = True
        parts["best query per candidate (fallback)"] = m
    return parts


def oracle_and_topk(ev, labels, eval_q):
    """F1 if each query returned its true number of cases (oracle k), and for fixed top-k."""
    order = {q: g["candidate"].tolist() for q, g in ev.sort_values("p", ascending=False, kind="stable").groupby("query")}
    oracle = micro_f1({q: order.get(q, [])[:len(labels[q])] for q in eval_q}, labels)
    topk = {k: round(micro_f1({q: order.get(q, [])[:k] for q in eval_q}, labels)["f1"], 4) for k in range(1, 11)}
    return oracle, topk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--model", choices=["rf", "xgb", "mlp", "ens"], default="rf")
    ap.add_argument("--rule", choices=sorted(RULES), default="infer2")
    ap.add_argument("--full-pool", action="store_true")
    ap.add_argument("--refit", action="store_true", help="ignore cached probabilities")
    args = ap.parse_args()

    ev, p, eval_q, labels, importances = probabilities(args.split, args.model, args.full_pool, args.refit)
    ev = ev.assign(p=p)
    ev["bm25_rank"] = ev.groupby("query").cumcount() + 1          # pools are stored in BM25 order
    ev["model_rank"] = ev.groupby("query")["p"].rank(ascending=False, method="first").astype(int)
    pick = RULES[args.rule](ev, p)
    pred = to_predictions(ev, pick, eval_q)
    score = micro_f1(pred, labels)
    print(f"\n{args.model} {args.rule} on {args.split}: P={score['precision']:.4f} "
          f"R={score['recall']:.4f} F1={score['f1']:.4f}   (must match results_{args.split}.json)")

    # ---- (a) / (b): where gold pairs are lost ----
    n_gold = sum(len(labels[q]) for q in eval_q)
    gold_rows = ev[ev["match"] == 1]
    found = gold_rows[pick[gold_rows.index]]
    missed = gold_rows[~pick[gold_rows.index]]
    lost = {"gold pairs": n_gold,
            "found": len(found),
            "(a) not in BM25 pool": n_gold - len(gold_rows),
            "(b) in pool, not picked": len(missed)}
    missed_rank = Counter(bucket(r) for r in missed["model_rank"])
    found_bm25 = dict(sorted(Counter(bucket(r) for r in found["bm25_rank"]).items(), key=lambda x: bucket_order(x[0])))
    missed_bm25 = dict(sorted(Counter(bucket(r) for r in missed["bm25_rank"]).items(), key=lambda x: bucket_order(x[0])))

    # ---- (c): false positives by rule part ----
    fp_rows = ev[pick & (ev["match"] == 0)]
    parts = rule_parts(ev, p, args.rule)
    fp_by_part = {name: int((m[fp_rows.index]).sum()) for name, m in parts.items()}
    only_fb = None
    fb = parts.get("best query per candidate (fallback)")
    if fb is not None:
        other = np.zeros(len(ev), dtype=bool)
        for name, m in parts.items():
            if m is not fb:
                other |= m
        only_fb = {"picked only by fallback": int((fb & ~other & pick).sum()),
                   "of which wrong": int((fb & ~other & pick & (ev["match"].to_numpy() == 0)).sum())}

    # ---- per query ----
    tp_q = {q: len(set(pred[q]) & set(labels[q])) for q in eval_q}
    zero_q = [q for q in eval_q if tp_q[q] == 0]
    by_gold = {}
    for q in eval_q:
        b = size_bucket(len(labels[q]), (1, 3, 6, 10))
        g = by_gold.setdefault(b, {"queries": 0, "gold": 0, "tp": 0, "predicted": 0})
        g["queries"] += 1; g["gold"] += len(labels[q]); g["tp"] += tp_q[q]; g["predicted"] += len(pred[q])
    for g in by_gold.values():
        g["recall"] = round(g["tp"] / g["gold"], 4) if g["gold"] else None
        g["precision"] = round(g["tp"] / g["predicted"], 4) if g["predicted"] else None

    by_props = None
    set_name = "train" if args.split == "dev" else "test"
    neural_path = OUT / f"neural_{set_name}.pkl"
    if Path(neural_path).exists():
        neural = load_pickle(neural_path)
        n_props = {q: len(neural.get(q, {}).get("propositions", [])) for q in eval_q}
        by_props = {}
        for q in eval_q:
            b = size_bucket(n_props[q])
            g = by_props.setdefault(b, {"queries": 0, "gold": 0, "tp": 0})
            g["queries"] += 1; g["gold"] += len(labels[q]); g["tp"] += tp_q[q]
        for g in by_props.values():
            g["recall"] = round(g["tp"] / g["gold"], 4) if g["gold"] else None

    # ---- features ----
    groups = {"gold found": found, "gold missed (in pool)": missed, "wrong picks": fp_rows,
              "all non-gold in pool": ev[ev["match"] == 0]}
    feat = {f: {g: round(float(df[f].mean()), 4) if len(df) else None for g, df in groups.items()}
            for f in KEY_FEATURES if f in ev.columns}
    gold_future = int((gold_rows["check_year"] == 0).sum()) if "check_year" in ev.columns else None

    oracle, topk = oracle_and_topk(ev, labels, eval_q)

    # ---- examples to read by hand ----
    neural_props = (lambda q: neural.get(q, {}).get("propositions", [])[:3]) if by_props else (lambda q: [])
    examples = []
    for q, g in missed.sort_values("model_rank").groupby("query", sort=False):
        top = ev[ev["query"] == q].sort_values("p", ascending=False).iloc[0]
        r = g.iloc[0]
        examples.append({"query": q, "missed_gold": r["candidate"], "model_rank": int(r["model_rank"]),
                         "bm25_rank": int(r["bm25_rank"]), "p": round(float(r["p"]), 3),
                         "top_pick": top["candidate"], "top_pick_is_gold": bool(top["match"]),
                         "query_propositions": neural_props(q)})
        if len(examples) >= 15:
            break

    report = {"setting": vars(args), "score": score, "where_gold_is_lost": lost,
              "missed_gold_by_model_rank": dict(sorted(missed_rank.items(), key=lambda x: bucket_order(x[0]))),
              "bm25_rank_of_found_gold": dict(found_bm25), "bm25_rank_of_missed_gold": dict(missed_bm25),
              "false_positives": {"total": len(fp_rows), "by_rule_part": fp_by_part, "fallback": only_fb},
              "queries_with_zero_hits": len(zero_q), "by_gold_count": by_gold, "by_proposition_count": by_props,
              "gold_with_candidate_newer_than_query": gold_future,
              "feature_means": feat, "importances": importances,
              "oracle_k_f1": oracle, "fixed_top_k_f1": topk, "examples": examples}
    out = RUN_DIR / f"analysis_{args.split}{'_full' if args.full_pool else ''}_{args.model}_{args.rule}.json"
    save_json(report, out)

    # ---- print ----
    print("\nWhere gold cases are lost:")
    for k, v in lost.items():
        print(f"  {k:28s} {v:5d}  ({v / n_gold:.1%})")
    print("  missed-in-pool gold by model rank:", report["missed_gold_by_model_rank"])
    print(f"\nWrong picks: {len(fp_rows)}  by rule part: {fp_by_part}")
    if only_fb:
        print("  ", only_fb)
    print(f"\nQueries with zero hits: {len(zero_q)} of {len(eval_q)}")
    print("By number of gold cases per query:")
    for b, g in sorted(by_gold.items(), key=lambda x: bucket_order(x[0])):
        print(f"  {b:5s} {g}")
    if by_props:
        print("By number of propositions per query:")
        for b, g in sorted(by_props.items(), key=lambda x: bucket_order(x[0])):
            print(f"  {b:5s} {g}")
    print("\nFeature means (found / missed / wrong / all non-gold):")
    for f, v in feat.items():
        print(f"  {f:28s} " + "  ".join(f"{x}" for x in v.values()))
    if gold_future is not None:
        print(f"\nGold pairs where the candidate is newer than the query (check_year=0): {gold_future}")
    if importances:
        for name, imp in importances.items():
            print(f"\n{name} top features:", dict(list(imp.items())[:8]))
    print(f"\nOracle k (return each query's true number of cases): F1={oracle['f1']:.4f} "
          f"P={oracle['precision']:.4f} R={oracle['recall']:.4f}")
    print("Fixed top-k F1:", topk)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()

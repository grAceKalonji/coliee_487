"""Improvement 1c: LambdaMART learning-to-rank on JNLP's pair features, plus dev-tuned cutoffs (CPU).

JNLP trains a pointwise classifier (is this pair a citation?). The failure analysis showed the
problem is the ORDER of candidates within a query (69% of missed gold sits below rank 10), so
here a LightGBM LambdaMART ranker learns that order directly, on exactly the same 26 features
and the same BM25 pools. Both the RF baseline and the ranker then get the same dev-tuned cutoff
(src.jnlp.tune), so the comparison is ranker vs classifier, not rule vs rule.

Run (dev first: it chooses the cutoffs that test then reuses):
    python -m src.jnlp.ltr --split dev
    python -m src.jnlp.ltr --split test
Writes:
    runs/jnlp/scores_<split>_ltr.pkl          ranker scores per pair (reused by src.jnlp.llm_rerank)
    runs/jnlp/tuned_<model>.json              chosen cutoffs (dev only)
    runs/jnlp/pred_<split>_<model>_tuned[_nofb].json, runs/jnlp/results_<split>_tuned.json
"""
import argparse
import random

import numpy as np

from src.evaluate import micro_f1
from src.jnlp.analyze import probabilities
from src.jnlp.common import RUN_DIR, load_pickle, save_pickle, split_queries
from src.jnlp.model import add_judge_ratio
from src.jnlp.pairs import FEATURES, pool_file
from src.jnlp.tune import per_query_f1, predict, rule_name, tune
from src.preprocess import load_json, save_json

SEED = 42
PARAMS = dict(objective="lambdarank", n_estimators=2000, learning_rate=0.05, num_leaves=63,
              min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
              random_state=SEED, n_jobs=-1, verbose=-1)


def groups(df):
    """Rows of one query must be contiguous (they are: pools are built query by query)."""
    return df.groupby("query", sort=False).size().to_numpy()


def ltr_scores(split, refit=False):
    cache = RUN_DIR / f"scores_{split}_ltr.pkl"
    if cache.exists() and not refit:
        print(f"loaded {cache}")
        return load_pickle(cache)["p"]
    import lightgbm as lgb
    fit_q, eval_q, _ = split_queries(split)
    train = load_pickle(pool_file("train"))["pairs"]
    fit = train[train["query"].isin(set(fit_q))].reset_index(drop=True)
    ev = load_pickle(pool_file(split))["pairs"].reset_index(drop=True)
    add_judge_ratio(fit, ev)
    # 10% of the fit queries for early stopping (never dev or test queries)
    qs = sorted(fit["query"].unique())
    random.Random(2026).shuffle(qs)
    val_q = set(qs[:len(qs) // 10])
    tr, va = fit[~fit["query"].isin(val_q)], fit[fit["query"].isin(val_q)]
    model = lgb.LGBMRanker(**PARAMS)
    model.fit(np.asarray(tr[FEATURES], dtype=np.float32), tr["match"].to_numpy(), group=groups(tr),
              eval_set=[(np.asarray(va[FEATURES], dtype=np.float32), va["match"].to_numpy())],
              eval_group=[groups(va)], eval_at=[10],
              callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(100)])
    print(f"LambdaMART: best iteration {model.best_iteration_}")
    p = model.predict(np.asarray(ev[FEATURES], dtype=np.float32), num_iteration=model.best_iteration_)
    imp = {f: int(v) for f, v in sorted(zip(FEATURES, model.feature_importances_), key=lambda x: -x[1])}
    save_pickle({"p": p, "importances": imp}, cache)
    return p


def evaluate(split, name, ev, scores, eval_q, labels):
    """dev: tune + save the chosen rules. test: apply the dev choice once."""
    path = RUN_DIR / f"tuned_{name}.json"
    results = {}
    if split == "dev":
        rows, best_fb, best_nofb = tune(ev, scores, eval_q, labels)
        save_json({"with_fallback": best_fb["cfg"], "no_fallback": best_nofb["cfg"], "dev_grid": rows}, path)
        print(f"\n{name}: best 5 rules on dev")
        for r in rows[:5]:
            print(f"  {r['rule']:12s} P={r['precision']:.4f} R={r['recall']:.4f} F1={r['f1']:.4f}")
        chosen = {"tuned": best_fb["cfg"], "tuned_nofb": best_nofb["cfg"]}
    else:
        if not path.exists():
            raise SystemExit(f"{path} missing: run --split dev first (cutoffs are chosen on dev)")
        saved = load_json(path)
        chosen = {"tuned": saved["with_fallback"], "tuned_nofb": saved["no_fallback"]}
    for tag, cfg in chosen.items():
        pred = predict(ev, scores, eval_q, cfg)
        save_json(pred, RUN_DIR / f"pred_{split}_{name}_{tag}.json")
        if labels:
            s = micro_f1(pred, labels)
            results[f"{name}_{tag}"] = {**s, "rule": rule_name(cfg)}
            save_json(per_query_f1(pred, labels), RUN_DIR / f"perq_{split}_{name}_{tag}.json")
            print(f"{name:4s} {tag:10s} ({rule_name(cfg):10s}): P={s['precision']:.4f} R={s['recall']:.4f} F1={s['f1']:.4f}")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--refit", action="store_true")
    args = ap.parse_args()

    ev, p_rf, eval_q, labels, _ = probabilities(args.split, "rf", False, args.refit)
    p_ltr = ltr_scores(args.split, args.refit)
    results = {}
    for name, scores in (("rf", p_rf), ("ltr", p_ltr)):
        results.update(evaluate(args.split, name, ev, scores, eval_q, labels))
    if labels:
        out = RUN_DIR / f"results_{args.split}_tuned.json"
        old = load_json(out) if out.exists() else {}
        old.update(results)
        save_json(old, out)
        print(f"\nSaved {out}")


if __name__ == "__main__":
    main()

"""Stage 5: JNLP classifiers + UMNLP cutoff rules, scored with COLIEE micro F1.

Training (JNLP): pairs of the BM25 top-500 train pool, positives oversampled to ~1:100
(UMNLP's rule: extra copies = round(n_pairs / n_pos / 100)). judge_pair_ratio is computed from
the fit queries' positives only (100 x share of positives with that judge pair; unseen pairs get
the mean share), as UMNLP's k-fold code does.

Models: rf  = RandomForestClassifier, sklearn defaults (JNLP's best, 0.4126 on 2026 test)
        xgb = XGBClassifier defaults (JNLP 0.4000)
        mlp = MLP 64-32-16 relu, adam, 15 epochs, batch 32 (UMNLP's network, in sklearn)
        ens = mean probability of the three (JNLP's ensemble, 0.4040)

Cutoffs (UMNLP; JNLP does not say which it used):
    infer1  top-2 candidates per query + the best query for every candidate
    infer2  probability > 0.65 + the best query for every candidate + the best candidate per query

Run:  python -m src.jnlp.model --split dev        (fit on fit queries, score dev)
      python -m src.jnlp.model --split test       (fit on all train queries, score test once)
Writes:  runs/jnlp/pred_{split}_{model}_{rule}.json, runs/jnlp/results_{split}.json
"""
import argparse

import numpy as np

from src.evaluate import micro_f1
from src.jnlp.common import OUT, RUN_DIR, load_pickle, split_queries
from src.jnlp.pairs import FEATURES
from src.preprocess import save_json

SEED = 42
THRESHOLD = 0.65
MODELS = ("rf", "xgb", "mlp", "ens")


def add_judge_ratio(fit, other):
    """judge_pair_ratio from fit positives, applied to both frames."""
    pos = fit.loc[fit["match"] == 1, "judge_pair"].value_counts(normalize=True)
    fill = pos.mean() if len(pos) else 0.0
    for df in (fit, other):
        df["judge_pair_ratio"] = df["judge_pair"].map(pos).fillna(fill).astype(float) * 100


def oversample(df):
    pos = df[df["match"] == 1]
    copies = round(len(df) / max(len(pos), 1) / 100)
    if copies < 1:
        return df
    import pandas as pd
    return pd.concat([df] + [pos] * copies, ignore_index=True)


def make(name):
    if name == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(random_state=SEED, n_jobs=-1)
    if name == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(random_state=SEED, n_jobs=-1)
    if name == "mlp":
        from sklearn.neural_network import MLPClassifier
        return MLPClassifier(hidden_layer_sizes=(64, 32, 16), batch_size=32, max_iter=15,
                             random_state=SEED)
    raise ValueError(name)


def fit_predict(fit, ev):
    X, y = np.asarray(fit[FEATURES], dtype=np.float32), fit["match"].to_numpy()
    Xe = np.asarray(ev[FEATURES], dtype=np.float32)
    probs = {}
    for name in ("rf", "xgb", "mlp"):
        model = make(name).fit(X, y)
        probs[name] = model.predict_proba(Xe)[:, 1]
        print(f"  fitted {name}")
    probs["ens"] = np.mean([probs["rf"], probs["xgb"], probs["mlp"]], axis=0)
    return probs


def best_per_candidate(df, p):
    """Index of the highest-probability row for every candidate."""
    return df.assign(p=p).groupby("candidate")["p"].idxmax().to_numpy()


def infer1(df, p, per_query=2):
    pick = np.zeros(len(df), dtype=bool)
    top = df.assign(p=p).sort_values("p", ascending=False, kind="stable").groupby("query").head(per_query)
    pick[top.index.to_numpy()] = True
    pick[best_per_candidate(df, p)] = True
    return pick


def infer2(df, p, threshold=THRESHOLD):
    pick = p > threshold
    pick[best_per_candidate(df, p)] = True
    pick[df.assign(p=p).groupby("query")["p"].idxmax().to_numpy()] = True
    return pick


RULES = {"infer1": infer1, "infer2": infer2}


def to_predictions(df, pick, queries):
    pred = {q: [] for q in queries}
    for q, c in zip(df["query"][pick], df["candidate"][pick]):
        pred[q].append(c)
    return pred


def run(split):
    fit_q, eval_q, labels = split_queries(split)
    train = load_pickle(OUT / "pairs_train.pkl")["pairs"]
    fit = train[train["query"].isin(set(fit_q))].reset_index(drop=True)
    ev = load_pickle(OUT / f"pairs_{split}.pkl")["pairs"].reset_index(drop=True)
    add_judge_ratio(fit, ev)
    fit = oversample(fit)
    print(f"{split}: fit {len(fit)} rows ({int(fit['match'].sum())} positive), eval {len(ev)} rows")
    probs = fit_predict(fit, ev)

    results = {}
    for model in MODELS:
        for rule, fn in RULES.items():
            pred = to_predictions(ev, fn(ev, probs[model]), eval_q)
            save_json(pred, RUN_DIR / f"pred_{split}_{model}_{rule}.json")
            if labels:
                s = micro_f1(pred, labels)
                results[f"{model}_{rule}"] = s
                print(f"{model:4s} {rule}: P={s['precision']:.4f} R={s['recall']:.4f} F1={s['f1']:.4f}")
    if results:
        save_json(results, RUN_DIR / f"results_{split}.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    run(ap.parse_args().split)


if __name__ == "__main__":
    main()

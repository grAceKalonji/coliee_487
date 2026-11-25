"""Improvement 2b [CPU]: replace Fusion3's "union of everything any model kept" with a merge rule
chosen on dev. Reads the saved score files, so nothing is retrained or rescored.

Why: on dev the union scored 0.381 while Qwen3-4B alone scored 0.529. Each model keeps every
paragraph above its own fixed threshold, so the union adds up every model's wrong picks (recall
0.79, precision 0.25). With 4B models the scores are less sharp than AIIRLab's 7B/8B ones.

Every score is first turned into a probability: the LLMs give log P(YES) - log P(NO), so
sigmoid(score) = P(YES) / (P(YES) + P(NO)); DeBERTa already gives P(entailment). Two rule families
are searched, both with Fusion3's "if nothing is kept, keep the top paragraph" fallback:
  union_tuned   each model keeps paragraphs above its OWN tuned threshold, then the union
  mean          average the chosen models' probabilities, then keep paragraphs either above a
                threshold t (abs) or within a ratio r of the case's best paragraph (rel)
The rule is picked on dev and, separately, on dev_multi (dev cases with 2+ gold paragraphs, which
look more like the 2026 test set: 2.94 gold per case vs 1.28 in train). Each choice is then applied
once to test, with a randomization test against the Fusion3-4B union and against Qwen3-4B alone.

Run:   python -m src.task2.fusion_tuned --split dev     (search + save the two chosen rules)
       python -m src.task2.fusion_tuned --split test    (apply them once; final numbers)
Writes: runs/task2/tuned_fusion.json, runs/task2/pred_<split>_fusion_tuned_<dev|dev_multi>.json,
        runs/task2/significance_task2_test.json
"""
import argparse
import itertools
import math

import numpy as np

from src.evaluate import micro_f1
from src.preprocess import load_json, save_json
from src.task2.data import RUNS
from src.task2.fusion3 import THRESHOLDS, gold_sets, threshold_for, union
from src.task2.scores import load_scores, select_threshold

MODELS = ["qwen3", "phi", "deberta"]
OWN_T = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99]               # per-model probability cutoffs
MEAN_T = [round(x, 2) for x in np.arange(0.30, 0.96, 0.05)] + [0.97, 0.98, 0.99]
REL_R = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98]


def to_prob(name, s):
    if name.split("_")[0] == "deberta":
        return float(s)
    return 1.0 / (1.0 + math.exp(-max(min(s, 50.0), -50.0)))        # sigmoid, overflow-safe


def probs(raw):
    """raw: {model: {case: {pid: score}}} -> same shape, as probabilities."""
    return {m: {c: {p: to_prob(m, s) for p, s in ps.items()} for c, ps in cases.items()}
            for m, cases in raw.items()}


def keep(scores, rule, value):
    """scores {pid: prob} -> kept pids; top-1 if nothing passes (Fusion3's fallback)."""
    if not scores:
        return []
    if rule == "abs":
        kept = [p for p, s in scores.items() if s > value]
    else:
        best = max(scores.values())
        kept = [p for p, s in scores.items() if s >= value * best]
    return sorted(kept) if kept else [max(sorted(scores), key=lambda p: scores[p])]


def mean_scores(P, models, case):
    pids = set.intersection(*(set(P[m].get(case, {})) for m in models))
    return {p: sum(P[m][case][p] for m in models) / len(models) for p in pids}


def apply(cfg, P, cases):
    if cfg["kind"] == "union_tuned":
        return union([{c: keep(P[m].get(c, {}), "abs", t) for c in cases}
                      for m, t in zip(cfg["models"], cfg["thresholds"])])
    return {c: keep(mean_scores(P, cfg["models"], c), cfg["rule"], cfg["value"]) for c in cases}


def grid(models=MODELS):
    for ts in itertools.product(OWN_T, repeat=len(models)):
        yield {"kind": "union_tuned", "models": list(models), "thresholds": list(ts)}
    for k in range(1, len(models) + 1):
        for subset in itertools.combinations(models, k):
            for t in MEAN_T:
                yield {"kind": "mean", "models": list(subset), "rule": "abs", "value": t}
            for r in REL_R:
                yield {"kind": "mean", "models": list(subset), "rule": "rel", "value": r}


def name(cfg):
    if cfg["kind"] == "union_tuned":
        return "union(" + ", ".join(f"{m}>{t}" for m, t in zip(cfg["models"], cfg["thresholds"])) + ")"
    op = ">" if cfg["rule"] == "abs" else ">= best x"
    return f"mean({'+'.join(cfg['models'])}) {op} {cfg['value']}"


def score(pred, gold):
    return micro_f1({c: pred.get(c, []) for c in gold}, gold)


def search(P, gold, models=MODELS):
    """Every rule in the grid scored on one gold set, best first (ties: earlier in the grid)."""
    rows = []
    for i, cfg in enumerate(grid(models)):
        s = score(apply(cfg, P, gold), gold)
        rows.append({"cfg": cfg, "rule": name(cfg), "order": i, **s})
    rows.sort(key=lambda r: (-r["f1"], r["order"]))
    return rows


def fusion3_union(raw, cases):
    """The baseline: Fusion3-4B's fixed thresholds on the raw scores."""
    return union([{c: select_threshold(raw[m].get(c, {}), threshold_for(m)) for c in cases} for m in MODELS])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    args = ap.parse_args(argv)

    raw = {m: load_scores(m, args.split) for m in MODELS}
    P = probs(raw)
    golds = gold_sets(args.split)
    path = RUNS / "tuned_fusion.json"

    if args.split == "dev":
        saved = {}
        for objective in ["dev", "dev_multi"]:
            rows = search(P, golds[objective])
            best = rows[0]
            saved[objective] = {"cfg": best["cfg"], "rule": best["rule"],
                                "top10": [{k: r[k] for k in ("rule", "precision", "recall", "f1")} for r in rows[:10]]}
            print(f"\nchosen on {objective} ({len(golds[objective])} cases): {best['rule']}")
            for r in rows[:5]:
                print(f"  {r['rule']:55s} P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.4f}")
        save_json(saved, path)
        print(f"\nSaved {path}")
        chosen = {k: v["cfg"] for k, v in saved.items()}
    else:
        if not path.exists():
            raise SystemExit(f"{path} missing: run --split dev first (rules are chosen on dev)")
        chosen = {k: v["cfg"] for k, v in load_json(path).items()}

    all_cases = sorted(set().union(*golds.values()))
    systems = {"fusion3-4B union": fusion3_union(raw, all_cases),
               "qwen3 alone": {c: select_threshold(raw["qwen3"].get(c, {}), THRESHOLDS["qwen3"]) for c in all_cases}}
    for objective, cfg in chosen.items():
        pred = apply(cfg, P, all_cases)
        systems[f"2b tuned on {objective}"] = pred
        save_json(pred, RUNS / f"pred_{args.split}_fusion_tuned_{objective}.json")

    print(f"\n{args.split} results")
    for label, gold in golds.items():
        for sys_name, pred in systems.items():
            s = score(pred, gold)
            print(f"  {label:9s} {sys_name:22s} P={s['precision']:.3f} R={s['recall']:.3f} F1={s['f1']:.4f}")

    if args.split == "test":
        significance(systems, golds["test"])


def significance(systems, gold):
    from src.jnlp.significance import bootstrap_ci, counts, holm, micro_f1 as f1_of, randomization_p
    rows = []
    for base in ["fusion3-4B union", "qwen3 alone"]:
        b = counts(systems[base], gold)
        for sys_name in [s for s in systems if s.startswith("2b")]:
            c = counts(systems[sys_name], gold)
            diff, p = randomization_p(b, c)
            lo, hi = bootstrap_ci(b, c)
            rows.append({"system": sys_name, "baseline": base, "f1": float(f1_of(*c.sum(1))),
                         "diff": diff, "ci95": [lo, hi], "p_randomization": p})
    for r, adj in zip(rows, holm([r["p_randomization"] for r in rows])):
        r["p_holm"] = adj
    print(f"\nsignificance on test ({len(gold)} cases, randomization test on micro F1, Holm over {len(rows)})")
    for r in rows:
        star = " *" if r["p_holm"] < 0.05 else ""
        print(f"  {r['system']:22s} vs {r['baseline']:17s} diff={r['diff']:+.4f} "
              f"[{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] p={r['p_randomization']:.4f} Holm={r['p_holm']:.4f}{star}")
    out = RUNS / "significance_task2_test.json"
    save_json(rows, out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()

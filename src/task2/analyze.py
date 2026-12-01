"""Task 2 failure analysis [CPU]: where Fusion3-4B and 2b win and lose, read off the saved scores.
Only reads files; nothing is retrained or rescored, and no existing file is changed.

For each split it reports:
  1. each model on its own at Fusion3's thresholds (kept per case, P/R/F1, how often it fell back
     to its top paragraph because nothing passed, and how right those fallback picks were)
  2. the union: how many models agreed on each pick and how precise each agreement level is;
     wrong picks that only one model made (what each model "costs" the union) and right picks
     only one model found (what it "adds")
  3. every gold paragraph: which models kept it, and the best rank any model gave the ones all missed
  4. cases with 1, 2 and 3+ gold paragraphs: paragraphs kept vs gold per case, P/R/F1 for the union,
     Qwen3-4B alone and both 2b rules (if src.task2.fusion_tuned has run)
  5. mean probability each model gives gold vs other paragraphs

Run:   python -m src.task2.analyze --split dev        (test: --split test)
       (Task 2 folders straight in data/: put COLIEE_TASK2=data in front)
Writes: runs/task2/analysis_<split>.json
"""
import argparse
from collections import Counter

import numpy as np

from src.evaluate import micro_f1
from src.preprocess import load_json, save_json
from src.task2.data import RUNS
from src.task2.fusion3 import gold_sets, threshold_for, union
from src.task2.fusion_tuned import probs
from src.task2.scores import load_scores, select_threshold

MODELS = ["qwen3", "phi", "deberta"]


def bucket(n_gold):
    return "1 gold" if n_gold == 1 else ("2 gold" if n_gold == 2 else "3+ gold")


def prf(pred, gold):
    s = micro_f1({c: pred.get(c, []) for c in gold}, gold)
    return {k: round(s[k], 4) for k in ("precision", "recall", "f1")}


def per_model(raw, gold):
    """Each model alone at its Fusion3 threshold, plus how much of it is the top-1 fallback."""
    out, picks = {}, {}
    for m in MODELS:
        t = threshold_for(m)
        sel, fallback_cases, fb_right = {}, 0, 0
        for c in gold:
            s = raw[m].get(c, {})
            sel[c] = select_threshold(s, t)
            if s and not any(v > t for v in s.values()):
                fallback_cases += 1
                fb_right += int(sel[c][0] in set(gold[c]))
        picks[m] = sel
        out[m] = {**prf(sel, gold),
                  "kept_per_case": round(float(np.mean([len(sel[c]) for c in gold])), 2),
                  "fallback_cases": fallback_cases,
                  "fallback_right": fb_right}
    return out, picks


def union_breakdown(picks, gold):
    """Precision of union picks by how many models made them; unique right / wrong picks per model."""
    by_agree = Counter()
    right_by_agree = Counter()
    only_wrong, only_right = Counter(), Counter()
    for c in gold:
        g = set(gold[c])
        who = {}
        for m in MODELS:
            for p in picks[m][c]:
                who.setdefault(p, []).append(m)
        for p, ms in who.items():
            by_agree[len(ms)] += 1
            right_by_agree[len(ms)] += int(p in g)
            if len(ms) == 1:
                (only_right if p in g else only_wrong)[ms[0]] += 1
    agree = {f"{k} model{'s' if k > 1 else ''}": {"picks": by_agree[k], "right": right_by_agree[k],
                                                  "precision": round(right_by_agree[k] / by_agree[k], 4) if by_agree[k] else None}
             for k in sorted(by_agree)}
    return {"by_agreement": agree,
            "wrong_picks_only_this_model_made": {m: only_wrong[m] for m in MODELS},
            "right_picks_only_this_model_found": {m: only_right[m] for m in MODELS}}


def gold_coverage(raw, picks, gold):
    """For each gold paragraph: which models kept it; for those nobody kept, the best rank any model gave."""
    found_by, best_ranks, not_in_scores = Counter(), [], 0
    for c in gold:
        ranks = {m: {p: r for r, p in enumerate(sorted(raw[m].get(c, {}), key=lambda p: (-raw[m][c][p], p)), 1)}
                 for m in MODELS}
        for p in gold[c]:
            if all(p not in ranks[m] for m in MODELS):
                not_in_scores += 1
                continue
            kept = tuple(m for m in MODELS if p in picks[m][c])
            found_by["+".join(kept) if kept else "none"] += 1
            if not kept:
                best_ranks.append(min(ranks[m].get(p, 10 ** 6) for m in MODELS))
    rank_buckets = Counter("2" if r == 2 else ("3" if r == 3 else ("4-5" if r <= 5 else ("6-10" if r <= 10 else ">10")))
                           for r in best_ranks)
    return {"gold_total": sum(len(v) for v in gold.values()),
            "gold_not_in_score_files": not_in_scores,
            "kept_by": dict(found_by.most_common()),
            "missed_by_all_best_rank": {k: rank_buckets[k] for k in ["2", "3", "4-5", "6-10", ">10"]}}


def by_gold_count(systems, gold):
    out = {}
    for b in ["1 gold", "2 gold", "3+ gold"]:
        sub = {c: v for c, v in gold.items() if bucket(len(v)) == b}
        if not sub:
            continue
        row = {"cases": len(sub), "gold_per_case": round(float(np.mean([len(v) for v in sub.values()])), 2)}
        for name, pred in systems.items():
            row[name] = {**prf(pred, sub),
                         "kept_per_case": round(float(np.mean([len(pred.get(c, [])) for c in sub])), 2)}
        out[b] = row
    return out


def calibration(P, gold):
    out = {}
    for m in MODELS:
        g, o = [], []
        for c in gold:
            gs = set(gold[c])
            for p, v in P[m].get(c, {}).items():
                (g if p in gs else o).append(v)
        out[m] = {"mean_prob_gold": round(float(np.mean(g)), 3) if g else None,
                  "mean_prob_other": round(float(np.mean(o)), 3) if o else None}
    return out


def analyze(raw, gold, extra_systems=None):
    models, picks = per_model(raw, gold)
    systems = {"fusion3-4B union": union([picks[m] for m in MODELS]), "qwen3 alone": picks["qwen3"]}
    systems.update(extra_systems or {})
    paras = [len(raw["qwen3"].get(c, {})) for c in gold]
    return {"cases": len(gold),
            "paragraphs_per_case": round(float(np.mean(paras)), 1),
            "gold_per_case": round(float(np.mean([len(v) for v in gold.values()])), 2),
            "per_model": models,
            "union": {**prf(systems["fusion3-4B union"], gold),
                      "kept_per_case": round(float(np.mean([len(systems["fusion3-4B union"][c]) for c in gold])), 2),
                      **union_breakdown(picks, gold)},
            "gold_coverage": gold_coverage(raw, picks, gold),
            "by_gold_count": by_gold_count(systems, gold),
            "mean_probability": calibration(probs(raw), gold)}


def show(name, a):
    print(f"\n===== {name}: {a['cases']} cases, {a['paragraphs_per_case']} paragraphs and "
          f"{a['gold_per_case']} gold per case =====")
    print("\n1. each model alone (Fusion3 thresholds)")
    for m, r in a["per_model"].items():
        print(f"  {m:8s} P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.4f}  kept/case={r['kept_per_case']:.2f}  "
              f"fell back to top-1 in {r['fallback_cases']} cases ({r['fallback_right']} right)")
    u = a["union"]
    print(f"\n2. union  P={u['precision']:.3f} R={u['recall']:.3f} F1={u['f1']:.4f}  kept/case={u['kept_per_case']:.2f}")
    for k, r in u["by_agreement"].items():
        print(f"  picked by {k:9s}: {r['picks']:4d} picks, {r['right']:4d} right, precision {r['precision']}")
    print(f"  wrong picks only one model made: {u['wrong_picks_only_this_model_made']}")
    print(f"  right picks only one model found: {u['right_picks_only_this_model_found']}")
    g = a["gold_coverage"]
    print(f"\n3. gold paragraphs ({g['gold_total']}, {g['gold_not_in_score_files']} not in the score files): kept by")
    for k, v in g["kept_by"].items():
        print(f"  {k:22s} {v}")
    print(f"  missed by all, best rank any model gave: {g['missed_by_all_best_rank']}")
    print("\n4. by number of gold paragraphs")
    for b, row in a["by_gold_count"].items():
        print(f"  {b} ({row['cases']} cases, {row['gold_per_case']} gold/case)")
        for s, r in row.items():
            if isinstance(r, dict):
                print(f"    {s:22s} P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.4f} kept/case={r['kept_per_case']:.2f}")
    print("\n5. mean probability: gold vs other paragraphs")
    for m, r in a["mean_probability"].items():
        print(f"  {m:8s} gold {r['mean_prob_gold']}  other {r['mean_prob_other']}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    args = ap.parse_args(argv)
    raw = {m: load_scores(m, args.split) for m in MODELS}
    extra = {}
    for obj in ["dev", "dev_multi"]:
        path = RUNS / f"pred_{args.split}_fusion_tuned_{obj}.json"
        if path.exists():
            extra[f"2b tuned on {obj}"] = load_json(path)
    report = {label: analyze(raw, gold, extra) for label, gold in gold_sets(args.split).items()}
    for label, a in report.items():
        show(label, a)
    out = RUNS / f"analysis_{args.split}.json"
    save_json(report, out)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()

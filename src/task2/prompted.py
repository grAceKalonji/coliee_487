"""Task 2 with the instructor's LLM1_SampleQwen.ipynb setup: Qwen3-4B prompted, not fine-tuned.

The notebook loads a chat model with AutoTokenizer + AutoModelForCausalLM (half precision,
device_map="auto") and prompts it twice: cell 1 zero-shot (just the question), cell 2 one-shot
(a system message, one worked example, then the real question). We do exactly that with our model
(Qwen/Qwen3-4B, bf16) and Fusion3's YES/NO prompt from src/task2/llm_scorer.py:

    zero-shot   system, user(fragment, paragraph)
    one-shot    system, user(example), assistant "YES", user(fragment, paragraph)

The one example is a gold (fragment, paragraph) pair from a training case (never dev or test),
picked with seed 2026. As in Fusion3, score = log P(YES) - log P(NO) at the first answer token,
keep paragraphs with score > 0, else the top one. The only difference from our fine-tuned Qwen3-4B
row is the QLoRA step (and precision: bf16 here, as in the notebook, vs 4-bit there, so the
prompted model is not at a precision disadvantage), so the gap between the two rows is what fine-tuning is worth.

It writes new files only; no existing score, prediction or result file is changed.

Run (GPU):  python -m src.task2.prompted --split dev --limit 3     (smoke test, saves nothing)
            python -m src.task2.prompted --split dev
            python -m src.task2.prompted --split test
            python -m src.task2.prompted --split test --eval-only  (re-report from saved scores, CPU)
            (Task 2 folders straight in data/: put COLIEE_TASK2=data in front)
Writes:     runs/task2/scores/qwen3_{zeroshot,oneshot}_<split>.json
            runs/task2/results_prompted_<split>.json
"""
import argparse
import random
import time

import numpy as np

from src.evaluate import micro_f1
from src.preprocess import save_json
from src.task2.data import RUNS
from src.task2.llm_scorer import (NO_FORMS, SYSTEM, TEMPLATE_KW, YES_FORMS, first_token_ids,
                                  user_turn)
from src.task2.scores import load_scores, save_scores, score_path, select_threshold, setup

MODEL = "Qwen/Qwen3-4B"
SHOTS = {"zeroshot": 0, "oneshot": 1}
SEED = 2026


def pick_example(train_cases, labels, fit_ids, seed=SEED):
    """One gold (fragment, paragraph) pair from a training case, chosen reproducibly."""
    ids = [c for c in sorted(fit_ids) if any(p in train_cases.get(c, {}).get("paragraphs", {}) for p in labels[c])]
    c = random.Random(seed).choice(ids)
    p = sorted(p for p in labels[c] if p in train_cases[c]["paragraphs"])[0]
    return c, p, train_cases[c]["fragment"], train_cases[c]["paragraphs"][p]


def build_messages(fragment, paragraph, example=None):
    """The notebook's chat format: cell 1 without the example, cell 2 with it."""
    msgs = [{"role": "system", "content": SYSTEM}]
    if example is not None:
        msgs += [{"role": "user", "content": user_turn(example[0], example[1])},
                 {"role": "assistant", "content": "YES"}]
    msgs.append({"role": "user", "content": user_turn(fragment, paragraph)})
    return msgs


def load_model():
    """As in LLM1_SampleQwen.ipynb, with our model id (bf16: fp16 gave us NaNs earlier)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="auto").eval()
    return tok, model


def score(tok, model, cases, case_ids, example, batch_size=8):
    """{case: {pid: log P(YES) - log P(NO)}}; halves the batch if the shared GPU runs out of memory."""
    import torch
    yes_ids, no_ids = first_token_ids(tok, YES_FORMS), first_token_ids(tok, NO_FORMS)
    items = [(c, p) for c in sorted(case_ids) for p in sorted(cases[c]["paragraphs"])]
    out, i, start, last = {}, 0, time.time(), 0
    while i < len(items):
        chunk = items[i:i + batch_size]
        prompts = [tok.apply_chat_template(build_messages(cases[c]["fragment"], cases[c]["paragraphs"][p], example),
                                           tokenize=False, add_generation_prompt=True, **TEMPLATE_KW)
                   for c, p in chunk]
        try:
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            with torch.no_grad():
                logp = torch.log_softmax(model(**enc, logits_to_keep=1).logits[:, -1, :].float(), dim=-1)
        except torch.OutOfMemoryError:
            if batch_size == 1:
                raise
            torch.cuda.empty_cache()
            batch_size //= 2
            print(f"  out of GPU memory: batch size now {batch_size}", flush=True)
            continue
        s = logp[:, yes_ids].max(dim=1).values - logp[:, no_ids].max(dim=1).values
        if not torch.isfinite(s).all():
            raise RuntimeError(f"NaN/inf scores in batch starting at pair {i}")
        for (c, p), v in zip(chunk, s.tolist()):
            out.setdefault(c, {})[p] = v
        i += len(chunk)
        if i - last >= 1000 or i == len(items):
            last = i
            rate = i / (time.time() - start)
            print(f"  {i}/{len(items)} pairs, {rate:.1f}/s, ~{(len(items) - i) / rate / 60:.0f} min left", flush=True)
    return out


def evaluate(name, scores, golds):
    """P/R/F1 with Fusion3's rule (score > 0, else top-1), plus mean P(YES) on gold vs others."""
    pred = {c: select_threshold(s, 0.0) for c, s in scores.items()}
    row = {}
    for label, gold in golds.items():
        s = micro_f1({c: pred.get(c, []) for c in gold}, gold)
        row[label] = {k: round(s[k], 4) for k in ("precision", "recall", "f1")}
        row[label]["kept_per_case"] = round(float(np.mean([len(pred.get(c, [])) for c in gold])), 2)
        g, o = [], []
        for c in gold:
            gs = set(gold[c])
            for p, v in scores.get(c, {}).items():
                (g if p in gs else o).append(1 / (1 + np.exp(-np.clip(v, -50, 50))))
        row[label]["mean_p_yes_gold"] = round(float(np.mean(g)), 3) if g else None
        row[label]["mean_p_yes_other"] = round(float(np.mean(o)), 3) if o else None
    return pred, row


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--limit", type=int, default=0, help="score only the first N cases and save nothing")
    ap.add_argument("--eval-only", action="store_true", help="re-report from saved score files (CPU)")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args(argv)

    train_cases, labels, fit_ids, eval_cases, golds = setup(args.split)
    eval_ids = sorted(next(iter(golds.values())))
    if args.limit:
        eval_ids = eval_ids[:args.limit]
    ex_case, ex_pid, ex_frag, ex_para = pick_example(train_cases, labels, fit_ids)
    print(f"one-shot example: training case {ex_case}, paragraph {ex_pid}")

    all_scores = {}
    if not args.eval_only:
        tok, model = load_model()
    for name, shots in SHOTS.items():
        full = f"qwen3_{name}"
        if args.eval_only:
            all_scores[full] = load_scores(full, args.split)
            continue
        print(f"\n== {full} ({shots}-shot) on {args.split}: {len(eval_ids)} cases", flush=True)
        s = score(tok, model, eval_cases, eval_ids, (ex_frag, ex_para) if shots else None, args.batch_size)
        all_scores[full] = s
        if not args.limit:
            save_scores(s, full, args.split)
            print(f"  saved {score_path(full, args.split)}")

    if args.limit:
        for full, s in all_scores.items():
            print(f"{full}: " + ", ".join(f"{c}: {sum(v > 0 for v in ps.values())}/{len(ps)} YES" for c, ps in s.items()))
        print("smoke test done (nothing saved)")
        return

    results = {"one_shot_example": {"case": ex_case, "paragraph": ex_pid}, "systems": {}}
    preds = {}
    finetuned = score_path("qwen3", args.split)
    if finetuned.exists():
        all_scores = {"qwen3 (QLoRA fine-tuned)": load_scores("qwen3", args.split), **all_scores}
    print(f"\n{args.split} results (Fusion3 rule: score > 0, else top-1)")
    for name, s in all_scores.items():
        preds[name], results["systems"][name] = evaluate(name, s, golds)
        for label, r in results["systems"][name].items():
            print(f"  {label:9s} {name:26s} P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.4f} "
                  f"kept/case={r['kept_per_case']:.2f}  mean P(YES) gold {r['mean_p_yes_gold']} other {r['mean_p_yes_other']}")

    if args.split == "test" and "qwen3 (QLoRA fine-tuned)" in preds:
        from src.jnlp.significance import bootstrap_ci, counts, holm, randomization_p
        gold = golds["test"]
        base = counts(preds["qwen3 (QLoRA fine-tuned)"], gold)
        rows = []
        for name in [n for n in preds if n.startswith("qwen3_")]:
            diff, p = randomization_p(base, counts(preds[name], gold))
            lo, hi = bootstrap_ci(base, counts(preds[name], gold))
            rows.append({"system": name, "vs": "qwen3 (QLoRA fine-tuned)", "diff": diff, "ci95": [lo, hi], "p_randomization": p})
        for r, adj in zip(rows, holm([r["p_randomization"] for r in rows])):
            r["p_holm"] = adj
            print(f"  {r['system']:16s} vs fine-tuned: diff={r['diff']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] "
                  f"p={r['p_randomization']:.4f} Holm={r['p_holm']:.4f}")
        results["significance"] = rows

    out = RUNS / f"results_prompted_{args.split}.json"
    save_json(results, out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()

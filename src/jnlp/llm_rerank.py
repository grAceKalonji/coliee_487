"""Improvement 1b [GPU]: Qwen3-Reranker-4B reads the query's propositions next to the candidate's
paragraphs and scores whether the paragraph supports them.

Why: the failure analysis showed embedding similarity gives missed gold and wrong picks the same
score (prop_max_cos_sim_paras 0.648 vs 0.649): mpnet sees "on topic" but not "this is the case
that supports the point". A cross-encoder reads both texts together.

How, per query:
  1. candidates = top K by the RF baseline, plus top K by LambdaMART if src.jnlp.ltr has run
  2. for each candidate, every proposition picks its most similar candidate paragraph (the mpnet
     embeddings from stage 3, so no extra GPU time); the M propositions with the best match are kept
  3. the reranker scores those M (proposition, paragraph) pairs: P(yes); the candidate's reranker
     score is the best of the M
  4. final score = base score + w * reranker score (candidates outside the top K keep the base
     score); w and the cutoff rule are chosen on dev (src.jnlp.tune) and reused unchanged on test
Model loading follows the instructor's LLM1_SampleQwen.ipynb (AutoTokenizer + AutoModelForCausalLM,
our model id in place of Qwen2.5-0.5B-Instruct); the prompt format is Qwen3-Reranker's own.
Every score is appended to a .jsonl cache as it is made, so a crashed run resumes where it stopped.

Run:  python -m src.jnlp.llm_rerank --split dev          (scores + tunes w and the cutoff)
      python -m src.jnlp.llm_rerank --split test         (scores + applies the dev choice)
      add --limit 5 for a 5-query smoke test
Writes:  runs/jnlp/rerank_cache_<split>.jsonl, runs/jnlp/tuned_rerank_<base>.json,
         runs/jnlp/pred_<split>_rerank_<base>_tuned[_nofb].json, runs/jnlp/results_<split>_tuned.json
"""
import argparse
import json
import time

import numpy as np

from src.evaluate import micro_f1
from src.jnlp.analyze import probabilities
from src.jnlp.common import OUT, RUN_DIR, load_pickle
from src.jnlp.tune import per_query_f1, predict, rule_name, tune
from src.preprocess import load_json, save_json

MODEL = "Qwen/Qwen3-Reranker-4B"
INSTRUCTION = ("Given a legal proposition taken from a Federal Court of Canada decision, judge whether "
               "this paragraph from an earlier case states or supports that proposition")
PREFIX = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and '
          'the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
TOP_K = 50          # candidates per query from each base ranking
PROPS_PER_CAND = 3  # (proposition, paragraph) pairs scored per candidate
WEIGHTS = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 100.0)   # 100 = order the top K by the reranker alone


# ---------------- which pairs to score (CPU) ----------------

def select_pairs(q, cands, neural, cases, m=PROPS_PER_CAND):
    """[(cand, prop_idx, para_idx), ...]: for each candidate, the m best-matching propositions."""
    props = np.asarray(neural[q]["emb_prop"], dtype=np.float32)
    out = []
    if not len(props):
        return out
    for c in cands:
        paras = np.asarray(neural[c]["emb_para"], dtype=np.float32)
        if not len(paras) or not len(cases[c]["paragraphs_formatted"]):
            continue
        sim = props @ paras.T
        best_para = sim.argmax(1)
        best = sim[np.arange(len(props)), best_para]
        for i in np.argsort(-best, kind="stable")[:m]:
            out.append((c, int(i), int(best_para[i])))
    return out


def candidates_per_query(ev, base_scores, k=TOP_K):
    """{query: [candidate, ...]} union of the top k of every base ranking."""
    out = {}
    for scores in base_scores:
        top = ev.assign(s=scores).sort_values("s", ascending=False, kind="stable").groupby("query").head(k)
        for q, c in zip(top["query"], top["candidate"]):
            out.setdefault(q, [])
            if c not in out[q]:
                out[q].append(c)
    return out


# ---------------- the reranker (GPU) ----------------

class Reranker:
    def __init__(self, max_length=1024, batch_size=16):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(self.device).eval()
        self.yes = self.tok.convert_tokens_to_ids("yes")
        self.no = self.tok.convert_tokens_to_ids("no")
        self.prefix = self.tok.encode(PREFIX, add_special_tokens=False)
        self.suffix = self.tok.encode(SUFFIX, add_special_tokens=False)
        self.max_length, self.batch_size = max_length, batch_size

    def score(self, pairs):
        """[(query text, document text)] -> [P(yes)]"""
        torch = self.torch
        texts = [f"<Instruct>: {INSTRUCTION}\n<Query>: {q}\n<Document>: {d}" for q, d in pairs]
        enc = self.tok(texts, padding=False, truncation="longest_first", return_attention_mask=False,
                       max_length=self.max_length - len(self.prefix) - len(self.suffix))
        ids = [self.prefix + x + self.suffix for x in enc["input_ids"]]
        batch = self.tok.pad({"input_ids": ids}, padding=True, return_tensors="pt").to(self.device)
        with torch.no_grad():
            last = self.model(**batch, logits_to_keep=1).logits[:, -1, :]
        two = torch.stack([last[:, self.no], last[:, self.yes]], dim=1).float()
        p = torch.log_softmax(two, dim=1)[:, 1].exp()
        if not torch.isfinite(p).all():
            raise RuntimeError("reranker produced NaN/inf")
        return p.tolist()


def load_cache(path):
    done = {}
    if path.exists():
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue            # half-written last line after a crash
                done[r["k"]] = r["s"]
    return done


def score_all(split, jobs, neural, cases, limit_note=""):
    """jobs: [(query, cand, prop_idx, para_idx)]. Returns {key: P(yes)}, scoring only what is new."""
    path = RUN_DIR / f"rerank_cache_{split}.jsonl"
    done = load_cache(path)
    todo = [j for j in jobs if "|".join(map(str, j)) not in done]
    print(f"reranker pairs: {len(jobs)} total, {len(jobs) - len(todo)} cached, {len(todo)} to score{limit_note}")
    if todo:
        rr = Reranker()
        path.parent.mkdir(parents=True, exist_ok=True)
        start = time.time()
        with open(path, "a") as f:
            for b in range(0, len(todo), rr.batch_size):
                chunk = todo[b:b + rr.batch_size]
                texts = [(neural[q]["propositions"][i], cases[c]["paragraphs_formatted"][j]) for q, c, i, j in chunk]
                for job, s in zip(chunk, rr.score(texts)):
                    key = "|".join(map(str, job))
                    done[key] = s
                    f.write(json.dumps({"k": key, "s": s}) + "\n")
                f.flush()
                n = b + len(chunk)
                if n % (rr.batch_size * 200) < rr.batch_size or n == len(todo):
                    rate = n / (time.time() - start)
                    print(f"  {n}/{len(todo)} pairs, {rate:.1f}/s, ~{(len(todo) - n) / rate / 60:.0f} min left", flush=True)
    return done


def candidate_scores(ev, jobs, done):
    """Per pool row: best reranker score of that (query, candidate), 0 if not scored."""
    best = {}
    for q, c, i, j in jobs:
        s = done.get(f"{q}|{c}|{i}|{j}")
        if s is not None:
            best[(q, c)] = max(best.get((q, c), 0.0), s)
    return np.array([best.get((q, c), 0.0) for q, c in zip(ev["query"], ev["candidate"])]), best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--base", choices=["rf", "ltr"], default="rf", help="score the reranker is added to")
    ap.add_argument("--limit", type=int, default=0, help="only the first N queries (smoke test)")
    args = ap.parse_args()

    ev, p_rf, eval_q, labels, _ = probabilities(args.split, "rf", False, False)
    ltr_path = RUN_DIR / f"scores_{args.split}_ltr.pkl"
    p_ltr = load_pickle(ltr_path)["p"] if ltr_path.exists() else None
    if args.base == "ltr" and p_ltr is None:
        raise SystemExit("run python -m src.jnlp.ltr first (no LambdaMART scores)")
    base = p_rf if args.base == "rf" else p_ltr

    set_name = "train" if args.split == "dev" else "test"
    print(f"loading neural_{set_name}.pkl and cases_{set_name}.pkl ...", flush=True)
    neural = load_pickle(OUT / f"neural_{set_name}.pkl")
    cases = load_pickle(OUT / f"cases_{set_name}.pkl")

    per_q = candidates_per_query(ev, [p_rf] + ([p_ltr] if p_ltr is not None else []))
    queries = sorted(per_q)[:args.limit] if args.limit else sorted(per_q)
    jobs = [(q, c, i, j) for q in queries for c, i, j in select_pairs(q, per_q[q], neural, cases)]
    done = score_all(args.split, jobs, neural, cases, f" (first {args.limit} queries)" if args.limit else "")
    if args.limit:
        print("smoke test done: scores are cached and will be reused by the full run")
        return
    rr, _ = candidate_scores(ev, jobs, done)
    gold_scores = rr[(ev["match"] == 1).to_numpy() & (rr > 0)] if "match" in ev else []
    if len(gold_scores):
        other = rr[(ev["match"] == 0).to_numpy() & (rr > 0)]
        print(f"mean reranker score: gold {np.mean(gold_scores):.3f} vs non-gold {np.mean(other):.3f}")

    name = f"rerank_{args.base}"
    path = RUN_DIR / f"tuned_{name}.json"
    results = {}
    if args.split == "dev":
        grid = []
        for w in WEIGHTS:
            rows, best_fb, best_nofb = tune(ev, base + w * rr, eval_q, labels)
            grid.append({"w": w, "with_fallback": best_fb, "no_fallback": best_nofb})
            print(f"  w={w:<6} best {best_fb['rule']:10s} F1={best_fb['f1']:.4f} | "
                  f"best {best_nofb['rule']:12s} F1={best_nofb['f1']:.4f}")
        fb = max(grid, key=lambda g: g["with_fallback"]["f1"])
        nofb = max(grid, key=lambda g: g["no_fallback"]["f1"])
        choice = {"tuned": (fb["w"], fb["with_fallback"]["cfg"]), "tuned_nofb": (nofb["w"], nofb["no_fallback"]["cfg"])}
        save_json({"with_fallback": {"w": fb["w"], "cfg": fb["with_fallback"]["cfg"]},
                   "no_fallback": {"w": nofb["w"], "cfg": nofb["no_fallback"]["cfg"]}, "dev_grid": grid}, path)
    else:
        if not path.exists():
            raise SystemExit(f"{path} missing: run --split dev first (w and the cutoff are chosen on dev)")
        saved = load_json(path)
        choice = {"tuned": (saved["with_fallback"]["w"], saved["with_fallback"]["cfg"]),
                  "tuned_nofb": (saved["no_fallback"]["w"], saved["no_fallback"]["cfg"])}
    for tag, (w, cfg) in choice.items():
        pred = predict(ev, base + w * rr, eval_q, cfg)
        save_json(pred, RUN_DIR / f"pred_{args.split}_{name}_{tag}.json")
        if labels:
            s = micro_f1(pred, labels)
            results[f"{name}_{tag}"] = {**s, "rule": rule_name(cfg), "w": w}
            save_json(per_query_f1(pred, labels), RUN_DIR / f"perq_{args.split}_{name}_{tag}.json")
            print(f"{name} {tag:10s} (w={w}, {rule_name(cfg)}): P={s['precision']:.4f} R={s['recall']:.4f} F1={s['f1']:.4f}")
    if labels:
        out = RUN_DIR / f"results_{args.split}_tuned.json"
        old = load_json(out) if out.exists() else {}
        old.update(results)
        save_json(old, out)
        print(f"Saved {out}")


if __name__ == "__main__":
    main()

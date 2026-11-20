"""DeBERTa-v3 NLI cross-encoder: reproduction of AIIRLab Fusion3's third component.

Paper setup (AIIRLab @ COLIEE 2026, p. 93):
  - DeBERTa-v3-base initialised from a 3-class NLI checkpoint, fine-tuned end to end
  - gold paragraphs = entailment, random non-gold paragraphs = negatives, 5:1
  - fragment truncated to 200 words, paragraph to 280 words (fits 512 tokens)
  - up to 40 epochs, cosine schedule, 10% warmup, best checkpoint by MRR@10 on a 10% val split
  - score = P(entailment); select score > 0.9, else top-1 fallback
Assumptions (checkpoint, negative label, early stopping): docs/DECISIONS.md D21.

Run on the GPU node:
    python -m src.task2.nli --split dev
    python -m src.task2.nli --split test
Writes:  runs/task2/scores/deberta_<split>.json
"""
import argparse
from pathlib import Path

from src.task2.scores import hold_out, pairs, save_scores, setup

CHECKPOINT = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
FRAG_WORDS = 200
PARA_WORDS = 280
NEG_RATIO = 5
MAX_EPOCHS = 40
PATIENCE = 5
CHECKPOINTS = Path("checkpoints/task2")


def clip_words(text, n):
    return " ".join(text.split()[:n])


def mrr_at_10(case_scores, labels):
    """Mean reciprocal rank of the first gold paragraph within the top 10."""
    total = 0.0
    for c, s in case_scores.items():
        order = sorted(s, key=lambda p: (-s[p], p))[:10]
        gold = set(labels[c])
        total += next((1.0 / (i + 1) for i, p in enumerate(order) if p in gold), 0.0)
    return total / len(case_scores) if case_scores else 0.0


def label_ids(config):
    """(entailment id, neutral id) from the checkpoint's label names."""
    names = {v.lower(): int(k) for k, v in config.id2label.items()}
    entail = next(i for n, i in names.items() if n.startswith("entail"))
    neutral = next((i for n, i in names.items() if n.startswith("neutral")), None)
    if neutral is None:
        neutral = next(i for n, i in names.items() if i != entail)
    return entail, neutral


def predict(model, tok, cases, case_ids, entail_id, device, batch_size=32):
    import torch

    items = [(c, p) for c in sorted(case_ids) for p in sorted(cases[c]["paragraphs"])]
    out = {}
    model.eval()
    for i in range(0, len(items), batch_size):
        chunk = items[i:i + batch_size]
        enc = tok([clip_words(cases[c]["fragment"], FRAG_WORDS) for c, _ in chunk],
                  [clip_words(cases[c]["paragraphs"][p], PARA_WORDS) for c, p in chunk],
                  truncation=True, max_length=512, padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            prob = torch.softmax(model(**enc).logits.float(), dim=-1)[:, entail_id]
        if not torch.isfinite(prob).all():
            raise RuntimeError("DeBERTa produced NaN/inf scores")
        for (c, p), v in zip(chunk, prob.tolist()):
            out.setdefault(c, {})[p] = v
    return out


def train(cases, labels, fit_ids, out_dir, batch_size=16, lr=2e-5):
    import torch
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_cosine_schedule_with_warmup)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(CHECKPOINT)
    # full precision: DeBERTa-v3 turns into NaN when trained in float16 (what went wrong on 2026-12-12)
    model = AutoModelForSequenceClassification.from_pretrained(CHECKPOINT, torch_dtype=torch.float32).to(device)
    entail_id, neutral_id = label_ids(model.config)

    fit, val = hold_out(fit_ids)
    data = pairs(cases, labels, fit, NEG_RATIO)
    steps = MAX_EPOCHS * ((len(data) + batch_size - 1) // batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, int(0.1 * steps), steps)
    gen = torch.Generator().manual_seed(2026)

    best, bad = -1.0, 0
    for epoch in range(MAX_EPOCHS):
        model.train()
        for idx in torch.randperm(len(data), generator=gen).split(batch_size):
            batch = [data[i] for i in idx.tolist()]
            enc = tok([clip_words(cases[c]["fragment"], FRAG_WORDS) for c, _, _ in batch],
                      [clip_words(cases[c]["paragraphs"][p], PARA_WORDS) for c, p, _ in batch],
                      truncation=True, max_length=512, padding=True, return_tensors="pt").to(device)
            y = torch.tensor([entail_id if lab else neutral_id for _, _, lab in batch], device=device)
            loss = torch.nn.functional.cross_entropy(model(**enc).logits.float(), y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"DeBERTa loss is NaN/inf in epoch {epoch + 1}: stopping")
            loss.backward()
            opt.step()
            sched.step()
            opt.zero_grad()
        mrr = mrr_at_10(predict(model, tok, cases, val, entail_id, device), labels)
        print(f"epoch {epoch + 1}: val MRR@10={mrr:.4f}", flush=True)
        if mrr > best:
            best, bad = mrr, 0
            model.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)
        else:
            bad += 1
            if bad >= PATIENCE:
                break


def main(argv=None):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args(argv)

    train_cases, labels, fit_ids, eval_cases, gold_sets = setup(args.split)
    out_dir = CHECKPOINTS / f"deberta_{args.split}"
    if not args.score_only:
        train(train_cases, labels, fit_ids, out_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(out_dir)
    model = AutoModelForSequenceClassification.from_pretrained(out_dir, torch_dtype=torch.float32).to(device)
    entail_id, _ = label_ids(model.config)
    eval_ids = sorted(next(iter(gold_sets.values())))
    save_scores(predict(model, tok, eval_cases, eval_ids, entail_id, device), "deberta", args.split)
    print(f"done: scores for deberta on {args.split}")


if __name__ == "__main__":
    main()

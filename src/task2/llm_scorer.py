"""QLoRA YES/NO entailment scorer: reproduction of AIIRLab Fusion3's LLM components.

Paper setup (AIIRLab @ COLIEE 2026, pp. 92-93):
  - Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct, 4-bit, LoRA r=16 alpha=32 dropout 0.05
    on all attention + feed-forward projections
  - 3 epochs, per-device batch 2, grad accumulation 4, lr 2e-4 cosine, 10% warmup,
    early stopping patience 5 evaluation steps
  - three-turn chat: system / user (fragment <= 800 chars, paragraph <= 1000 chars) / assistant YES|NO
  - 3 random negatives per positive
  - score = log P(YES) - log P(NO) at the first generated position, max over surface forms
Choices the paper leaves open are listed in docs/DECISIONS.md D21.

GPU only. Run (from repo root, on the GPU node):
    python -m src.task2.llm_scorer --model qwen3 --split dev     # Fusion3-4B (in scope)
    python -m src.task2.llm_scorer --model phi   --split dev
    python -m src.task2.llm_scorer --model qwen  --split dev     # original Fusion3, reference only
Writes:
    checkpoints/task2/<model>_<split>/      LoRA adapter (gitignored)
    runs/task2/scores/<model>_<split>.json  {case: {pid: score}}
Flags:
    --no-truncate   our fix D10 (default reproduces the paper's truncation)
    --score-only    reuse a trained adapter
"""
import argparse
from pathlib import Path

from src.task2.scores import hold_out, pairs, save_scores, setup

MODELS = {
    # in scope (4B parameter limit): Fusion3-4B
    "qwen3": "Qwen/Qwen3-4B",                       # 4.0B, replaces Qwen2.5-7B
    "phi": "microsoft/Phi-3.5-mini-instruct",       # 3.8B, not gated, replaces Llama-3.1-8B
    # original Fusion3, reference only (over the limit; needs the instructor's OK)
    "llama": "meta-llama/Llama-3.1-8B-Instruct",
    "qwen": "Qwen/Qwen2.5-7B-Instruct",
}
# LoRA targets: Phi-3 fuses q/k/v and gate/up into single layers, the others do not
LORA_TARGETS = {
    "phi": ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"],
}
DEFAULT_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
# chat-template options: Qwen3 must answer directly, without its <think> block (others ignore this)
TEMPLATE_KW = {"enable_thinking": False}
SYSTEM = ("You are a legal expert. Determine whether the PARAGRAPH below logically entails "
          "(supports / is the basis for) the DECISION FRAGMENT. Answer with exactly one word: "
          "'YES' if it entails, or 'NO' if it does not.")
FRAG_CHARS = 800
PARA_CHARS = 1000
NEG_RATIO = 3
YES_FORMS = ["YES", "Yes", "yes", " YES", " Yes", " yes"]
NO_FORMS = ["NO", "No", "no", " NO", " No", " no"]
CHECKPOINTS = Path("checkpoints/task2")


def user_turn(fragment, paragraph, truncate=True):
    if truncate:
        fragment, paragraph = fragment[:FRAG_CHARS], paragraph[:PARA_CHARS]
    return (f"### Decision Fragment\n{fragment}\n\n### Paragraph\n{paragraph}\n\n"
            "Does the paragraph entail the decision fragment?")


def messages(fragment, paragraph, label=None, truncate=True):
    out = [{"role": "system", "content": SYSTEM},
           {"role": "user", "content": user_turn(fragment, paragraph, truncate)}]
    if label is not None:
        out.append({"role": "assistant", "content": "YES" if label else "NO"})
    return out


def first_token_ids(tokenizer, forms):
    """Distinct first-token ids of each surface form (e.g. 'YES', ' yes')."""
    return sorted({tokenizer.encode(f, add_special_tokens=False)[0] for f in forms})


# ---------------- GPU parts (imports kept local so the module loads on CPU) ----------------

def load_base(name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.bfloat16,
                               bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(name, quantization_config=quant,
                                                 torch_dtype=torch.bfloat16, device_map="auto")
    return tok, model


def encode_example(tok, msgs, max_len=4096):
    """Token ids + labels with the loss only on the assistant answer."""
    prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True, **TEMPLATE_KW)
    full = tok.apply_chat_template(msgs, tokenize=False, **TEMPLATE_KW)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"]
    if f_ids[:len(p_ids)] != p_ids:
        # some templates render the last assistant turn differently from the generation prompt
        # (e.g. Qwen3's empty <think> block); then append the answer to the exact scoring prompt
        f_ids = p_ids + tok(msgs[-1]["content"], add_special_tokens=False)["input_ids"]
        if tok.eos_token_id is not None:
            f_ids.append(tok.eos_token_id)
    f_ids = f_ids[:max_len]
    labels = [-100] * min(len(p_ids), len(f_ids)) + f_ids[len(p_ids):]
    return {"input_ids": f_ids, "labels": labels[:len(f_ids)]}


class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        import torch
        n = max(len(b["input_ids"]) for b in batch)
        ids = [b["input_ids"] + [self.pad_id] * (n - len(b["input_ids"])) for b in batch]
        lab = [b["labels"] + [-100] * (n - len(b["labels"])) for b in batch]
        att = [[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch]
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(lab),
                "attention_mask": torch.tensor(att)}


def train(model_key, cases, labels, fit_ids, out_dir, truncate=True):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import EarlyStoppingCallback, Trainer, TrainingArguments

    tok, model = load_base(MODELS[model_key])
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=LORA_TARGETS.get(model_key, DEFAULT_TARGETS)))

    fit, val = hold_out(fit_ids)

    def build(ids):
        return [encode_example(tok, messages(cases[c]["fragment"], cases[c]["paragraphs"][p], y, truncate))
                for c, p, y in pairs(cases, labels, ids, NEG_RATIO)]

    args = TrainingArguments(
        output_dir=str(out_dir), num_train_epochs=3, per_device_train_batch_size=2,
        per_device_eval_batch_size=2, gradient_accumulation_steps=4, learning_rate=2e-4,
        lr_scheduler_type="cosine", warmup_ratio=0.1, bf16=True, logging_steps=20,
        eval_strategy="steps", eval_steps=100, save_strategy="steps", save_steps=100,
        save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="eval_loss",
        report_to=[], seed=2026, gradient_checkpointing=True)
    trainer = Trainer(model=model, args=args, train_dataset=build(fit), eval_dataset=build(val),
                      data_collator=Collator(tok.pad_token_id),
                      callbacks=[EarlyStoppingCallback(early_stopping_patience=5)])
    trainer.train()
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)


def score(model_key, adapter_dir, cases, case_ids, truncate=True, batch_size=8):
    """{case: {pid: log P(YES) - log P(NO)}} with one forward pass per paragraph."""
    import torch
    from peft import PeftModel

    tok, model = load_base(MODELS[model_key])
    model = PeftModel.from_pretrained(model, adapter_dir).eval()
    tok.padding_side = "left"
    yes_ids, no_ids = first_token_ids(tok, YES_FORMS), first_token_ids(tok, NO_FORMS)

    items = [(c, p) for c in sorted(case_ids) for p in sorted(cases[c]["paragraphs"])]
    out = {}
    for i in range(0, len(items), batch_size):
        chunk = items[i:i + batch_size]
        prompts = [tok.apply_chat_template(messages(cases[c]["fragment"], cases[c]["paragraphs"][p],
                                                    truncate=truncate),
                                           tokenize=False, add_generation_prompt=True, **TEMPLATE_KW)
                   for c, p in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            logp = torch.log_softmax(model(**enc).logits[:, -1, :].float(), dim=-1)
        s = logp[:, yes_ids].max(dim=1).values - logp[:, no_ids].max(dim=1).values
        if not torch.isfinite(s).all():
            raise RuntimeError(f"{model_key}: NaN/inf scores in batch {i // batch_size}")
        for (c, p), v in zip(chunk, s.tolist()):
            out.setdefault(c, {})[p] = v
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS), required=True)
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--no-truncate", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args(argv)

    truncate = not args.no_truncate
    name = args.model + ("" if truncate else "_full")
    train_cases, labels, fit_ids, eval_cases, gold_sets = setup(args.split)
    adapter = CHECKPOINTS / f"{name}_{args.split}"
    if not args.score_only:
        train(args.model, train_cases, labels, fit_ids, adapter, truncate)
    eval_ids = sorted(next(iter(gold_sets.values())))
    save_scores(score(args.model, adapter, eval_cases, eval_ids, truncate), name, args.split)
    print(f"done: scores for {name} on {args.split}")


if __name__ == "__main__":
    main()

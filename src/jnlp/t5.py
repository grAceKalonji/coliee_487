"""Stage 2 [GPU]: fine-tune t5-base to write the proposition a citation stands for.

Same recipe as UMNLP's t5train_code.py: t5-base, 20 epochs, lr 2e-5, batch 8, weight decay 0.01,
input <= 512 tokens, output <= 128 tokens, seed 42. Training data is UMNLP's 2,201 hand-written
examples (files/t5_train_data.csv in their repo, MIT); point UMNLP_T5_DATA at it or copy it to
data/umnlp/t5_train_data.csv.

Run:  python -m src.jnlp.t5
Writes:  checkpoints/jnlp/t5/
"""
import random

from src.jnlp.common import CHECKPOINTS, T5_DATA

BASE = "t5-base"
PREFIX = "question: what is the proposition in TARGETCASE? context: "
MAX_IN, MAX_OUT = 512, 128
MODEL_DIR = CHECKPOINTS / "t5"


def set_seed(seed=42):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train():
    from datasets import load_dataset
    from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                              Seq2SeqTrainer, Seq2SeqTrainingArguments)
    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSeq2SeqLM.from_pretrained(BASE)
    data = load_dataset("csv", data_files=str(T5_DATA))["train"]

    def encode(batch):
        enc = tokenizer(batch["input"], max_length=MAX_IN, truncation=True)
        enc["labels"] = tokenizer(text_target=batch["output"], max_length=MAX_OUT, truncation=True)["input_ids"]
        return enc

    data = data.map(encode, batched=True, remove_columns=data.column_names)
    args = Seq2SeqTrainingArguments(
        output_dir=str(CHECKPOINTS / "t5_work"), learning_rate=2e-5, per_device_train_batch_size=8,
        weight_decay=0.01, num_train_epochs=20, save_strategy="no", logging_steps=50, seed=42,
        report_to=[])
    trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=data,
                             data_collator=DataCollatorForSeq2Seq(tokenizer, model=model))
    trainer.train()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(MODEL_DIR))
    tokenizer.save_pretrained(str(MODEL_DIR))
    print(f"saved {MODEL_DIR}")


if __name__ == "__main__":
    train()

"""Stage 3 [GPU]: propositions, English filter, embeddings (UMNLP file_code.py, adapted).

For query cases: the fine-tuned T5 writes one proposition per citation section (greedy, <= 128
tokens), duplicates dropped. Propositions and every case's sentences are kept only if
papluca/xlm-roberta-base-language-detection says English (some Federal Court decisions are in
French). Entities of dropped sentences are dropped too.

Embeddings: sentence-transformers/all-mpnet-base-v2, CLS token of the last layer (as UMNLP;
not the mean pooling the model was trained with), for propositions, English sentences and
formatted paragraphs. Stored L2-normalised in float16, so cosine = dot product.

Run:  python -m src.jnlp.neural
Reads:  data/processed/jnlp/cases_{train,test}.pkl, checkpoints/jnlp/t5/
Writes: data/processed/jnlp/neural_{train,test}.pkl
        {case_id: {"propositions": [...], "sentences": [...], "entities": [...],
                   "emb_prop": array, "emb_sent": array, "emb_para": array}}
"""
import numpy as np

from src.jnlp.common import OUT, load_pickle, save_pickle
from src.jnlp.t5 import MAX_IN, MAX_OUT, MODEL_DIR, PREFIX

LANG_MODEL = "papluca/xlm-roberta-base-language-detection"
EMB_MODEL = "sentence-transformers/all-mpnet-base-v2"
DIM = 768


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def batches(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def propositions(sections, tokenizer, model, batch_size=32):
    import torch
    out = []
    for batch in batches(sections, batch_size):
        enc = tokenizer([PREFIX + s for s in batch], padding=True, truncation=True,
                        max_length=MAX_IN, return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_length=MAX_OUT)
        out.extend(tokenizer.batch_decode(gen, skip_special_tokens=True))
    return sorted(set(out))


def english_mask(texts, tokenizer, model, batch_size=100):
    import torch
    keep = []
    for batch in batches(texts, batch_size):
        enc = tokenizer(batch, padding=True, truncation=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            ids = model(**enc).logits.argmax(-1).tolist()
        keep.extend(model.config.id2label[i] == "en" for i in ids)
    return keep


def embed(texts, tokenizer, model, batch_size=64):
    import torch
    if not texts:
        return np.zeros((0, DIM), dtype=np.float16)
    vecs = []
    for batch in batches(texts, batch_size):
        enc = tokenizer(batch, padding=True, truncation=True, max_length=512,
                        return_tensors="pt").to(model.device)
        with torch.no_grad(), torch.autocast(model.device.type, enabled=model.device.type == "cuda"):
            cls = model(**enc).last_hidden_state[:, 0, :].float()
        vecs.append(torch.nn.functional.normalize(cls, dim=-1).cpu().numpy())
    return np.concatenate(vecs).astype(np.float16)


def process_set(set_name):
    from tqdm import tqdm
    from transformers import (AutoModel, AutoModelForSeq2SeqLM, AutoModelForSequenceClassification,
                              AutoTokenizer)
    dev = device()
    cases = load_pickle(OUT / f"cases_{set_name}.pkl")

    t5_tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    t5 = AutoModelForSeq2SeqLM.from_pretrained(str(MODEL_DIR)).to(dev).eval()
    props = {cid: propositions(c["sections"], t5_tok, t5) if c["query"] else []
             for cid, c in tqdm(cases.items(), desc=f"{set_name} propositions")}
    del t5

    lang_tok = AutoTokenizer.from_pretrained(LANG_MODEL)
    lang = AutoModelForSequenceClassification.from_pretrained(LANG_MODEL).to(dev).eval()
    out = {}
    for cid, c in tqdm(cases.items(), desc=f"{set_name} language filter"):
        p_keep = english_mask(props[cid], lang_tok, lang)
        s_keep = english_mask(c["sentences"], lang_tok, lang)
        out[cid] = {
            "propositions": [p for p, k in zip(props[cid], p_keep) if k],
            "sentences": [s for s, k in zip(c["sentences"], s_keep) if k],
            "entities": [e for ents, k in zip(c["sentence_entities"], s_keep) if k for e in ents],
        }
    del lang

    emb_tok = AutoTokenizer.from_pretrained(EMB_MODEL)
    emb = AutoModel.from_pretrained(EMB_MODEL).to(dev).eval()
    for cid, c in tqdm(cases.items(), desc=f"{set_name} embeddings"):
        o = out[cid]
        o["emb_prop"] = embed(o["propositions"], emb_tok, emb)
        o["emb_sent"] = embed(o["sentences"], emb_tok, emb)
        o["emb_para"] = embed(c["paragraphs_formatted"], emb_tok, emb)
    save_pickle(out, OUT / f"neural_{set_name}.pkl")
    n_p = sum(len(o["propositions"]) for o in out.values())
    print(f"{set_name}: {len(out)} cases, {n_p} English propositions")


def main():
    for set_name in ("train", "test"):
        process_set(set_name)


if __name__ == "__main__":
    main()

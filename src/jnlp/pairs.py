"""Stage 4: BM25 candidate pools + UMNLP's pair features (pairs_code.py, vectorised).

Pools (DECISIONS D23):
    train  all 2,001 train queries x every case cited in the train labels, BM25 top-500
           (JNLP's training filter). Dev runs fit on its fit-query subset.
    dev    dev queries x the cases cited by dev queries, BM25 top-200
    test   test queries x test cases that are not queries, BM25 top-200
The dev/test candidate sets mirror the official test set, whose non-query files are exactly the
cases its queries cite (UMNLP evaluated dev the same way). Two costs to report in the paper:
the dev pool is chosen with the dev answers, and the test pool drops the 25 test answers that
are themselves test queries (25 of 1,750 gold pairs can never be found).

--full-pool  (dev and test only) every case in the folder except the query itself: no dev
             answers used, query cases kept. Writes pairs_{pool}_full.pkl. In these pools most
             candidates are cited by no evaluated query, so compare the *_nofb cutoff rules
             (src.jnlp.model), which drop UMNLP's "best query for every candidate" fallback.

BM25: k1 = 3.0, b = 1.0 (TQM, COLIEE 2024 1st place), whole query case as the query (term
counts as weights, as Lucene does for repeated terms), our tokenizer (src.preprocess.tokenize).
Recall of the train pool (2,001 queries x 5,857 cited cases), Pyserini defaults -> TQM:
    k1 0.9, b 0.4:  R@100 0.446, R@200 0.538, R@500 0.650
    k1 3.0, b 1.0:  R@100 0.571, R@200 0.655, R@500 0.750   (JNLP reports 0.723 at 500)
Porter stemming or dropping the case header before "[1]" lowered recall slightly, so neither is
used. The setting is TQM's published one, not tuned on our queries.

Features per (query, candidate) — names match UMNLP's model_code.fields:
    prop_max_cos_sim_sents / _paras    best cosine, query proposition vs candidate sentence / para
    prop_max_jaccard_sents / _paras    best Jaccard of stemmed word sets, same units
    prop_max_overlap_sents / _paras    best share of a proposition's words found in one unit
                                       (propositions with > 5 distinct stems only)
    entity_set_jaccard, sentences_en_set_jaccard, same_case (both > 0.9)
    tfidf_entity_string, tfidf_sentences_en_string   TF-IDF cosine (fit on train cases)
    quotes_any        a query quote (first 10 words) appears in the candidate text
    check_year        query year >= candidate year
    judge_match       same judge surname   (judge_pair_ratio is added in stage 5, from fit labels)
    max_overall       per proposition, its best sentence among all the query's candidates;
                      that candidate gets the score (max if several)
    bin_*             10-bin histogram of query-sentence x candidate-sentence cosines

Run:  python -m src.jnlp.pairs --pool train|dev|test [--full-pool]   (GPU makes the cosine parts fast)
Writes:  data/processed/jnlp/pairs_{pool}[_full].pkl   (pandas DataFrame)
"""
import argparse
import re
import string
from functools import lru_cache

import numpy as np

from src.jnlp.common import OUT, load_pickle, save_pickle, split_queries, test_queries, train_labels
from src.preprocess import load_json, TEST_LABELS, tokenize

K1, B = 3.0, 1.0
DEPTH = {"train": 500, "dev": 200, "test": 200}
BINS = [f"bin_{i / 10:.2f}_{(i + 1) / 10:.2f}" for i in range(10)]
PROP_FEATURES = ["prop_max_cos_sim_sents", "prop_max_cos_sim_paras", "prop_max_jaccard_sents",
                 "prop_max_jaccard_paras", "prop_max_overlap_sents", "prop_max_overlap_paras"]
CASE_FEATURES = ["entity_set_jaccard", "sentences_en_set_jaccard", "same_case",
                 "tfidf_entity_string", "tfidf_sentences_en_string", "quotes_any", "check_year",
                 "judge_match", "max_overall"]
FEATURES = PROP_FEATURES + CASE_FEATURES + ["judge_pair_ratio"] + BINS
PUNCT = str.maketrans("", "", string.punctuation)


# ---------------- candidate pools ----------------

def pool_members(pool, full=False):
    """(queries, candidates, set_name, gold labels {query: [cited]} or None).

    full=True (dev/test): every case in the folder; bm25_pool still skips the query itself.
    """
    labels = train_labels()
    if full and pool == "train":
        raise ValueError("--full-pool is for dev and test only")
    if pool == "train":
        cands = sorted({c for v in labels.values() for c in v})
        return sorted(labels), cands, "train", labels
    if pool == "dev":
        _, dev, dev_labels = split_queries("dev")
        if full:
            from src.jnlp.common import SETS
            return dev, sorted(p.name for p in SETS["train"].glob("*.txt")), "train", dev_labels
        return dev, sorted({c for v in dev_labels.values() for c in v}), "train", dev_labels
    if pool == "test":
        from src.jnlp.common import SETS
        qs = test_queries()
        files = sorted(p.name for p in SETS["test"].glob("*.txt"))
        gold = load_json(TEST_LABELS) if TEST_LABELS.exists() else None
        return qs, (files if full else [f for f in files if f not in set(qs)]), "test", gold
    raise ValueError(pool)


def bm25_pool(query_texts, cand_texts, depth, k1=K1, b=B):
    """{query: [candidate, ...]} top-`depth` by BM25 (sparse matrix product). Never the query itself."""
    from scipy import sparse
    vocab = {}

    def counts(text):
        c = {}
        for w in tokenize(text):
            t = vocab.setdefault(w, len(vocab))
            c[t] = c.get(t, 0) + 1
        return c

    cand_ids = list(cand_texts)
    doc_counts = [counts(cand_texts[c]) for c in cand_ids]
    n_terms = len(vocab)
    rows, cols, vals = [], [], []
    for i, dc in enumerate(doc_counts):
        rows += [i] * len(dc)
        cols += list(dc)
        vals += list(dc.values())
    tf = sparse.csr_matrix((vals, (rows, cols)), shape=(len(cand_ids), n_terms), dtype=np.float64)
    lengths = np.asarray(tf.sum(1)).ravel()
    df = np.bincount(tf.indices, minlength=n_terms)
    idf = np.log((len(cand_ids) - df + 0.5) / (df + 0.5) + 1)
    norm = k1 * (1 - b + b * lengths / lengths.mean())
    tf = tf.tocoo()
    w = tf.data * (k1 + 1) / (tf.data + norm[tf.row]) * idf[tf.col]
    weights = sparse.csr_matrix((w, (tf.row, tf.col)), shape=tf.shape)

    out = {}
    for q, text in query_texts.items():
        qc = {t: n for t, n in counts(text).items() if t < n_terms}
        qv = sparse.csr_matrix((list(qc.values()), ([0] * len(qc), list(qc))), shape=(1, n_terms))
        scores = (weights @ qv.T).toarray().ravel()
        order = np.argsort(-scores, kind="stable")
        out[q] = [cand_ids[i] for i in order if cand_ids[i] != q][:depth]
    return out


# ---------------- per-case word sets ----------------

@lru_cache(maxsize=1)
def stemmer():
    from nltk.stem import PorterStemmer
    return PorterStemmer()


@lru_cache(maxsize=None)
def stem(word):
    return stemmer().stem(word)


def stem_set(text):
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    return {stem(w.lower()) for w in text.translate(PUNCT).split()
            if w.isalpha() and w.lower() not in ENGLISH_STOP_WORDS}


def stem_string(text):
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    return " ".join(stem(w.lower()) for w in text.translate(PUNCT).split()
                    if w.isalpha() and w.lower() not in ENGLISH_STOP_WORDS)


class Vocab:
    def __init__(self):
        self.ids = {}

    def matrix(self, sets):
        """Binary CSR (len(sets) x vocab-so-far); columns grow as new words appear."""
        from scipy import sparse
        rows, cols = [], []
        for i, s in enumerate(sets):
            for w in s:
                rows.append(i)
                cols.append(self.ids.setdefault(w, len(self.ids)))
        return sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                                 shape=(len(sets), max(len(self.ids), 1)))


def case_info(cases, neural, vocab):
    """Everything the pair features need, per case."""
    info = {}
    for cid, c in cases.items():
        n = neural[cid]
        sent_sets = [stem_set(s) for s in n["sentences"]]
        prop_sets = [stem_set(p) for p in n["propositions"]]
        info[cid] = {
            "emb_prop": n["emb_prop"], "emb_sent": n["emb_sent"], "emb_para": n["emb_para"],
            "set_sent": vocab.matrix(sent_sets),
            "set_para": vocab.matrix([stem_set(p) for p in c["paragraphs_formatted"]]),
            "set_prop": vocab.matrix(prop_sets),
            "words": set().union(*sent_sets) if sent_sets else set(),
            "word_string": " ".join(stem_string(s) for s in n["sentences"]),
            "entities": set(n["entities"]), "entity_string": " ".join(n["entities"]),
            "quotes": [" ".join(q.split()[:10]) for q in c["quotes"]],
            "clean_text": c["clean_text"], "year": c["year"], "judge": c["judge"],
        }
    return info


# ---------------- pair features ----------------

def jaccard(a, b):
    u = len(a | b)
    return len(a & b) / u if u else 0.0


def seg_max(values, seg, n_seg):
    """values (rows x cols) torch, seg (cols,) segment id per column -> (n_seg,) max, 0 if empty."""
    import torch
    if values.numel() == 0:
        return torch.zeros(n_seg, device=seg.device)
    out = torch.full((values.shape[0], n_seg), float("-inf"), device=values.device)
    out = out.scatter_reduce(1, seg.expand(values.shape[0], -1), values, "amax", include_self=True)
    best = out.max(0).values
    return torch.where(torch.isinf(best), torch.zeros_like(best), best)


def stack(mats, key, dev):
    """Concatenate per-candidate rows into one tensor + segment ids."""
    import torch
    blocks = [np.asarray(m[key], dtype=np.float32) for m in mats]
    seg = np.concatenate([np.full(len(b), i) for i, b in enumerate(blocks)]) if blocks else np.zeros(0)
    data = np.concatenate(blocks) if blocks else np.zeros((0, 768), dtype=np.float32)
    return torch.from_numpy(data).to(dev), torch.from_numpy(seg.astype(np.int64)).to(dev)


def sparse_overlap(prop, units, n_vocab):
    """Intersection counts (n_prop x n_units), prop sizes, unit sizes for binary CSR sets."""
    from scipy import sparse
    def pad(m):
        return sparse.csr_matrix((m.data, m.indices, m.indptr), shape=(m.shape[0], n_vocab))
    p, u = pad(prop), pad(units)
    inter = (p @ u.T).toarray()
    return inter, np.asarray(p.sum(1)).ravel(), np.asarray(u.sum(1)).ravel()


def query_features(q, cands, info, n_vocab, dev):
    """Rows of features for one query against its candidate list."""
    import torch
    from scipy import sparse
    qi, ci = info[q], [info[c] for c in cands]
    n = len(cands)
    feats = {k: np.zeros(n, dtype=np.float32) for k in PROP_FEATURES + CASE_FEATURES + BINS}
    prop = torch.from_numpy(np.asarray(qi["emb_prop"], dtype=np.float32)).to(dev)
    qsent = torch.from_numpy(np.asarray(qi["emb_sent"], dtype=np.float32)).to(dev)
    sents, sseg = stack(ci, "emb_sent", dev)
    paras, pseg = stack(ci, "emb_para", dev)

    if len(prop):
        sim_s = prop @ sents.T
        feats["prop_max_cos_sim_sents"] = seg_max(sim_s, sseg, n).cpu().numpy()
        feats["prop_max_cos_sim_paras"] = seg_max(prop @ paras.T, pseg, n).cpu().numpy()
        if sim_s.shape[1]:
            best, where = sim_s.max(1)
            owner = sseg[where].tolist()
            for score, j in zip(best.tolist(), owner):
                if score > 0:
                    feats["max_overall"][j] = max(feats["max_overall"][j], score)
        for unit, key in (("sents", "set_sent"), ("paras", "set_para")):
            mats = [c[key] for c in ci]
            if not sum(m.shape[0] for m in mats):
                continue
            units = sparse.vstack([sparse.csr_matrix((m.data, m.indices, m.indptr), shape=(m.shape[0], n_vocab))
                                   for m in mats]).tocsr()
            seg = torch.from_numpy(np.concatenate([np.full(m.shape[0], i) for i, m in enumerate(mats)])).long()
            inter, psize, usize = sparse_overlap(qi["set_prop"], units, n_vocab)
            union = psize[:, None] + usize[None, :] - inter
            jac = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
            feats[f"prop_max_jaccard_{unit}"] = seg_max(torch.from_numpy(jac).float(), seg, n).numpy()
            big = psize > 5
            if big.any():
                ov = inter[big] / psize[big, None]
                feats[f"prop_max_overlap_{unit}"] = seg_max(torch.from_numpy(ov).float(), seg, n).numpy()

    if len(qsent) and len(sents):
        sim = (qsent @ sents.T).clamp(max=1.0)
        valid = sim >= 0
        bins = (sim * 10).floor().clamp(max=9).long()
        key = (sseg.expand_as(bins) * 10 + bins)[valid]
        hist = torch.zeros(n * 10, device=dev).index_add_(0, key, torch.ones_like(key, dtype=torch.float))
        hist = hist.view(n, 10)
        total = hist.sum(1, keepdim=True)
        hist = torch.where(total > 0, hist / total.clamp(min=1), hist).cpu().numpy()
        for b, name in enumerate(BINS):
            feats[name] = hist[:, b]

    for j, c in enumerate(ci):
        ent = jaccard(qi["entities"], c["entities"])
        wrd = jaccard(qi["words"], c["words"])
        feats["entity_set_jaccard"][j] = ent
        feats["sentences_en_set_jaccard"][j] = wrd
        feats["same_case"][j] = float(ent > 0.9 and wrd > 0.9)
        feats["quotes_any"][j] = float(any(qt in c["clean_text"] for qt in qi["quotes"]))
        feats["check_year"][j] = float(qi["year"] >= c["year"])
        feats["judge_match"][j] = float(qi["judge"] == c["judge"])
    return feats


def tfidf_features(pairs, info, train_info):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize
    for field, name in (("entity_string", "tfidf_entity_string"), ("word_string", "tfidf_sentences_en_string")):
        vec = TfidfVectorizer().fit([c[field] for c in train_info.values()])
        ids = sorted(set(pairs["query"]) | set(pairs["candidate"]))
        row = {cid: i for i, cid in enumerate(ids)}
        m = normalize(vec.transform([info[c][field] for c in ids]))
        qi = [row[q] for q in pairs["query"]]
        ci = [row[c] for c in pairs["candidate"]]
        pairs[name] = np.asarray(m[qi].multiply(m[ci]).sum(1)).ravel()


def pool_file(pool, full=False):
    return OUT / f"pairs_{pool}{'_full' if full else ''}.pkl"


def build(pool, full=False):
    import pandas as pd
    import torch
    from tqdm import tqdm
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    queries, cands, set_name, gold = pool_members(pool, full)
    cases = load_pickle(OUT / f"cases_{set_name}.pkl")
    neural = load_pickle(OUT / f"neural_{set_name}.pkl")
    from src.jnlp.common import SETS
    from src.preprocess import read_case
    texts = {cid: read_case(SETS[set_name] / cid) for cid in set(queries) | set(cands)}
    ranked = bm25_pool({q: texts[q] for q in queries}, {c: texts[c] for c in cands}, DEPTH[pool])

    vocab = Vocab()
    needed = set(queries) | {c for v in ranked.values() for c in v}
    info = case_info({c: cases[c] for c in needed}, neural, vocab)
    # TF-IDF is fit on every train case (UMNLP), whichever pool this is
    train_neural = neural if set_name == "train" else load_pickle(OUT / "neural_train.pkl")
    train_info = {cid: {"entity_string": " ".join(n["entities"]),
                        "word_string": " ".join(stem_string(x) for x in n["sentences"])}
                  for cid, n in train_neural.items()}
    n_vocab = len(vocab.ids)

    frames = []
    for q in tqdm(queries, desc=f"{pool} pair features"):
        cl = ranked[q]
        f = query_features(q, cl, info, n_vocab, dev)
        df = pd.DataFrame(f)
        df.insert(0, "candidate", cl)
        df.insert(0, "query", q)
        frames.append(df)
    pairs = pd.concat(frames, ignore_index=True)
    tfidf_features(pairs, info, train_info)
    pairs["judge_pair"] = [f"{info[q]['judge']}|{info[c]['judge']}"
                           for q, c in zip(pairs["query"], pairs["candidate"])]
    if gold:
        pairs["match"] = [int(c in set(gold.get(q, []))) for q, c in zip(pairs["query"], pairs["candidate"])]
        n_gold = sum(len(gold[q]) for q in queries if q in gold)
        print(f"{pool}: BM25 top-{DEPTH[pool]} recall {pairs['match'].sum() / n_gold:.4f} "
              f"({pairs['match'].sum()}/{n_gold})")
    save_pickle({"pairs": pairs, "gold": {q: gold[q] for q in queries} if gold else None},
                pool_file(pool, full))
    print(f"{pool}{' (full pool)' if full else ''}: {len(pairs)} pairs, {len(queries)} queries, "
          f"{len(cands)} candidates")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", choices=list(DEPTH), required=True)
    ap.add_argument("--full-pool", action="store_true",
                    help="dev/test: all cases in the folder, not only cited / non-query ones")
    args = ap.parse_args()
    build(args.pool, args.full_pool)


if __name__ == "__main__":
    main()

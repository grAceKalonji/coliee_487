"""Stage 1: per-case text processing (UMNLP file_code.py, adapted).

For every case file in train and test:
    paragraphs            split on [n] markers whose numbers run in sequence
    paragraphs_formatted  cleaned paragraphs of 2-249 words
    sentences             spaCy sentences of the cleaned text, > 25 characters
    sentence_entities     per sentence: its EVENT/GPE/LAW/LOC/NORP/ORG entities, each squashed
                          to one token (lowercase alphabetic non-stopwords joined, as UMNLP)
    judge, year           judge surname from "[1] Name," and the latest year in the text
For query cases only:
    sections  one per suppressed citation: its paragraph with that marker -> TARGETCASE and
              the other markers -> REFERENCE; paragraphs over 250 words are cut to 150-250
              words around the marker
    quotes    quotations found in those sections

Run:  python -m src.jnlp.extract        (CPU; needs spaCy + en_core_web_sm)
Writes:  data/processed/jnlp/cases_{train,test}.pkl   {case_id: record}
"""
import re
from pathlib import Path

from src.jnlp.common import OUT, SETS, queries, save_pickle
from src.preprocess import read_case

PARA_NUMBER = re.compile(r"(\[\d{1,4}\])")
SUPPRESSED = re.compile(r"FRAGMENT_SUPPRESSED|REFERENCE_SUPPRESSED|CITATION_SUPPRESSED")
MARKER = "TARGETCASE"
LOWER, UPPER = 150, 250
# latest year in the text; UMNLP capped at 2023, extended to 2026 (DECISIONS D23)
YEAR = re.compile(r"\b(19[0-9]{2}|20[0-1][0-9]|202[0-6])\b")
QUOTE = re.compile(
    r'"(.*?)"|that:\s*(.*?)$|said:\s*(.*?)$|observed:\s*(.*?)$|stated:\s*(.*?)$|provides:\s*(.*?)$'
    r'|noted:\s*(.*?)$|reported:\s*(.*?)$|declared:\s*(.*?)$|explained:\s*(.*?)$'
    r'|acknowledged:\s*(.*?)$|articulated:\s*(.*?)$|affirmed:\s*(.*?)$|pronounced:\s*(.*?)$'
    r'|recounted:\s*(.*?)$|described:\s*(.*?)$|elucidated:\s*(.*?)$|clarified:\s*(.*?)$'
    r'|illustrated:\s*(.*?)$', re.MULTILINE)
JUDGE = re.compile(r"\[1\] ([\w'\- ]+),")


def split_paragraphs(text):
    """Split on [n]; a marker starts a new paragraph only if n is 0-6 past the last one."""
    text = re.sub(r"\s+", " ", text.replace("\n", " ").replace("•", " "))
    starts = [m.start() for m in PARA_NUMBER.finditer(text)]
    if not starts:
        return [text]
    paragraphs, expected = [], 1
    for i, start in enumerate(starts):
        m = PARA_NUMBER.search(text[start:start + 6])
        if not m:
            continue
        number = int(m.group().strip("[]"))
        end = starts[i + 1] if i + 1 < len(starts) else len(text)
        if 0 <= number - expected <= 6:
            paragraphs.append(text[start:end])
            expected = number + 1
        elif paragraphs:
            paragraphs[-1] += text[start:end]
    return paragraphs


def clean_text(text):
    text = text.replace("\n", " ").replace("•", " ")
    text = SUPPRESSED.sub(" ", text)
    text = re.sub(r"\[\d+\]", " ", text)
    text = re.sub(r"[<>]", " ", text)
    text = re.sub(r"\[End of document\]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def formatted_paragraphs(paragraphs):
    out = [clean_text(p) for p in paragraphs if len(p.split()) < 250]
    return [p for p in out if len(p.split()) > 1]


def reduce_paragraph(paragraph, sentencize, lower=LOWER, upper=UPPER, marker=MARKER):
    """Cut a long paragraph to lower-upper words around the marker sentence (UMNLP logic).

    Grows with earlier sentences first, later ones only once no earlier sentence is left.
    Stops when no sentence is left on either side (UMNLP's loop could spin forever there).
    """
    sentences = sentencize(paragraph)
    target = next((i for i, s in enumerate(sentences) if marker in s), None)
    if target is None:
        return paragraph
    words = sentences[target].split()
    if len(words) > upper:
        at = len(sentences[target][:sentences[target].find(marker)].split())
        start = max(0, at - 125)
        result = [" ".join(words[start:start + 250])]
    else:
        result = [sentences[target]]
    count = len(result[0].split())
    before, after = target - 1, target + 1
    while count < lower and count < upper:
        added = False
        if before >= 0:
            w = sentences[before].split()
            if count + len(w) <= upper:
                result.insert(0, sentences[before])
                count += len(w)
            else:
                result.insert(0, " ".join(w[-(upper - count):]))
                count = upper
            added = True
            before -= 1
        if count >= lower or count >= upper:
            break
        if after < len(sentences) and not added:
            w = sentences[after].split()
            if count + len(w) <= upper:
                result.append(sentences[after])
                count += len(w)
            else:
                result.append(" ".join(w[:upper - count]))
                count = upper
            after += 1
            added = True
        if not added:
            break
    return " ".join(result)


def suppressed_sections(paragraphs, sentencize):
    sections = []
    for p in paragraphs:
        p = SUPPRESSED.sub("REFERENCE", p)
        for m in re.finditer("REFERENCE", p):
            marked = p[:m.start()] + MARKER + p[m.end():]
            sections.append(reduce_paragraph(marked, sentencize) if len(marked.split()) > UPPER else marked)
    return sections


def clean_quote(text):
    text = re.sub(r"[^\w\s]", "", text).lower().replace("\n", " ")
    text = re.sub(r"\d+", "", text).strip()
    return re.sub(r"\s+", " ", text)


def extract_quotes(sections):
    quotes = set()
    for s in sections:
        for groups in QUOTE.findall(s):
            q = next(filter(None, groups), "")
            if q and len(q.split()) > 5:
                quotes.add(clean_quote(q))
    return sorted(quotes)


def judge_surname(paragraphs):
    if not paragraphs:
        return None
    m = JUDGE.search(paragraphs[0])
    return m.group(1) if m else None


def latest_year(text, default=2026):
    years = [int(y) for y in YEAR.findall(text)]
    return max(years) if years else default


ENTITY_LABELS = {"EVENT", "GPE", "LAW", "LOC", "NORP", "ORG"}


def squash_entity(text):
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    return "".join(w.lower() for w in text.split() if w.isalpha() and w.lower() not in ENGLISH_STOP_WORDS)


def sentences_with_entities(doc):
    """[(sentence, [entity, ...]), ...] for sentences over 25 characters."""
    out = []
    for sent in doc.sents:
        if len(sent.text) > 25:
            ents = [squash_entity(e.text) for e in sent.ents if e.label_ in ENTITY_LABELS]
            out.append((sent.text, [e for e in ents if e]))
    return out


def load_spacy():
    import spacy
    nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
    nlp.max_length = 5_000_000
    return nlp


def process_set(set_name, nlp, n_process=4):
    folder = Path(SETS[set_name])
    query_ids = set(queries(set_name))
    names = sorted(p.name for p in folder.glob("*.txt"))
    texts = {n: read_case(folder / n) for n in names}
    records = {}
    for n in names:
        paragraphs = split_paragraphs(texts[n])
        records[n] = {
            "query": n in query_ids,
            "paragraphs_formatted": formatted_paragraphs(paragraphs),
            "judge": judge_surname(paragraphs),
            "year": latest_year(texts[n]),
            "_paragraphs": paragraphs,
        }
    cleaned = (clean_text(" ".join(records[n]["_paragraphs"])) for n in names)
    for n, doc in zip(names, nlp.pipe(cleaned, n_process=n_process, batch_size=8)):
        pairs = sentences_with_entities(doc)
        records[n]["sentences"] = [s for s, _ in pairs]
        records[n]["sentence_entities"] = [e for _, e in pairs]

    def sentencize(t):
        return [s.text for s in nlp(t).sents]

    for n in names:
        rec = records[n]
        sections = suppressed_sections(rec.pop("_paragraphs"), sentencize) if rec["query"] else []
        rec["sections"] = sections
        rec["quotes"] = extract_quotes(sections)
        rec["clean_text"] = clean_quote(texts[n])   # for quote matching against candidates
    return records


def main():
    nlp = load_spacy()
    for set_name in ("train", "test"):
        records = process_set(set_name, nlp)
        save_pickle(records, OUT / f"cases_{set_name}.pkl")
        n_q = sum(r["query"] for r in records.values())
        n_s = sum(len(r["sections"]) for r in records.values())
        print(f"{set_name}: {len(records)} cases, {n_q} queries, {n_s} citation sections")


if __name__ == "__main__":
    main()

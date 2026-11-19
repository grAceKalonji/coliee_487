"""Unit tests for the JNLP Task 1 reproduction (no models, no data files)."""
import unittest

import numpy as np
import pandas as pd

from src.jnlp import extract, model, pairs


def split_sentences(text):
    return [s.strip() + "." for s in text.split(".") if s.strip()]


class ExtractTests(unittest.TestCase):
    def test_split_paragraphs_follows_numbering(self):
        text = "Head [1] one. [2] two cites [1999] FC 3. [3] three."
        paras = extract.split_paragraphs(text)
        self.assertEqual(len(paras), 3)
        self.assertIn("[1999] FC 3", paras[1])   # out-of-sequence bracket stays inside

    def test_no_numbering_returns_whole_text(self):
        self.assertEqual(extract.split_paragraphs("a\nb"), ["a b"])

    def test_clean_text_drops_markers(self):
        out = extract.clean_text("[4] See <FRAGMENT_SUPPRESSED> here [End of document]")
        self.assertEqual(out, "See here")

    def test_sections_one_per_marker(self):
        paras = ["[1] A REFERENCE_SUPPRESSED and B CITATION_SUPPRESSED."]
        secs = extract.suppressed_sections(paras, split_sentences)
        self.assertEqual(len(secs), 2)
        self.assertIn("A TARGETCASE and B REFERENCE", secs[0])
        self.assertIn("A REFERENCE and B TARGETCASE", secs[1])

    def test_reduce_paragraph_centres_marker(self):
        filler = " ".join(f"Sentence {i} " + "word " * 20 + "." for i in range(30))
        para = filler + " The rule in TARGETCASE applies. " + filler
        out = extract.reduce_paragraph(para, split_sentences)
        self.assertIn("TARGETCASE", out)
        self.assertLessEqual(len(out.split()), extract.UPPER)
        self.assertGreaterEqual(len(out.split()), extract.LOWER)

    def test_reduce_paragraph_terminates_when_short(self):
        self.assertIn("TARGETCASE", extract.reduce_paragraph("Only TARGETCASE here.", split_sentences))

    def test_quotes(self):
        secs = ['He said: the applicant must show a serious issue to be tried here',
                '"too short quote"']
        q = extract.extract_quotes(secs)
        self.assertEqual(q, ["the applicant must show a serious issue to be tried here"])

    def test_judge_and_year(self):
        self.assertEqual(extract.judge_surname(["[1] Mactavish, J. : This is"]), "Mactavish")
        self.assertEqual(extract.latest_year("in 1999 and 2025, statute 2031"), 2025)
        self.assertEqual(extract.latest_year("no year"), 2026)


class PairTests(unittest.TestCase):
    def test_bm25_pool_ranks_and_excludes_self(self):
        cands = {"a.txt": "tariff customs duty import", "b.txt": "refugee claim asylum",
                 "q.txt": "refugee asylum claim"}
        out = pairs.bm25_pool({"q.txt": "refugee asylum claim hearing"}, cands, depth=2)
        self.assertEqual(out["q.txt"][0], "b.txt")
        self.assertNotIn("q.txt", out["q.txt"])

    def _info(self, vocab, emb_prop, emb_sent, prop_sets, sent_sets, **kw):
        base = {"emb_prop": np.asarray(emb_prop, np.float16).reshape(-1, 2),
                "emb_sent": np.asarray(emb_sent, np.float16).reshape(-1, 2),
                "emb_para": np.asarray(emb_sent, np.float16).reshape(-1, 2),
                "set_prop": vocab.matrix(prop_sets), "set_sent": vocab.matrix(sent_sets),
                "set_para": vocab.matrix(sent_sets), "words": set().union(*sent_sets) if sent_sets else set(),
                "entities": {"canada"}, "quotes": [], "clean_text": "", "year": 2020, "judge": "X"}
        base.update(kw)
        return base

    def test_query_features(self):
        v = pairs.Vocab()
        words = {"a", "b", "c", "d", "e", "f"}
        info = {
            "q": self._info(v, [[1, 0]], [[1, 0], [0, 1]], [words], [{"a"}],
                            quotes=["serious issue"]),
            "c1": self._info(v, [], [[1, 0]], [], [words], clean_text="a serious issue x", year=2010),
            "c2": self._info(v, [], [[0, 1]], [], [{"z"}], year=2024, judge="Y"),
            "c3": self._info(v, [], [], [], [], year=2000),
        }
        f = pairs.query_features("q", ["c1", "c2", "c3"], info, len(v.ids), "cpu")
        np.testing.assert_allclose(f["prop_max_cos_sim_sents"], [1, 0, 0], atol=1e-3)
        np.testing.assert_allclose(f["prop_max_jaccard_sents"], [1, 0, 0])
        np.testing.assert_allclose(f["prop_max_overlap_sents"], [1, 0, 0])
        np.testing.assert_allclose(f["max_overall"], [1, 0, 0], atol=1e-3)
        np.testing.assert_allclose(f["quotes_any"], [1, 0, 0])
        np.testing.assert_allclose(f["check_year"], [1, 0, 1])
        np.testing.assert_allclose(f["judge_match"], [1, 0, 1])
        # c1: query sentences cos 1 and 0 -> half in top bin, half in bottom bin
        self.assertAlmostEqual(float(f["bin_0.90_1.00"][0]), 0.5, places=3)
        self.assertAlmostEqual(float(f["bin_0.00_0.10"][0]), 0.5, places=3)
        self.assertEqual(float(f["bin_0.90_1.00"][2]), 0.0)   # no sentences -> zeros

    def test_features_list_matches_umnlp(self):
        self.assertEqual(len(pairs.FEATURES), 26)


class ModelTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame({"query": ["q1", "q1", "q1", "q2", "q2"],
                             "candidate": ["a", "b", "c", "a", "d"],
                             "match": [1, 0, 0, 0, 1],
                             "judge_pair": ["X|X", "X|Y", "X|Y", "Y|Y", "Y|Y"]})

    def test_infer1(self):
        df = self.frame()
        p = np.array([.9, .8, .1, .95, .2])
        pred = model.to_predictions(df, model.infer1(df, p), ["q1", "q2"])
        # top-2 per query, plus best query of each candidate (a->q2, c->q1)
        self.assertEqual(sorted(pred["q1"]), ["a", "b", "c"])
        self.assertEqual(sorted(pred["q2"]), ["a", "d"])

    def test_infer2(self):
        df = self.frame()
        p = np.array([.9, .1, .05, .3, .2])
        pred = model.to_predictions(df, model.infer2(df, p), ["q1", "q2"])
        self.assertEqual(sorted(pred["q1"]), ["a", "b", "c"])
        # a: > 0.65 for q1; b, c: their only query is q1; q2 keeps its best (a) and d (its only query)
        self.assertEqual(sorted(pred["q2"]), ["a", "d"])

    def test_no_fallback_rules(self):
        df = self.frame()
        p = np.array([.9, .8, .1, .95, .2])
        pred = model.to_predictions(df, model.RULES["infer1_nofb"](df, p), ["q1", "q2"])
        self.assertEqual(sorted(pred["q1"]), ["a", "b"])      # c no longer forced onto q1
        p = np.array([.9, .1, .05, .3, .2])
        pred = model.to_predictions(df, model.RULES["infer2_nofb"](df, p), ["q1", "q2"])
        self.assertEqual(pred, {"q1": ["a"], "q2": ["a"]})    # > 0.65, plus each query's best

    def test_judge_ratio_and_oversample(self):
        fit, ev = self.frame(), self.frame()
        model.add_judge_ratio(fit, ev)
        self.assertEqual(list(fit["judge_pair_ratio"][:2]), [50.0, 50.0])  # unseen -> mean share
        big = pd.DataFrame({"match": [1] + [0] * 399})
        self.assertEqual(int(model.oversample(big)["match"].sum()), 5)


if __name__ == "__main__":
    unittest.main()

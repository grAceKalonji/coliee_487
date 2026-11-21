"""Tests for the Task 1 improvements that need no GPU, LightGBM or real data."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.jnlp.llm_rerank import candidate_scores, candidates_per_query, load_cache, select_pairs
from src.jnlp.tune import apply_rule, per_query_f1, rule_grid, rule_name, tune


def pool():
    # two queries, three candidates each, stored in BM25 order
    return pd.DataFrame({"query": ["q1"] * 3 + ["q2"] * 3,
                         "candidate": ["a", "b", "c", "a", "d", "e"],
                         "match": [1, 0, 0, 0, 1, 1]})


class TestTune(unittest.TestCase):
    def test_grid_has_both_fallback_kinds(self):
        cfgs = list(rule_grid())
        self.assertTrue(any(c["fallback"] for c in cfgs) and any(not c["fallback"] for c in cfgs))
        self.assertEqual(rule_name({"kind": "top", "k": 2, "fallback": False}), "top2_nofb")

    def test_top_k_without_fallback(self):
        ev, s = pool(), np.array([0.9, 0.1, 0.2, 0.3, 0.8, 0.7])
        pick = apply_rule(ev, s, {"kind": "top", "k": 1, "fallback": False})
        self.assertEqual(list(ev["candidate"][pick]), ["a", "d"])

    def test_tune_finds_perfect_rule(self):
        ev, s = pool(), np.array([0.9, 0.1, 0.2, 0.05, 0.8, 0.7])
        labels = {"q1": ["a"], "q2": ["d"]}          # top-1 per query is exactly right
        rows, best_fb, best_nofb = tune(ev, s, ["q1", "q2"], labels)
        self.assertEqual(best_nofb["f1"], 1.0)
        self.assertEqual(best_nofb["rule"], "top1_nofb")

    def test_per_query_f1(self):
        self.assertEqual(per_query_f1({"q": ["a", "b"]}, {"q": ["a"]}), {"q": 2 * 0.5 * 1 / 1.5})


class TestRerankPieces(unittest.TestCase):
    def test_candidates_union_keeps_order(self):
        ev = pool()
        out = candidates_per_query(ev, [np.array([3, 2, 1, 3, 2, 1.]), np.array([1, 2, 3, 1, 2, 3.])], k=1)
        self.assertEqual(out, {"q1": ["a", "c"], "q2": ["a", "e"]})

    def test_select_pairs_best_paragraph(self):
        e = np.eye(4, dtype=np.float16)
        neural = {"q": {"emb_prop": e[:2]}, "c": {"emb_para": e[[1, 0, 3]]}}
        cases = {"c": {"paragraphs_formatted": ["p0", "p1", "p2"]}}
        # prop 0 matches para 1, prop 1 matches para 0
        self.assertEqual(sorted(select_pairs("q", ["c"], neural, cases, m=2)), [("c", 0, 1), ("c", 1, 0)])
        self.assertEqual(select_pairs("q", ["c"], {**neural, "q": {"emb_prop": e[:0]}}, cases), [])

    def test_cache_skips_half_written_line(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.jsonl"
            p.write_text(json.dumps({"k": "q|c|0|1", "s": 0.5}) + "\n" + '{"k": "q|c|1')
            self.assertEqual(load_cache(p), {"q|c|0|1": 0.5})

    def test_candidate_score_is_best_pair(self):
        ev = pool()
        jobs = [("q1", "a", 0, 0), ("q1", "a", 1, 0)]
        rr, best = candidate_scores(ev, jobs, {"q1|a|0|0": 0.2, "q1|a|1|0": 0.9})
        self.assertEqual(rr[0], 0.9)
        self.assertEqual(rr[1:].tolist(), [0.0] * 5)


if __name__ == "__main__":
    unittest.main()

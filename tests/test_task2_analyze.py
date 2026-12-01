"""Tests for the Task 2 failure analysis on made-up scores (no data needed)."""
import unittest

from src.task2.analyze import analyze, bucket, union_breakdown, per_model


def raw():
    # c1: gold a.  qwen3 keeps a (right), phi keeps b (wrong), deberta keeps nothing -> falls back to a
    # c2: gold a, b. qwen3 keeps a; phi keeps a, c; deberta keeps nothing -> falls back to c
    return {"qwen3": {"c1": {"a": 2.0, "b": -1.0, "c": -3.0}, "c2": {"a": 1.0, "b": -0.5, "c": -2.0}},
            "phi": {"c1": {"a": -1.0, "b": 1.0, "c": -2.0}, "c2": {"a": 0.5, "b": -1.0, "c": 0.2}},
            "deberta": {"c1": {"a": 0.80, "b": 0.10, "c": 0.20}, "c2": {"a": 0.30, "b": 0.10, "c": 0.85}}}


GOLD = {"c1": ["a"], "c2": ["a", "b"]}


class TestTask2Analyze(unittest.TestCase):
    def test_bucket(self):
        self.assertEqual([bucket(1), bucket(2), bucket(5)], ["1 gold", "2 gold", "3+ gold"])

    def test_fallback_counted(self):
        models, picks = per_model(raw(), GOLD)
        self.assertEqual(models["deberta"]["fallback_cases"], 2)
        self.assertEqual(models["deberta"]["fallback_right"], 1)        # a in c1 right, c in c2 wrong
        self.assertEqual(picks["phi"]["c2"], ["a", "c"])

    def test_union_breakdown(self):
        _, picks = per_model(raw(), GOLD)
        u = union_breakdown(picks, GOLD)
        # c1: a by qwen3+deberta (right), b by phi only (wrong); c2: a by qwen3+phi (right), c by phi+deberta (wrong)
        self.assertEqual(u["by_agreement"]["1 model"], {"picks": 1, "right": 0, "precision": 0.0})
        self.assertEqual(u["by_agreement"]["2 models"]["picks"], 3)
        self.assertEqual(u["wrong_picks_only_this_model_made"]["phi"], 1)

    def test_gold_coverage_and_report(self):
        a = analyze(raw(), GOLD)
        cov = a["gold_coverage"]
        self.assertEqual(cov["gold_total"], 3)
        self.assertEqual(cov["kept_by"]["none"], 1)                      # b in c2: nobody kept it
        self.assertEqual(cov["missed_by_all_best_rank"]["2"], 1)         # qwen3 ranked it 2nd
        self.assertEqual(a["by_gold_count"]["2 gold"]["cases"], 1)


if __name__ == "__main__":
    unittest.main()

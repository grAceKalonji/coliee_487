"""Tests for 2b (src.task2.fusion_tuned) on made-up scores (no data needed)."""
import unittest

from src.task2.fusion_tuned import apply, keep, mean_scores, probs, search, to_prob


def raw():
    # two cases; gold: c1 -> {a}, c2 -> {a, b}
    return {"qwen3": {"c1": {"a": 3.0, "b": 0.5, "c": -2.0}, "c2": {"a": 2.0, "b": 1.5, "c": -1.0}},
            "phi": {"c1": {"a": 1.0, "b": 2.0, "c": 0.2}, "c2": {"a": 1.0, "b": -0.5, "c": 0.3}},
            "deberta": {"c1": {"a": 0.95, "b": 0.20, "c": 0.91}, "c2": {"a": 0.80, "b": 0.70, "c": 0.10}}}


GOLD = {"c1": ["a"], "c2": ["a", "b"]}


class TestFusionTuned(unittest.TestCase):
    def test_probabilities(self):
        self.assertAlmostEqual(to_prob("qwen3", 0.0), 0.5)
        self.assertAlmostEqual(to_prob("deberta", 0.7), 0.7)
        self.assertLess(to_prob("phi", -1000.0), 1e-6)      # no overflow on extreme scores

    def test_keep_rules_and_fallback(self):
        s = {"a": 0.9, "b": 0.6, "c": 0.2}
        self.assertEqual(keep(s, "abs", 0.5), ["a", "b"])
        self.assertEqual(keep(s, "abs", 0.95), ["a"])       # nothing passes -> top-1
        self.assertEqual(keep(s, "rel", 0.6), ["a", "b"])   # 0.6 >= 0.6 * 0.9
        self.assertEqual(keep({}, "abs", 0.5), [])

    def test_mean_and_union(self):
        P = probs(raw())
        m = mean_scores(P, ["qwen3", "deberta"], "c1")
        self.assertAlmostEqual(m["a"], (to_prob("qwen3", 3.0) + 0.95) / 2)
        cfg = {"kind": "union_tuned", "models": ["qwen3", "phi", "deberta"], "thresholds": [0.9, 0.99, 0.99]}
        self.assertEqual(apply(cfg, P, ["c1"])["c1"], ["a", "b"])   # qwen3 keeps a; phi, deberta fall back to b, a

    def test_search_finds_a_perfect_rule(self):
        rows = search(probs(raw()), GOLD)
        self.assertAlmostEqual(rows[0]["f1"], 1.0)
        self.assertGreaterEqual(rows[0]["f1"], rows[-1]["f1"])


if __name__ == "__main__":
    unittest.main()

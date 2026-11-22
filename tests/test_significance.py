"""Tests for src.jnlp.significance on made-up predictions (no data needed)."""
import unittest

import numpy as np

from src.jnlp.significance import bootstrap_ci, counts, holm, micro_f1, randomization_p


def labels(n=60):
    return {f"q{i:02d}": [f"g{i}a", f"g{i}b"] for i in range(n)}


class TestSignificance(unittest.TestCase):
    def test_counts_and_micro_f1(self):
        c = counts({"q00": ["g0a", "x"]}, {"q00": ["g0a", "g0b"], "q01": ["g1a"]})
        self.assertEqual(c[:, 0].tolist(), [1, 1, 1])      # 1 hit, 1 wrong, 1 missed
        self.assertEqual(c[:, 1].tolist(), [0, 0, 1])      # no prediction: all missed
        self.assertAlmostEqual(float(micro_f1(*c.sum(1))), 0.4)   # P 1/2, R 1/3

    def test_same_system_is_not_significant(self):
        lab = labels()
        a = counts({q: [g[0], "x"] for q, g in lab.items()}, lab)
        diff, p = randomization_p(a, a.copy(), rounds=500)
        self.assertEqual(diff, 0.0)
        self.assertEqual(p, 1.0)

    def test_clearly_better_system_is_significant(self):
        lab = labels()
        a = counts({q: ["x"] for q in lab}, lab)           # never right
        b = counts({q: list(g) for q, g in lab.items()}, lab)   # always right
        diff, p = randomization_p(a, b, rounds=500)
        self.assertAlmostEqual(diff, 1.0)
        self.assertLess(p, 0.01)
        lo, hi = bootstrap_ci(a, b, rounds=500)
        self.assertGreater(lo, 0.9)

    def test_holm(self):
        self.assertEqual(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


if __name__ == "__main__":
    unittest.main()

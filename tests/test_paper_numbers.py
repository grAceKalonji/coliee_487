"""Tests for the pure helpers in src.paper_numbers."""
import unittest

import numpy as np
import pandas as pd

from src.paper_numbers import by_gold_count, f1_of, found_and_lost, micro, rank_moves, ranks, wins_losses

LABELS = {"q1": ["a"], "q2": ["b", "c"]}


class TestPaperNumbers(unittest.TestCase):
    def test_f1_and_micro(self):
        self.assertEqual(f1_of(["a"], ["a"]), 1.0)
        self.assertEqual(f1_of([], ["a"]), 0.0)
        m = micro({"q1": ["a", "x"], "q2": ["b"]}, LABELS)
        self.assertEqual((m["tp"], m["fp"], m["fn"]), (2, 1, 1))

    def test_wins_losses_and_found_lost(self):
        a = {"q1": ["x"], "q2": ["b"]}
        b = {"q1": ["a"], "q2": ["x"]}
        self.assertEqual(wins_losses(a, b, LABELS), {"b higher": 1, "b lower": 1})
        self.assertEqual(found_and_lost(a, b, LABELS), {"gold found only after": 1, "gold lost after": 1})

    def test_by_gold_count(self):
        out = by_gold_count({"s": {"q1": ["a"], "q2": ["b"]}}, LABELS)
        self.assertEqual(out["1"]["queries"], 1)
        self.assertEqual(out["2-3"]["s"]["recall"], 0.5)

    def test_ranks_and_moves(self):
        ev = pd.DataFrame({"query": ["q", "q", "q"], "candidate": ["a", "b", "c"]})
        r1 = ranks(ev, np.array([0.1, 0.9, 0.5]))
        self.assertEqual(r1.tolist(), [3, 1, 2])
        r2 = ranks(ev, np.array([0.95, 0.9, 0.5]))
        moves = rank_moves(r1, r2, np.array([True, False, False]))
        self.assertEqual((moves["moved up"], moves["at rank 1 after"]), (1, 1))


if __name__ == "__main__":
    unittest.main()

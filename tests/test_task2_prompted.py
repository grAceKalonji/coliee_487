"""Tests for the prompted (notebook-style) Task 2 scorer, CPU parts only."""
import unittest

from src.task2.llm_scorer import SYSTEM
from src.task2.prompted import build_messages, evaluate, pick_example

CASES = {"a": {"fragment": "fa", "paragraphs": {"001.txt": "pa1", "002.txt": "pa2"}},
         "b": {"fragment": "fb", "paragraphs": {"001.txt": "pb1"}},
         "c": {"fragment": "fc", "paragraphs": {"001.txt": "pc1"}}}
LABELS = {"a": ["002.txt"], "b": ["001.txt"], "c": ["001.txt"]}


class TestPrompted(unittest.TestCase):
    def test_zero_and_one_shot_messages(self):
        zero = build_messages("frag", "para")
        self.assertEqual([m["role"] for m in zero], ["system", "user"])
        self.assertEqual(zero[0]["content"], SYSTEM)
        one = build_messages("frag", "para", ("ex frag", "ex para"))
        self.assertEqual([m["role"] for m in one], ["system", "user", "assistant", "user"])
        self.assertEqual(one[2]["content"], "YES")
        self.assertIn("ex para", one[1]["content"])
        self.assertIn("para", one[3]["content"])

    def test_example_only_from_training_cases(self):
        for seed in range(20):
            c, p, frag, para = pick_example(CASES, LABELS, ["a", "b"], seed)
            self.assertIn(c, ["a", "b"])                 # never "c" (not in the fit split)
            self.assertIn(p, LABELS[c])                  # always a gold paragraph
            self.assertEqual(para, CASES[c]["paragraphs"][p])
        self.assertEqual(pick_example(CASES, LABELS, ["a", "b"]), pick_example(CASES, LABELS, ["a", "b"]))

    def test_evaluate_uses_fusion3_rule(self):
        scores = {"a": {"001.txt": -1.0, "002.txt": 2.0}, "b": {"001.txt": -0.5}}
        pred, row = evaluate("x", scores, {"dev": {"a": ["002.txt"], "b": ["001.txt"]}})
        self.assertEqual(pred, {"a": ["002.txt"], "b": ["001.txt"]})   # b: nothing > 0 -> top-1
        self.assertEqual(row["dev"]["f1"], 1.0)


if __name__ == "__main__":
    unittest.main()

import unittest
from types import SimpleNamespace

from src.task2.fusion3 import threshold_for, union
from src.task2.llm_scorer import FRAG_CHARS, PARA_CHARS, first_token_ids, messages, user_turn
from src.task2.nli import clip_words, label_ids, mrr_at_10
from src.task2.scores import hold_out, pairs, select_threshold

CASES = {
    "001": {"fragment": "f", "paragraphs": {f"{i:03d}.txt": "p" for i in range(1, 11)}},
    "002": {"fragment": "f", "paragraphs": {"001.txt": "p", "002.txt": "p"}},
}
LABELS = {"001": ["003.txt"], "002": ["001.txt", "002.txt"]}


class TestPairs(unittest.TestCase):
    def test_ratio_and_labels(self):
        out = pairs(CASES, LABELS, ["001"], neg_ratio=3)
        self.assertEqual(sum(y for _, _, y in out), 1)
        self.assertEqual(sum(1 - y for _, _, y in out), 3)
        self.assertTrue(all(p != "003.txt" for _, p, y in out if y == 0))

    def test_not_enough_negatives(self):
        out = pairs(CASES, LABELS, ["002"], neg_ratio=5)
        self.assertEqual([y for _, _, y in out], [1, 1])

    def test_deterministic(self):
        self.assertEqual(pairs(CASES, LABELS, ["001"], 3), pairs(CASES, LABELS, ["001"], 3))

    def test_hold_out(self):
        fit, val = hold_out([f"{i:03d}" for i in range(20)])
        self.assertEqual(len(val), 2)
        self.assertFalse(set(fit) & set(val))


class TestSelection(unittest.TestCase):
    def test_threshold_and_fallback(self):
        self.assertEqual(select_threshold({"a": 0.95, "b": 0.91, "c": 0.2}, 0.9), ["a", "b"])
        self.assertEqual(select_threshold({"a": -1.0, "b": -0.5}, 0.0), ["b"])
        self.assertEqual(select_threshold({}, 0.0), [])

    def test_union(self):
        self.assertEqual(union([{"x": ["a"]}, {"x": ["b", "a"]}, {"y": ["c"]}]),
                         {"x": ["a", "b"], "y": ["c"]})

    def test_thresholds(self):
        self.assertEqual(threshold_for("deberta"), 0.9)
        self.assertEqual(threshold_for("qwen_full"), 0.0)


class TestPrompt(unittest.TestCase):
    def test_truncation_matches_paper(self):
        u = user_turn("f" * 900, "p" * 1200)
        self.assertIn("f" * FRAG_CHARS + "\n", u)
        self.assertNotIn("f" * (FRAG_CHARS + 1), u)
        self.assertNotIn("p" * (PARA_CHARS + 1), u)

    def test_no_truncate(self):
        self.assertIn("p" * 1200, user_turn("f", "p" * 1200, truncate=False))

    def test_messages(self):
        m = messages("f", "p", label=1)
        self.assertEqual([x["role"] for x in m], ["system", "user", "assistant"])
        self.assertEqual(m[-1]["content"], "YES")
        self.assertEqual(len(messages("f", "p")), 2)

    def test_first_token_ids(self):
        vocab = {"YES": [5], "Yes": [6], "yes": [6], " YES": [7, 1]}
        tok = SimpleNamespace(encode=lambda s, add_special_tokens=False: vocab[s])
        self.assertEqual(first_token_ids(tok, list(vocab)), [5, 6, 7])


class TestNLI(unittest.TestCase):
    def test_clip(self):
        self.assertEqual(clip_words("a b c d", 2), "a b")

    def test_label_ids(self):
        cfg = SimpleNamespace(id2label={0: "entailment", 1: "neutral", 2: "contradiction"})
        self.assertEqual(label_ids(cfg), (0, 1))
        cfg = SimpleNamespace(id2label={"0": "CONTRADICTION", "1": "ENTAILMENT", "2": "NEUTRAL"})
        self.assertEqual(label_ids(cfg), (1, 2))

    def test_mrr(self):
        scores = {"x": {"a": 0.9, "b": 0.8}, "y": {"a": 0.9, "b": 0.1}}
        self.assertAlmostEqual(mrr_at_10(scores, {"x": ["b"], "y": ["a"]}), 0.75)


if __name__ == "__main__":
    unittest.main()

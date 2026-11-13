import unittest

from src.task2.data import base_context, clean, make_splits, normalize_labels
from src.task2.features import FEATURES, case_features, overlap, ranks, ratio
from src.task2.select import predict, select, tune


class TestLabels(unittest.TestCase):
    def test_mixed_formats(self):
        raw = {"001": ["027.txt"], "002": "036.txt, 037.txt", "003": "005.txt"}
        self.assertEqual(normalize_labels(raw),
                         {"001": ["027.txt"], "002": ["036.txt", "037.txt"], "003": ["005.txt"]})

    def test_string_not_counted_as_characters(self):
        self.assertEqual(len(normalize_labels({"x": "001.txt"})["x"]), 1)


class TestText(unittest.TestCase):
    def test_clean_drops_number_and_markers(self):
        self.assertEqual(clean(" [12]  The  court <FRAGMENT_SUPPRESSED> held\n"), "The court held")

    def test_context_all_markers(self):
        text = "a b c FRAGMENT_SUPPRESSED d e x y FRAGMENT_SUPPRESSED z"
        self.assertEqual(base_context(text, window=1), "c d y z")

    def test_context_no_marker(self):
        self.assertEqual(base_context("no marker here"), "")


class TestSplits(unittest.TestCase):
    def test_dev_multi_subset(self):
        labels = {f"{i:03d}": (["a", "b"] if i % 3 == 0 else ["a"]) for i in range(50)}
        s = make_splits(labels)
        self.assertEqual(len(s["dev"]), 10)
        self.assertFalse(set(s["dev"]) & set(s["train"]))
        self.assertTrue(set(s["dev_multi"]) <= set(s["dev"]))
        self.assertTrue(all(len(labels[c]) >= 2 for c in s["dev_multi"]))
        self.assertEqual(s, make_splits(labels))  # deterministic


class TestFeatures(unittest.TestCase):
    def test_helpers(self):
        self.assertEqual(ranks({"a": 1.0, "b": 3.0, "c": 1.0}), {"b": 1, "a": 2, "c": 3})
        self.assertEqual(ratio({"a": 0.0}), {"a": 0.0})
        self.assertAlmostEqual(overlap(["visa", "officer"], ["visa", "court"]), 0.5)

    def test_case_rows(self):
        case = {"fragment": "visa officer refused",
                "context": "humanitarian grounds",
                "paragraphs": {"001.txt": "The visa officer refused the application.",
                               "002.txt": "Costs are awarded.",
                               "003.txt": "Humanitarian grounds were weighed."}}
        pids, rows = case_features(case)
        self.assertEqual(pids, ["001.txt", "002.txt", "003.txt"])
        self.assertTrue(all(len(r) == len(FEATURES) for r in rows))
        f = {name: i for i, name in enumerate(FEATURES)}
        self.assertEqual(rows[0][f["bm25_frag_rank"]], 1)
        self.assertEqual(rows[0][f["bm25_frag_ratio"]], 1.0)
        self.assertEqual(rows[2][f["bm25_ctx_rank"]], 1)
        self.assertEqual(rows[0][f["is_first"]], 1.0)
        self.assertEqual(rows[2][f["position"]], 1.0)


class TestSelect(unittest.TestCase):
    def test_relative_cutoff(self):
        s = {"a": 1.0, "b": 0.8, "c": 0.3}
        self.assertEqual(select(s, 0.5, 5), ["a", "b"])
        self.assertEqual(select(s, 0.5, 1), ["a"])
        self.assertEqual(select(s, 1.0, 1), ["a"])
        self.assertEqual(select({}, 0.5, 3), [])

    def test_all_zero_keeps_min(self):
        self.assertEqual(select({"a": 0.0, "b": 0.0}, 0.5, 1), ["a"])

    def test_tune_prefers_multi_when_gold_is_multi(self):
        scores = {"x": {"a": 1.0, "b": 0.9, "c": 0.1}, "y": {"a": 1.0, "b": 0.95, "c": 0.2}}
        labels = {"x": ["a", "b"], "y": ["a", "b"]}
        r, m, f1 = tune(scores, labels)
        self.assertEqual(f1, 1.0)
        self.assertEqual(predict(scores, r, m), {"x": ["a", "b"], "y": ["a", "b"]})


if __name__ == "__main__":
    unittest.main()

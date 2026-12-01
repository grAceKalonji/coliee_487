"""Tests for src.run_info (no git, GPU or data needed)."""
import tempfile
import unittest
from pathlib import Path

from src.run_info import result_files, sha256, versions


class TestRunInfo(unittest.TestCase):
    def test_result_files(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "sub").mkdir()
            (root / "sub" / "a.json").write_text("{}")
            files = result_files(root)
            self.assertEqual(len(files), 1)
            self.assertEqual(files[0]["bytes"], 2)
            self.assertEqual(files[0]["sha256"], sha256(root / "sub" / "a.json"))

    def test_versions_has_every_package(self):
        v = versions()
        self.assertIn("transformers", v)
        self.assertIn("numpy", v)


if __name__ == "__main__":
    unittest.main()

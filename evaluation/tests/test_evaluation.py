"""Checks for the evaluation code: metrics against scikit-learn, the split, and the committed runs.

    python -m unittest discover tests      (from evaluation/)
"""
import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import empty_diff_rule, load_run, split_of  # noqa: E402
from stats_utils import bootstrap_ci, cmh, f1, mcnemar_p, prf  # noqa: E402


class Metrics(unittest.TestCase):
    def test_prf_matches_sklearn(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            g, p = rng.random(200) < 0.3, rng.random(200) < 0.4
            ours = prf(g, p)
            ref = (precision_score(g, p, zero_division=0), recall_score(g, p, zero_division=0),
                   f1_score(g, p, zero_division=0))
            np.testing.assert_allclose(ours, ref)

    def test_prf_degenerate(self):
        self.assertEqual(prf([False, False], [False, False]), (0.0, 0.0, 0.0))
        self.assertEqual(prf([True, False], [True, False]), (1.0, 1.0, 1.0))

    def test_bootstrap_ci_contains_estimate(self):
        rng = np.random.default_rng(1)
        g, p = rng.random(300) < 0.3, rng.random(300) < 0.3
        lo, hi = bootstrap_ci(f1, g, p, B=500)
        self.assertLessEqual(lo, f1(g, p))
        self.assertGreaterEqual(hi, f1(g, p))

    def test_mcnemar_counts(self):
        gold = np.array([1, 1, 0, 0], bool)
        a = np.array([1, 1, 0, 1], bool)   # right on 3
        b = np.array([0, 1, 0, 0], bool)   # right on 3
        _, only_a, only_b = mcnemar_p(gold, a, b)
        self.assertEqual((only_a, only_b), (1, 1))

    def test_cmh_no_association(self):
        o, lo, hi, p = cmh([[[10, 10], [10, 10]], [[5, 15], [5, 15]]])
        self.assertAlmostEqual(o, 1.0)
        self.assertGreater(p, 0.5)


class Data(unittest.TestCase):
    def test_split_sizes(self):
        d = load_run("v1_medium")
        self.assertEqual(len(d), 974)
        self.assertEqual((d["split"] == "dev").sum(), 325)
        self.assertEqual((d["split"] == "test").sum(), 649)

    def test_split_matches_run_files(self):
        self.assertTrue((load_run("v2_test")["split"] == "test").all())
        self.assertTrue((load_run("v2_dev")["split"] == "dev").all())
        self.assertEqual(split_of(3167530295), split_of("3167530295"))

    def test_empty_diff_rule(self):
        d = load_run("v2_test")
        rule = empty_diff_rule(d)
        self.assertTrue(set(rule) <= {"aligned", "misaligned"})
        self.assertTrue((rule[~d["has_readable_diff"].astype(bool) & (d["diff_status"] != "patch_unavailable")]
                         == "misaligned").all())


if __name__ == "__main__":
    unittest.main()

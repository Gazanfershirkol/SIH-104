"""Unit tests for research.metrics — EER, minDCF, ROC-AUC, FAR/FRR, CM,
score/latency summaries. Deterministic numpy-only; no model required."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from research.metrics import (
    eer, eer_with_threshold, roc_auc, min_dcf, far_frr, confusion_matrix,
    score_summary, latency_summary, roc_curve,
)


class TestEER(unittest.TestCase):
    def test_perfect_separation_eer_zero(self):
        labels = [0, 0, 0, 1, 1, 1]
        scores = [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0]
        self.assertAlmostEqual(eer(labels, scores), 0.0, places=6)

    def test_perfect_separation_inverted(self):
        # High score = spoof. Here genuine carry the HIGHEST scores and spoof
        # the lowest: perfectly anti-informative -> EER at the "all/equal error"
        # operating point is 1.0 (system is exactly backwards).
        labels = [0, 0, 1, 1]
        scores = [5.0, 4.0, -5.0, -4.0]
        self.assertAlmostEqual(eer(labels, scores), 1.0, places=6)

    def test_eer_50_percent_when_indistinguishable(self):
        labels = [0, 0, 0, 1, 1, 1]
        scores = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.assertAlmostEqual(eer(labels, scores), 0.5, places=6)

    def test_interleaved_eer_known(self):
        # scores: genuine at 0.2/0.4, spoof at 0.1/0.3 => EER 0.5
        labels = [0, 0, 1, 1]
        scores = [0.2, 0.4, 0.1, 0.3]
        self.assertAlmostEqual(eer(labels, scores), 0.5, places=6)

    def test_longer_interleaved(self):
        rng = np.random.default_rng(42)
        labels = np.array([0] * 100 + [1] * 100)
        scores = np.concatenate([
            rng.normal(-1.0, 1.0, 100),
            rng.normal(1.0, 1.0, 100),
        ])
        e = eer(labels, scores)
        self.assertGreaterEqual(e, 0.0)
        self.assertLessEqual(e, 0.5)  # separable distributions
        self.assertGreater(e, 0.05)

    def test_single_sample(self):
        self.assertTrue(np.isnan(eer([0], [1.0])) or eer([0], [1.0]) == 0.0)

    def test_mismatched_length_raises(self):
        with self.assertRaises(ValueError):
            eer([1, 0], [1.0])


class TestEERWithThreshold(unittest.TestCase):
    def test_threshold_consistent_with_operating_point(self):
        labels = [0] * 10 + [1] * 10
        scores = np.concatenate([np.linspace(-2, -0.1, 10), np.linspace(1, 2, 10)])
        e, tau = eer_with_threshold(labels, scores)
        far, frr = far_frr(labels, scores, tau)
        self.assertAlmostEqual(far, frr, places=4)
        self.assertAlmostEqual((far + frr) / 2.0, e, places=4)
        self.assertTrue(-2.0 < tau < 2.0)


class TestRocAuc(unittest.TestCase):
    def test_perfect_auc_1(self):
        labels = [0, 0, 1, 1]
        scores = [-2.0, -1.0, 1.0, 2.0]
        self.assertAlmostEqual(roc_auc(labels, scores), 1.0, places=6)

    def test_random_auc_half(self):
        labels = [0, 0, 1, 1]
        scores = [0.2, 0.3, 0.1, 0.4]  # interleaved, symmetric -> 0.5
        self.assertAlmostEqual(roc_auc(labels, scores), 0.5, places=3)

    def test_inverted_separation_auc_0(self):
        labels = [0, 0, 1, 1]
        scores = [2.0, 1.0, -1.0, -2.0]
        self.assertAlmostEqual(roc_auc(labels, scores), 0.0, places=6)


class TestMinDcf(unittest.TestCase):
    def test_perfect_eer_min_dcf_zero(self):
        labels = [0, 0, 0, 1, 1, 1]
        scores = [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0]
        dcf, tau = min_dcf(labels, scores)
        self.assertAlmostEqual(dcf, 0.0, places=6)

    def test_min_dcf_below_max_cost(self):
        rng = np.random.default_rng(7)
        labels = np.array([0] * 80 + [1] * 80)
        scores = np.concatenate([rng.normal(-2, 1, 80), rng.normal(2, 1, 80)])
        dcf, tau = min_dcf(labels, scores)
        self.assertGreaterEqual(dcf, 0.0)
        # c_miss=1, p_target=0.01 => naive "trust all" cost = 0.01 * FRR(=0) = 0 impossible;
        # sanity bound: cost is small given good separation.
        self.assertLess(dcf, 0.05)

    def test_min_dcf_all_spoof(self):
        # no genuine samples in pool => FAR is 0 by definition; separating
        # threshold catches all spoof => FRR 0 => cost 0.
        labels = [1, 1]
        scores = [-5.0, -5.0]
        dcf, tau = min_dcf(labels, scores)
        self.assertAlmostEqual(dcf, 0.0, places=6)


class TestFarFrrAndCM(unittest.TestCase):
    def test_far_frr(self):
        labels = [0, 0, 0, 1, 1, 1]
        scores = [0.1, 0.2, 0.9, 0.8, 0.15, 0.7]
        far, frr = far_frr(labels, scores, tau=0.5)
        # predict spoof if score >= 0.5: genuine caught {0.9}=1; spoof missed {0.15}=1
        self.assertEqual(far, 1 / 3)
        self.assertEqual(frr, 1 / 3)

    def test_confusion_matrix_symmetry(self):
        labels = [0, 0, 1, 1, 1]
        scores = [0.0, 0.9, 0.6, 0.7, 0.8]
        cm = confusion_matrix(labels, scores, tau=0.5)
        self.assertEqual(int(cm[0, 0] + cm[0, 1]), 2)
        self.assertEqual(int(cm[1, 0] + cm[1, 1]), 3)
        self.assertEqual(int(cm.sum()), 5)


class TestSummaries(unittest.TestCase):
    def test_score_summary(self):
        s = score_summary([1.0, 2.0, 3.0])
        self.assertEqual(s["n"], 3)
        self.assertAlmostEqual(s["mean"], 2.0)
        self.assertAlmostEqual(s["median"], 2.0)
        self.assertAlmostEqual(s["min"], 1.0)
        self.assertAlmostEqual(s["max"], 3.0)

    def test_latency_summary(self):
        l = latency_summary([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0])
        self.assertEqual(l["n"], 10)
        self.assertAlmostEqual(l["median"], 55.0)   # avg of 5th/6th (50,60)
        self.assertAlmostEqual(l["p95"], 95.5, places=4)  # numpy linear interp
        self.assertAlmostEqual(l["mean"], 55.0)

    def test_empty_summaries(self):
        self.assertEqual(score_summary([])["n"], 0)
        self.assertEqual(latency_summary([])["n"], 0)


class TestDeterminism(unittest.TestCase):
    def test_metrics_deterministic(self):
        rng = np.random.default_rng(123)
        labels = np.array([0] * 150 + [1] * 150)
        scores = np.concatenate([rng.normal(0.5, 1.2, 150), rng.normal(-0.5, 1.2, 150)])
        a = (eer(labels, scores), roc_auc(labels, scores), min_dcf(labels, scores))
        b = (eer(labels, scores), roc_auc(labels, scores), min_dcf(labels, scores))
        self.assertEqual(a, b)

    def test_roc_curve_monotone(self):
        rng = np.random.default_rng(5)
        labels = np.array([0] * 50 + [1] * 50)
        scores = np.concatenate([rng.normal(0, 1, 50), rng.normal(1, 1, 50)])
        thr, far, frr = roc_curve(labels, scores)
        self.assertEqual(thr.size, far.size)
        self.assertEqual(far.size, frr.size)
        self.assertTrue(np.all(np.diff(far) >= 0))   # FAR monotone as threshold falls
        self.assertTrue(np.all(np.diff(frr) <= 0))   # FRR monotone down


if __name__ == "__main__":
    unittest.main()
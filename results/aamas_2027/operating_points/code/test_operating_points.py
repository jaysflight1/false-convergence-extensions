"""Numerical/orientation tests, deliberately using only synthetic data."""
import unittest
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from .operating_points import ap, auc, metrics


class MetricsTests(unittest.TestCase):
    def test_ap_auc_ties_independent(self):
        rng = np.random.default_rng(5)
        for n in (10, 30, 99):
            y = rng.integers(0, 2, n)
            scores = rng.integers(0, 5, n)
            for yy, ss in ((y, scores), (1-y, -scores)):
                self.assertAlmostEqual(ap(yy, ss), average_precision_score(yy, ss), places=14)
                self.assertAlmostEqual(auc(yy, ss), roc_auc_score(yy, ss), places=14)

    def test_constant_scores_equal_prevalence(self):
        y = np.array([0, 0, 0, 1])
        self.assertEqual(ap(y, np.zeros(4)), .25)
        self.assertEqual(ap(1-y, np.zeros(4)), .75)
        self.assertEqual(auc(y, np.zeros(4)), .5)

    def test_orientations_counts(self):
        y = np.tile([0, 0, 0, 1], 2)
        folds = np.repeat([0, 1], 4)
        m = metrics(y, y.astype(float), folds, np.arange(8))
        self.assertEqual(m['retain_25pct/selected_TC'], 2)
        self.assertEqual(m['retain_25pct/correctness'], 1)
        self.assertEqual(m['flag_25pct/selected_FC'], 2)
        self.assertEqual(m['flag_25pct/FC_precision'], 1)
        self.assertEqual(m['flag_25pct/FC_recall'], 1/3)
        self.assertEqual(m['mean_fold_ap_TC'], 1)
        self.assertEqual(m['mean_fold_ap_FC'], 1)

    def test_fold_monotone_rescaling(self):
        y = np.array([0, 1, 0, 0, 1, 0, 1, 0])
        s = np.array([1., 3, 2, 4, 1, 3, 2, 4])
        f = np.repeat([0, 1], 4)
        t = np.arange(8)
        shifted = np.where(f == 1, 100 + 3*s, -20 + 2*s)
        self.assertEqual(metrics(y, s, f, t), metrics(y, shifted, f, t))

    def test_reranking_bootstrap_duplicates(self):
        y, s = np.array([0, 1, 0, 1]), np.array([0., 1, 2, 3])
        ix = np.array([0, 1, 1, 3])
        m = metrics(y[ix], s[ix], np.zeros(4, dtype=int), np.arange(4)[ix])
        self.assertEqual(m['retain_50pct/selected_TC'], 2)
        self.assertEqual(m['flag_50pct/selected_TC'], 1)
        self.assertAlmostEqual(m['mean_fold_ap_TC'], average_precision_score(y[ix], s[ix]))

    def test_ties_use_label_blind_keys(self):
        y = np.array([0, 1, 0, 1])
        keys = np.array([3, 2, 1, 0])
        m = metrics(y, np.zeros(4), np.zeros(4, dtype=int), keys)
        self.assertEqual(m['retain_25pct/selected_TC'], 1)
        perm = np.array([3, 1, 2, 0])
        self.assertEqual(m, metrics(y[perm], np.zeros(4), np.zeros(4, dtype=int), keys[perm]))

    def test_single_class_rejected(self):
        with self.assertRaises(ValueError):
            ap(np.ones(4), np.arange(4))


if __name__ == '__main__':
    unittest.main()

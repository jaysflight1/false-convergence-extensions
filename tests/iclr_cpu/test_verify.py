import unittest
import numpy as np
from src.iclr_cpu.verify import pairwise_auc, close


class VerificationTests(unittest.TestCase):
    def test_known_ranking_with_ties_and_reversed_orientation(self):
        y = [0, 0, 1, 1]
        scores = np.array([0., 1., 1., 2.])
        self.assertEqual(pairwise_auc(y, scores), .875)
        self.assertEqual(pairwise_auc(y, -scores), .125)

    def test_missing_or_single_class_predictions_rejected(self):
        with self.assertRaises(ValueError):
            pairwise_auc([0, 1], [0, np.nan])
        with self.assertRaises(ValueError):
            pairwise_auc([1, 1], [0, 1])

    def test_changed_report_is_detected(self):
        with self.assertRaises(AssertionError):
            close(.748, .749)
        with self.assertRaises(AssertionError):
            close(.748, float('nan'))

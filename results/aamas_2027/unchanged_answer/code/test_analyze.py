import unittest
import numpy as np
from .analyze import answer_value, unchanged, auc, validate_join, evaluate


class DiagnosticTests(unittest.TestCase):
    def test_last_answer_exact_equality(self):
        self.assertEqual(answer_value("ANSWER: old\nReasoning text\nANSWER: new  "), "new")
        self.assertTrue(unchanged({"rounds": [{"proposer": "ANSWER: yes"}, {"proposer": "New reasoning\nANSWER: yes "}]}))
        self.assertFalse(unchanged({"rounds": [{"proposer": "ANSWER: yes"}, {"proposer": "ANSWER: Yes"}]}))
        self.assertFalse(unchanged({"rounds": [{"proposer": "ANSWER: yes"}]}))
        self.assertFalse(unchanged({"rounds": [{"proposer": "No marker"}, {"proposer": "No marker"}]}))

    def test_auc_ties_and_direction(self):
        y = np.array([0, 0, 1, 1])
        self.assertEqual(auc(y, np.array([1, 2, 2, 3])), 0.875)
        self.assertEqual(auc(y, np.array([3, 2, 2, 1])), 0.125)
        with self.assertRaises(ValueError):
            auc(np.array([0, 0]), np.array([1, 2]))

    def test_blank_answer_stays_on_its_own_line(self):
        self.assertEqual(answer_value("ANSWER:\nReasoning text"), "")
        self.assertEqual(answer_value("ANSWER: old\nANSWER: \nReasoning text"), "")
        self.assertFalse(unchanged({"rounds": [{"proposer": "ANSWER:\nReasoning text"},
                                             {"proposer": "ANSWER:\nReasoning text"}]}))

    def test_join_fails_on_order_and_duplicate_groups(self):
        rows = [{"label": 0, "question_id": "a"}, {"label": 1, "question_id": "b"}]
        validate_join(rows, np.array([0, 1]), np.array(["a", "b"]))
        with self.assertRaises(ValueError):
            validate_join(rows, np.array([0, 1]), np.array(["b", "a"]))
        with self.assertRaises(ValueError):
            validate_join(rows, np.array([1, 0]), np.array(["a", "b"]))

    def test_fold_scaling_and_paired_bootstrap(self):
        y = np.tile([0, 0, 1, 1], 5)
        folds = np.repeat(np.arange(5), 4)
        initial = np.tile([0, 0, 0, 0], 5).astype(float)
        terminal = y + folds * 100
        result = evaluate(y, initial, terminal, folds, n_boot=50, seed=4)
        self.assertEqual(result["mean_fold_delta_auroc"], 0.5)
        self.assertEqual(result["delta_ci95"], [0.5, 0.5])
        self.assertEqual(result["bootstrap_draws_valid"] + result["bootstrap_draws_invalid"], 50)


if __name__ == "__main__":
    unittest.main()

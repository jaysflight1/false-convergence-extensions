import importlib.util
from pathlib import Path
import unittest

import numpy as np


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "analysis_code"
    / "run_grading_audit_sensitivity.py"
)
SPEC = importlib.util.spec_from_file_location("grading_sensitivity", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class GradingSensitivityTests(unittest.TestCase):
    def test_label_views_reverse_and_exclude_only_corrected_rows(self):
        audited = np.array([1, 0, 1, 0, 1], dtype=np.int64)
        corrected = np.array([True, False, False, False, True])

        views = MODULE.make_label_views(audited, corrected)

        np.testing.assert_array_equal(
            views["automatic"][0], np.array([0, 0, 1, 0, 0])
        )
        np.testing.assert_array_equal(views["audited"][0], audited)
        np.testing.assert_array_equal(
            views["exclude_disputed"][1],
            np.array([False, True, True, True, False]),
        )
        self.assertTrue(all(views[name][0] is not audited for name in views))

    def test_frozen_holdout_is_deterministic_and_group_safe(self):
        groups = np.array(["a", "a", "b", "c", "d", "e", "f"], dtype=object)
        train_one, test_one = MODULE.frozen_holdout(
            groups, seed=42, test_frac=0.3
        )
        train_two, test_two = MODULE.frozen_holdout(
            groups, seed=42, test_frac=0.3
        )

        np.testing.assert_array_equal(train_one, train_two)
        np.testing.assert_array_equal(test_one, test_two)
        self.assertFalse(np.any(train_one & test_one))
        self.assertTrue(np.all(train_one | test_one))
        self.assertEqual(test_one[0], test_one[1])

    def test_fit_evaluate_and_direction_cosine_on_separable_data(self):
        rng = np.random.default_rng(7)
        negative = rng.normal(loc=-1.0, scale=0.1, size=(20, 4))
        positive = rng.normal(loc=1.0, scale=0.1, size=(20, 4))
        x = np.vstack([negative, positive]).astype(np.float32)
        y = np.array([0] * 20 + [1] * 20)
        train = np.array([index % 2 == 0 for index in range(40)])
        test = ~train

        result, direction = MODULE.fit_evaluate(x, y, train, test)

        self.assertEqual(result["balanced_accuracy"], 1.0)
        self.assertEqual(result["auroc"], 1.0)
        self.assertGreater(result["train_tc_minus_fc_projection"], 0)
        self.assertLess(abs(MODULE.cosine(direction, direction) - 1.0), 1e-12)

    def test_nested_splits_keep_groups_out_of_outer_test_training(self):
        x = np.zeros((20, 2, 3), dtype=np.float32)
        groups = np.array(
            [f"group_{index}" for index in range(20)], dtype=object
        )

        splits = MODULE.build_nested_splits(x, groups, n_outer=5, n_inner=4)

        self.assertEqual(len(splits), 5)
        seen_test = []
        for split in splits:
            outer_train = set(split["outer_train"].tolist())
            outer_test = set(split["outer_test"].tolist())
            self.assertTrue(outer_train.isdisjoint(outer_test))
            seen_test.extend(outer_test)
            for inner_train, inner_valid in split["inner"]:
                self.assertTrue(set(inner_train).issubset(outer_train))
                self.assertTrue(set(inner_valid).issubset(outer_train))
                self.assertTrue(
                    set(inner_train).isdisjoint(set(inner_valid))
                )
        self.assertEqual(sorted(seen_test), list(range(20)))

    def test_nested_reproduction_uses_metric_specific_tolerances(self):
        reference = MODULE.NESTED_REFERENCES["Proposer"]
        audited = {
            "balanced_accuracy": reference["balanced_accuracy"] + 0.0025,
            "auroc": reference["auroc"] + 0.0001,
            "selected_layers": list(reference["selected_layers"]),
        }
        check = MODULE.nested_reproduction_check("Proposer", audited)
        self.assertTrue(check["passed"])

        wrong_layers = dict(audited)
        wrong_layers["selected_layers"] = [0, 1, 2, 3, 4]
        self.assertFalse(
            MODULE.nested_reproduction_check("Proposer", wrong_layers)[
                "passed"
            ]
        )

    def test_rebuttal_render_covers_requested_audit_quantities(self):
        def fixed_block():
            conditions = {}
            for name in MODULE.LABEL_VIEWS:
                conditions[name] = {
                    "train_tc": 10,
                    "train_fc": 20,
                    "test_tc": 5,
                    "test_fc": 10,
                    "balanced_accuracy": 0.6,
                    "auroc": 0.7,
                }
            comparison = {
                "delta_balanced_accuracy": 0.0,
                "delta_auroc": 0.0,
                "direction_cosine_to_audited": 0.99,
            }
            return {
                "conditions": conditions,
                "comparisons": {
                    "automatic_minus_audited": comparison,
                    "exclude_disputed_minus_audited": comparison,
                },
            }

        rendered = MODULE.render_rebuttal(
            {
                "fixed": {
                    "Proposer L32": fixed_block(),
                    "CBL/L47": fixed_block(),
                },
                "nested": {},
            }
        )

        for required in (
            "2,115/2,115",
            "184 TC / 1,252 FC / 624 TN / 55 FN",
            "2,109/2,115",
            "6/2,115",
            "human-human IAA",
            "Corrected (paper)",
            "Exclude six",
            "Audit scope limitation",
        ):
            self.assertIn(required, rendered)
        self.assertNotIn("Proposer, nested selection", rendered)

        compact = MODULE.render_compact_rebuttal(
            {
                "fixed": {
                    "Proposer L32": fixed_block(),
                    "CBL/L47": fixed_block(),
                },
                "nested": {},
            }
        )
        for required in (
            "2,115/2,115",
            "2,109/2,115",
            "6/2,115",
            "184 TC / 1,252 FC / 624 TN / 55 FN",
            "Corrected/paper",
            "Exclude six",
        ):
            self.assertIn(required, compact)


if __name__ == "__main__":
    unittest.main()

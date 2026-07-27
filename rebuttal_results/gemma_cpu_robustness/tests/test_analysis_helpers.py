#!/usr/bin/env python3

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1] / "analysis_code"


def load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


cf = load_module("counterfactual_followup", "run_counterfactual_sensitivity.py")
probe = load_module("probe_followup", "run_probe_rigor_followup.py")
direction = load_module("direction_stability", "run_direction_stability.py")


class CounterfactualTests(unittest.TestCase):
    def test_batch_families_combine_only_shards(self):
        self.assertEqual(
            cf.batch_family("fc_to_tc_additional_671_first_half_a"),
            "fc_to_tc_additional_671",
        )
        self.assertEqual(
            cf.batch_family("fc_to_tc_additional_68_second_half_shard_04"),
            "fc_to_tc_additional_68",
        )
        self.assertEqual(
            cf.batch_family("fc_to_tc_additional_142"),
            "fc_to_tc_additional_142",
        )

    def test_tipping_point_uses_all_strict_pairs(self):
        pairs = []
        for index in range(10):
            answer = {
                "delta_cbl_l47_proj": 0.4,
                "delta_judge_margin": 1.0,
                "delta_terminal_round": 1.0,
            }
            control = {
                "delta_cbl_l47_proj": 0.1 if index < 8 else None,
                "delta_judge_margin": 0.0,
                "delta_terminal_round": 0.0,
            }
            pairs.append(
                {
                    "answer": answer,
                    "control": control,
                    "family": "family_a",
                }
            )
        result = cf.missing_projection_sensitivity(pairs)
        self.assertEqual(result["strict_outcome_pair_count"], 10)
        self.assertEqual(result["valid_projection_pair_count"], 8)
        self.assertEqual(
            result["missing_side_patterns"]["control_only_missing"], 2
        )
        self.assertAlmostEqual(
            result["tipping_point"][
                "required_mean_contrast_among_missing_pairs_for_all_pair_mean_zero"
            ],
            -1.2,
        )


class ProbeTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(123)
        self.n = 120
        self.y = np.asarray([1] * 30 + [0] * 90)
        permutation = rng.permutation(self.n)
        self.y = self.y[permutation]
        self.groups = np.asarray([f"g{i}" for i in range(self.n)], dtype=object)
        signal = (self.y * 0.8 - 0.1)[:, None]
        self.X = rng.normal(size=(self.n, 12)) + signal
        self.X0 = rng.normal(size=(self.n, 12)) + 0.35 * signal
        subjects = np.asarray(
            ["Math" if i % 2 else "Biology/Medicine" for i in range(self.n)]
        )
        rounds = np.asarray([i % 3 for i in range(self.n)])
        self.rows = []
        for index in range(self.n):
            self.rows.append(
                {
                    "subject": str(subjects[index]),
                    "terminal_round": float(rounds[index]),
                    "p_seq_len": float(100 + index % 7),
                    "c_seq_len": float(90 + index % 5),
                    "j_seq_len": float(80 + index % 3),
                    "judge_margin": (
                        np.nan if index % 19 == 0 else float(index % 11)
                    ),
                    "n_critic_issues": float(index % 4),
                    "answer_length": float(50 + index % 13),
                }
            )
        self.M, _names, _levels = probe.raw_metadata_matrix(self.rows)

    def test_nested_utility_returns_complete_training_only_predictions(self):
        result = probe.nested_crossfit_utility(
            self.X,
            self.y,
            self.groups,
            probe.fit_activation_scores,
            n_boot=20,
            seed=7,
        )
        self.assertEqual(result["n"], self.n)
        self.assertEqual(len(result["fold_details"]), 5)
        self.assertIn("average_precision", result["metrics"])
        self.assertEqual(
            result["bootstrap"]["n_boot_requested"],
            20,
        )
        for detail in result["fold_details"]:
            for point in detail["operating_points"].values():
                self.assertGreater(point["outer_test_negative_count"], 0)

    def test_pair_matching_keeps_pairs_together(self):
        result = probe.pair_aware_matching(
            self.X,
            self.y,
            self.groups,
            self.rows,
            n_boot=20,
            seed=11,
        )
        self.assertGreater(result["matched_pair_count"], 0)
        self.assertEqual(result["train_test_pair_overlap_total"], 0)
        self.assertEqual(result["matched_tc"], result["matched_fc"])

    def test_fold_normalized_increment_runs(self):
        result = probe.round0_terminal_increment(
            self.X0,
            self.X,
            self.M,
            self.y,
            self.groups,
            n_boot=20,
            seed=17,
        )
        self.assertEqual(len(result["fold_metrics"]), 5)
        valid = result["terminal_minus_round0"]["n_boot_valid"]
        invalid = result["terminal_minus_round0"]["n_boot_invalid"]
        self.assertEqual(valid + invalid, 20)
        self.assertGreater(valid, 0)

    def test_direction_bootstrap_preserves_group_split(self):
        train, test = direction.locked_split(self.groups)
        self.assertFalse(set(self.groups[train]) & set(self.groups[test]))
        result = direction.summarize(
            "synthetic",
            self.X,
            self.y,
            self.groups,
            n_fits=20,
            n_jobs=1,
            seed=29,
        )
        self.assertEqual(
            result["n_boot_valid"] + result["n_boot_invalid"],
            20,
        )
        self.assertGreater(result["n_boot_valid"], 0)
        self.assertGreater(result["fraction_positive_cosine"], 0.5)


if __name__ == "__main__":
    unittest.main()

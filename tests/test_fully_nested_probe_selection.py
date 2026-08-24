from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src" / "probing"))

from fully_nested_probe_selection import (  # noqa: E402
    build_nested_splits,
    completed_permutation_indices,
    corrected_empirical_p,
    run_resumable_permutations,
    score_layer_across_outer_folds,
    select_candidate,
)


def synthetic_data(seed: int = 7):
    rng = np.random.default_rng(seed)
    n = 40
    groups = np.asarray([f"q{i:03d}" for i in range(n)])
    y = np.asarray([i % 2 for i in range(n)], dtype=int)
    x = rng.normal(size=(n, 2, 6)).astype(np.float32)
    x[:, 0, 0] += (2 * y - 1) * 2.0
    return x, y, groups


def test_groupkfold_separates_question_ids():
    _, y, groups = synthetic_data()
    splits = build_nested_splits(y, groups, n_outer=5, n_inner=4)
    for split in splits:
        assert set(groups[split["train_idx"]]).isdisjoint(groups[split["test_idx"]])
        outer_train = set(split["train_idx"].tolist())
        for inner_train, inner_validation in split["inner_splits"]:
            assert set(groups[inner_train]).isdisjoint(groups[inner_validation])
            assert set(inner_train.tolist()).issubset(outer_train)
            assert set(inner_validation.tolist()).issubset(outer_train)


def test_outer_test_values_cannot_influence_inner_selection_scores():
    x, y, groups = synthetic_data()
    split = build_nested_splits(
        y, groups, n_outer=5, n_inner=4, outer_fold_limit=1
    )
    original = score_layer_across_outer_folds(
        x, y, split, layer=0, c_value=0.01, max_iter=2000, seed=11
    )
    modified = x.copy()
    modified[split[0]["test_idx"]] = 1_000_000.0
    after_test_perturbation = score_layer_across_outer_folds(
        modified, y, split, layer=0, c_value=0.01, max_iter=2000, seed=11
    )
    assert original == after_test_perturbation


def test_selected_location_depends_only_on_inner_scores_and_fixed_ties():
    candidates = [
        {
            "anchor": "proposer",
            "layer": 4,
            "mean_balanced_accuracy": 0.70,
            "mean_auroc": 0.75,
            "outer_balanced_accuracy": 0.01,
        },
        {
            "anchor": "critic",
            "layer": 1,
            "mean_balanced_accuracy": 0.69,
            "mean_auroc": 0.99,
            "outer_balanced_accuracy": 1.00,
        },
    ]
    assert select_candidate(candidates)["anchor"] == "proposer"
    changed_outer_only = [dict(candidate) for candidate in candidates]
    changed_outer_only[0]["outer_balanced_accuracy"] = 1.00
    changed_outer_only[1]["outer_balanced_accuracy"] = 0.00
    assert select_candidate(changed_outer_only)["anchor"] == "proposer"

    tied = [
        {
            "anchor": "proposer",
            "layer": 8,
            "mean_balanced_accuracy": 0.70,
            "mean_auroc": 0.75,
        },
        {
            "anchor": "proposer",
            "layer": 3,
            "mean_balanced_accuracy": 0.70,
            "mean_auroc": 0.75,
        },
    ]
    assert select_candidate(tied)["layer"] == 3


def test_corrected_empirical_p_value_never_reports_zero():
    assert corrected_empirical_p(0.8, [0.1, 0.2, 0.3, 0.4]) == 0.2
    assert corrected_empirical_p(0.3, [0.3, 0.2, 0.4]) == 0.75


def test_interrupted_permutations_resume_without_duplication(tmp_path):
    checkpoint_dir = tmp_path / "checkpoints"
    calls: list[int] = []

    def compute(index: int):
        calls.append(index)
        return {"value": index}

    first = run_resumable_permutations(2, checkpoint_dir, compute)
    assert [item["permutation_index"] for item in first] == [0, 1]
    assert calls == [0, 1]

    calls.clear()
    resumed = run_resumable_permutations(4, checkpoint_dir, compute)
    assert [item["permutation_index"] for item in resumed] == [0, 1, 2, 3]
    assert calls == [2, 3]
    assert completed_permutation_indices(checkpoint_dir) == {0, 1, 2, 3}
    assert len(list(checkpoint_dir.glob("permutation_*.json"))) == 4
    assert json.loads((checkpoint_dir / "permutation_0000.json").read_text())[
        "value"
    ] == 0

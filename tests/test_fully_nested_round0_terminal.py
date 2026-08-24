from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "probing"))

from fully_nested_probe_selection import build_nested_splits  # noqa: E402
from fully_nested_round0_terminal import (  # noqa: E402
    evaluate_selected_layers,
    fold_metadata_matrices,
    paired_fold_bootstrap,
    select_layers,
)


def synthetic(seed: int = 17):
    rng = np.random.default_rng(seed)
    n = 100
    y = np.asarray([1] * 25 + [0] * 75)
    permutation = rng.permutation(n)
    y = y[permutation]
    groups = np.asarray([f"q{index:03d}" for index in range(n)])
    terminal = rng.normal(size=(n, 4, 12)).astype(np.float32)
    terminal[:, 2, 0] += (2 * y - 1) * 1.5
    round0 = rng.normal(size=(n, 12)).astype(np.float32)
    round0[:, 0] += (2 * y - 1) * 0.2
    return terminal, round0, y, groups


def test_outer_test_values_cannot_change_selected_layer():
    terminal, _round0, y, groups = synthetic()
    splits = build_nested_splits(y, groups, n_outer=5, n_inner=4)
    selected, tables = select_layers(
        terminal, y, splits, range(4), 0.01, 9, 1
    )
    changed = terminal.copy()
    changed[splits[0]["test_idx"]] = 1_000_000
    selected_changed, tables_changed = select_layers(
        changed, y, splits, range(4), 0.01, 9, 1
    )
    assert selected[0] == selected_changed[0]
    assert tables[0] == tables_changed[0]


def test_metadata_preprocessing_uses_train_subjects_only():
    rows = [
        {
            "subject": "train-a" if index < 5 else "test-only",
            "terminal_round": float(index % 2),
            "p_seq_len": 10.0,
            "c_seq_len": 11.0,
            "j_seq_len": 12.0,
            "judge_margin": np.nan if index == 0 else 1.0,
            "n_critic_issues": 0.0,
            "answer_length": 20.0,
        }
        for index in range(10)
    ]
    train, test, names, audit = fold_metadata_matrices(
        rows, np.arange(5), np.arange(5, 10)
    )
    assert train.shape[1] == test.shape[1] == len(names)
    assert "subject=test-only" not in names
    assert audit["unseen_test_subjects"] == 1
    assert np.isfinite(train).all()
    assert np.isfinite(test).all()


def test_paired_bootstrap_is_deterministic_and_positive():
    terminal, round0, y, _groups = synthetic()
    left = terminal[:, 2, 0]
    right = round0[:, 0]
    fold_ids = np.repeat(np.arange(5), 20)
    first = paired_fold_bootstrap(y, left, right, fold_ids, 100, 21)
    second = paired_fold_bootstrap(y, left, right, fold_ids, 100, 21)
    assert first == second
    assert first["estimate_macro_mean_fold_delta_auroc"] > 0
    assert first["n_boot_valid"] + first["n_boot_invalid"] == 100

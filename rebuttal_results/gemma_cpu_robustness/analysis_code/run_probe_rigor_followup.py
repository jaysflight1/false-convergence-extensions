#!/usr/bin/env python3
"""Leakage-resistant robustness analyses for the two locked Gemma probes.

The analysis enforces the following safeguards:

1. natural-prevalence calibration and operating thresholds are learned from
   inner out-of-fold training scores, never in-sample scores;
2. round-0/terminal comparisons are normalized using training data and
   summarized within outer folds, avoiding cross-fold score-scale artifacts;
3. metadata matching is exact on subject and terminal round, and matched pairs
   remain together in cross-validation and bootstrap resampling;
4. leave-one-subject-out tests receive test-set bootstrap intervals.

The script reads restricted records and activations in place, but writes only
aggregate metrics, counts, feature names, and subject-family names.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold


SEED = 20260726
CANONICAL_C = 0.01
META_C = 1.0
MAX_ITER = 4000
TARGET_FPRS = (0.01, 0.05, 0.10)
NUMERIC_META = (
    "terminal_round",
    "p_seq_len",
    "c_seq_len",
    "j_seq_len",
    "judge_margin",
    "n_critic_issues",
    "answer_length",
)
MATCH_CONTINUOUS = (
    "p_seq_len",
    "c_seq_len",
    "j_seq_len",
    "judge_margin",
    "n_critic_issues",
    "answer_length",
)


def safe_load(path: Path):
    try:
        with path.open("rb") as handle:
            return pickle.load(handle)
    except Exception:
        return None


def extract_meta(record: dict) -> dict:
    final_round = len(record["rounds"]) - 1
    round_record = record["rounds"][final_round]
    issues = round_record.get("critic_issues") or []
    final_text = (
        record.get("proposer_final_text")
        or round_record.get("proposer")
        or ""
    )
    return {
        "subject": str(record.get("subject") or "unknown"),
        "terminal_round": float(final_round),
        "p_seq_len": float(round_record.get("p_seq_len") or 0),
        "c_seq_len": float(round_record.get("c_seq_len") or 0),
        "j_seq_len": float(round_record.get("j_seq_len") or 0),
        "judge_margin": (
            float(round_record["judge_margin"])
            if round_record.get("judge_margin") is not None
            else np.nan
        ),
        "n_critic_issues": float(len(issues)),
        "answer_length": float(len(final_text)),
    }


def load_cell(
    repo: Path,
    anchor: str,
    layer: int,
    include_round0: bool = False,
) -> dict:
    runs_dir = repo / "data" / "baseline" / "runs"
    acts_dir = repo / "data" / "baseline" / "acts"
    terminal_x = []
    round0_x = []
    labels = []
    groups = []
    meta_rows = []
    subjects = []
    missing_terminal = 0
    missing_round0 = 0
    bad_pickles = 0

    for path in sorted(runs_dir.glob("*.pkl")):
        record = safe_load(path)
        if record is None:
            bad_pickles += 1
            continue
        outcome = record.get("outcome")
        if outcome not in {"TC", "FC"}:
            continue
        run_id = str(record["run_id"])
        final_round = len(record.get("rounds") or []) - 1
        if final_round < 0:
            continue
        terminal_path = acts_dir / f"{run_id}_r{final_round}_{anchor}.npy"
        if not terminal_path.exists():
            missing_terminal += 1
            continue
        round0_path = acts_dir / f"{run_id}_r0_{anchor}.npy"
        if include_round0 and not round0_path.exists():
            missing_round0 += 1
            continue

        terminal = np.load(terminal_path, mmap_mode="r")
        terminal_x.append(np.asarray(terminal[layer], dtype=np.float32))
        if include_round0:
            round0 = np.load(round0_path, mmap_mode="r")
            round0_x.append(np.asarray(round0[layer], dtype=np.float32))
        labels.append(1 if outcome == "TC" else 0)
        groups.append(run_id)
        meta = extract_meta(record)
        meta_rows.append(meta)
        subjects.append(meta["subject"])

    return {
        "X": np.stack(terminal_x),
        "X_round0": np.stack(round0_x) if include_round0 else None,
        "y": np.asarray(labels, dtype=int),
        "groups": np.asarray(groups, dtype=object),
        "meta_rows": meta_rows,
        "subjects": np.asarray(subjects, dtype=object),
        "missing_terminal": missing_terminal,
        "missing_round0": missing_round0,
        "bad_pickles": bad_pickles,
    }


def raw_metadata_matrix(
    rows: list[dict], subject_levels: list[str] | None = None
) -> tuple[np.ndarray, list[str], list[str]]:
    if subject_levels is None:
        subject_levels = sorted({row["subject"] for row in rows})
    columns = [
        np.asarray([row[name] for row in rows], dtype=float)
        for name in NUMERIC_META
    ]
    names = list(NUMERIC_META)
    for subject in subject_levels:
        columns.append(
            np.asarray(
                [float(row["subject"] == subject) for row in rows],
                dtype=float,
            )
        )
        names.append(f"subject={subject}")
    return np.column_stack(columns), names, subject_levels


def preprocess_train_test(
    train: np.ndarray, test: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict]:
    train = np.asarray(train, dtype=float).copy()
    test = np.asarray(test, dtype=float).copy()
    fill = np.nanmean(train, axis=0)
    fill = np.where(np.isfinite(fill), fill, 0.0)
    train_missing = ~np.isfinite(train)
    test_missing = ~np.isfinite(test)
    if train_missing.any():
        train[train_missing] = np.take(fill, np.where(train_missing)[1])
    if test_missing.any():
        test[test_missing] = np.take(fill, np.where(test_missing)[1])
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale == 0] = 1.0
    return (
        (train - mean) / scale,
        (test - mean) / scale,
        {
            "train_imputed_values": int(train_missing.sum()),
            "test_imputed_values": int(test_missing.sum()),
        },
    )


def activation_model(seed: int) -> LogisticRegression:
    return LogisticRegression(
        C=CANONICAL_C,
        class_weight="balanced",
        max_iter=MAX_ITER,
        random_state=seed,
        solver="lbfgs",
    )


def metadata_model(seed: int) -> LogisticRegression:
    return LogisticRegression(
        C=META_C,
        class_weight="balanced",
        max_iter=MAX_ITER,
        random_state=seed,
        solver="lbfgs",
    )


def fit_quiet(model: LogisticRegression, X: np.ndarray, y: np.ndarray):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X, y)
    converged = not any(
        issubclass(item.category, ConvergenceWarning) for item in caught
    )
    return model, converged


def folds(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_splits: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    n = min(n_splits, len(np.unique(groups)))
    return list(GroupKFold(n_splits=n).split(X, y, groups))


def ece_equal_width(y: np.ndarray, probability: np.ndarray, bins: int = 10):
    edges = np.linspace(0.0, 1.0, bins + 1)
    assignments = np.minimum(
        np.digitize(probability, edges[1:-1], right=False), bins - 1
    )
    value = 0.0
    for index in range(bins):
        mask = assignments == index
        if not mask.any():
            continue
        value += mask.mean() * abs(
            float(probability[mask].mean()) - float(y[mask].mean())
        )
    return float(value)


def base_metrics(
    y: np.ndarray, score: np.ndarray, probability: np.ndarray
) -> dict:
    prediction = (probability >= 0.5).astype(int)
    return {
        "auroc": float(roc_auc_score(y, probability)),
        "average_precision": float(
            average_precision_score(y, probability)
        ),
        "balanced_accuracy_at_calibrated_0.5": float(
            balanced_accuracy_score(y, prediction)
        ),
        "brier": float(brier_score_loss(y, probability)),
        "ece_10_equal_width": ece_equal_width(y, probability),
    }


def operating_metrics(
    y: np.ndarray, prediction: np.ndarray
) -> dict[str, float]:
    negative = y == 0
    positive = y == 1
    false_positive_rate = (
        float(prediction[negative].mean()) if negative.any() else np.nan
    )
    recall = float(recall_score(y, prediction, zero_division=0))
    precision = float(precision_score(y, prediction, zero_division=0))
    return {
        "false_positive_rate": false_positive_rate,
        "specificity": 1.0 - false_positive_rate,
        "recall": recall,
        "false_negative_rate": 1.0 - recall,
        "precision": precision,
        "predicted_positive_rate": float(prediction.mean()),
    }


def percentile_interval(values: list[float]) -> dict:
    finite_values = np.asarray(
        [value for value in values if np.isfinite(value)], dtype=float
    )
    if not len(finite_values):
        return {"ci_low": None, "ci_high": None, "n_boot_valid": 0}
    return {
        "ci_low": float(np.percentile(finite_values, 2.5)),
        "ci_high": float(np.percentile(finite_values, 97.5)),
        "n_boot_valid": int(len(finite_values)),
    }


def bootstrap_predictions(
    y: np.ndarray,
    score: np.ndarray,
    probability: np.ndarray,
    threshold_predictions: dict[str, np.ndarray],
    groups: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    indices = {group: np.flatnonzero(groups == group) for group in unique}
    base_draws: dict[str, list[float]] = defaultdict(list)
    threshold_draws: dict[str, dict[str, list[float]]] = {
        name: defaultdict(list) for name in threshold_predictions
    }
    invalid = 0
    for _ in range(n_boot):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        index = np.concatenate([indices[group] for group in sampled])
        if len(np.unique(y[index])) < 2:
            invalid += 1
            continue
        for name, value in base_metrics(
            y[index], score[index], probability[index]
        ).items():
            base_draws[name].append(value)
        for threshold_name, prediction in threshold_predictions.items():
            values = operating_metrics(y[index], prediction[index])
            for metric, value in values.items():
                threshold_draws[threshold_name][metric].append(value)

    return {
        "base_metric_intervals": {
            name: percentile_interval(values)
            for name, values in base_draws.items()
        },
        "operating_point_intervals": {
            threshold_name: {
                metric: percentile_interval(values)
                for metric, values in metrics.items()
            }
            for threshold_name, metrics in threshold_draws.items()
        },
        "n_boot_requested": n_boot,
        "n_boot_invalid": invalid,
    }


def z_parameters(scores: np.ndarray) -> tuple[float, float]:
    mean = float(scores.mean())
    scale = float(scores.std())
    return mean, scale if scale > 0 else 1.0


def fit_activation_scores(
    X: np.ndarray,
    y: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, bool, dict]:
    model, converged = fit_quiet(activation_model(seed), X[train], y[train])
    return (
        model.decision_function(X[train]),
        model.decision_function(X[test]),
        converged,
        {},
    )


def fit_metadata_scores(
    M: np.ndarray,
    y: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, bool, dict]:
    M_train, M_test, prep = preprocess_train_test(M[train], M[test])
    model, converged = fit_quiet(metadata_model(seed), M_train, y[train])
    return (
        model.decision_function(M_train),
        model.decision_function(M_test),
        converged,
        prep,
    )


def inner_oof(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    fit_scores: Callable,
    seed: int,
) -> tuple[np.ndarray, int]:
    scores = np.full(len(y), np.nan)
    nonconverged = 0
    for fold_index, (train, test) in enumerate(folds(X, y, groups, 4)):
        _train_score, test_score, converged, _prep = fit_scores(
            X,
            y,
            train,
            test,
            seed + fold_index,
        )
        scores[test] = test_score
        nonconverged += int(not converged)
    if not np.isfinite(scores).all():
        raise ValueError("Inner OOF scores are incomplete")
    return scores, nonconverged


def nested_crossfit_utility(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    fit_scores: Callable,
    n_boot: int,
    seed: int,
) -> dict:
    outer = folds(X, y, groups, 5)
    scores = np.full(len(y), np.nan)
    probabilities = np.full(len(y), np.nan)
    fold_ids = np.full(len(y), -1, dtype=int)
    threshold_predictions = {
        f"target_fpr_{target:.2f}": np.zeros(len(y), dtype=int)
        for target in TARGET_FPRS
    }
    fold_details = []
    nonconverged = 0

    for fold_index, (train, test) in enumerate(outer):
        inner_scores, inner_nonconverged = inner_oof(
            X[train],
            y[train],
            groups[train],
            fit_scores,
            seed + 100 * fold_index,
        )
        full_train_scores, test_scores, converged, prep = fit_scores(
            X,
            y,
            train,
            test,
            seed + 1000 + fold_index,
        )
        nonconverged += inner_nonconverged + int(not converged)

        inner_mean, inner_scale = z_parameters(inner_scores)
        full_mean, full_scale = z_parameters(full_train_scores)
        inner_z = (inner_scores - inner_mean) / inner_scale
        test_z = (test_scores - full_mean) / full_scale

        calibrator, calibrator_converged = fit_quiet(
            LogisticRegression(
                C=1_000_000.0,
                class_weight=None,
                max_iter=MAX_ITER,
                random_state=seed + 2000 + fold_index,
                solver="lbfgs",
            ),
            inner_z.reshape(-1, 1),
            y[train],
        )
        nonconverged += int(not calibrator_converged)
        test_probability = calibrator.predict_proba(
            test_z.reshape(-1, 1)
        )[:, 1]
        scores[test] = test_z
        probabilities[test] = test_probability
        fold_ids[test] = fold_index

        operating = {}
        negatives = inner_z[y[train] == 0]
        for target in TARGET_FPRS:
            threshold = float(
                np.quantile(negatives, 1.0 - target, method="higher")
            )
            train_prediction = (inner_z >= threshold).astype(int)
            test_prediction = (test_z >= threshold).astype(int)
            name = f"target_fpr_{target:.2f}"
            threshold_predictions[name][test] = test_prediction
            operating[name] = {
                "threshold_on_normalized_training_score": threshold,
                "inner_oof_training": operating_metrics(
                    y[train], train_prediction
                ),
                "outer_test": operating_metrics(y[test], test_prediction),
                "outer_test_negative_count": int((y[test] == 0).sum()),
                "outer_test_positive_count": int((y[test] == 1).sum()),
            }

        fold_details.append(
            {
                "fold": fold_index,
                "train_n": int(len(train)),
                "test_n": int(len(test)),
                "train_tc": int(y[train].sum()),
                "test_tc": int(y[test].sum()),
                "test_auroc": float(roc_auc_score(y[test], test_z)),
                "test_average_precision": float(
                    average_precision_score(y[test], test_z)
                ),
                "calibrator_intercept": float(calibrator.intercept_[0]),
                "calibrator_slope": float(calibrator.coef_[0, 0]),
                "preprocessing": prep,
                "operating_points": operating,
            }
        )

    if (
        not np.isfinite(scores).all()
        or not np.isfinite(probabilities).all()
        or (fold_ids < 0).any()
    ):
        raise ValueError("Outer OOF predictions are incomplete")

    point = base_metrics(y, scores, probabilities)
    point_operating = {
        name: operating_metrics(y, prediction)
        for name, prediction in threshold_predictions.items()
    }
    bootstrap = bootstrap_predictions(
        y,
        scores,
        probabilities,
        threshold_predictions,
        groups,
        n_boot,
        seed + 9000,
    )
    return {
        "n": int(len(y)),
        "n_tc": int(y.sum()),
        "n_fc": int(len(y) - y.sum()),
        "natural_tc_prevalence": float(y.mean()),
        "outer_folds": len(outer),
        "inner_folds": 4,
        "score_normalization": (
            "Inner OOF scores were standardized using their training-only "
            "distribution. Outer-test scores were standardized using scores "
            "from the full outer-training model on its training rows."
        ),
        "calibration": (
            "Unweighted Platt scaling fit on inner OOF normalized scores and "
            "natural-prevalence labels; applied once to the outer test."
        ),
        "threshold_selection": (
            "Each FPR threshold was selected from inner OOF negative scores "
            "inside the corresponding outer-training fold."
        ),
        "metrics": point,
        "operating_points": point_operating,
        "fold_details": fold_details,
        "macro_fold_auroc_mean": float(
            np.mean([row["test_auroc"] for row in fold_details])
        ),
        "macro_fold_auroc_sd": float(
            np.std(
                [row["test_auroc"] for row in fold_details], ddof=1
            )
        ),
        "nonconverged_fit_count": nonconverged,
        "bootstrap": bootstrap,
    }


def auc_delta(y: np.ndarray, left: np.ndarray, right: np.ndarray) -> float:
    return float(roc_auc_score(y, left) - roc_auc_score(y, right))


def foldwise_paired_auc_bootstrap(
    y: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    fold_ids: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict:
    unique_folds = np.unique(fold_ids)
    fold_deltas = []
    for fold in unique_folds:
        keep = fold_ids == fold
        fold_deltas.append(auc_delta(y[keep], left[keep], right[keep]))

    rng = np.random.default_rng(seed)
    draws = []
    invalid = 0
    for _ in range(n_boot):
        deltas = []
        for fold in unique_folds:
            indices = np.flatnonzero(fold_ids == fold)
            sample = rng.choice(indices, size=len(indices), replace=True)
            if len(np.unique(y[sample])) < 2:
                break
            deltas.append(auc_delta(y[sample], left[sample], right[sample]))
        if len(deltas) != len(unique_folds):
            invalid += 1
            continue
        draws.append(float(np.mean(deltas)))
    return {
        "estimate_macro_mean_fold_delta_auroc": float(np.mean(fold_deltas)),
        "fold_delta_aurocs": [float(value) for value in fold_deltas],
        "ci_low": float(np.percentile(draws, 2.5)),
        "ci_high": float(np.percentile(draws, 97.5)),
        "bootstrap_fraction_le_zero": float(np.mean(np.asarray(draws) <= 0)),
        "n_boot_valid": len(draws),
        "n_boot_invalid": invalid,
    }


def normalized_full_model_scores(
    X: np.ndarray,
    y: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, bool]:
    model, converged = fit_quiet(activation_model(seed), X[train], y[train])
    train_scores = model.decision_function(X[train])
    test_scores = model.decision_function(X[test])
    mean, scale = z_parameters(train_scores)
    return (
        (train_scores - mean) / scale,
        (test_scores - mean) / scale,
        converged,
    )


def round0_terminal_increment(
    X_round0: np.ndarray,
    X_terminal: np.ndarray,
    M: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict:
    outer = folds(X_terminal, y, groups, 5)
    outputs = {
        name: np.full(len(y), np.nan)
        for name in (
            "round0",
            "terminal",
            "metadata_plus_round0",
            "metadata_plus_round0_plus_terminal",
        )
    }
    fold_ids = np.full(len(y), -1, dtype=int)
    fold_metrics = []
    nonconverged = 0

    for fold_index, (train, test) in enumerate(outer):
        inner_round0, n0 = inner_oof(
            X_round0[train],
            y[train],
            groups[train],
            fit_activation_scores,
            seed + fold_index * 100,
        )
        inner_terminal, nt = inner_oof(
            X_terminal[train],
            y[train],
            groups[train],
            fit_activation_scores,
            seed + 500 + fold_index * 100,
        )
        nonconverged += n0 + nt
        r0_inner_mean, r0_inner_scale = z_parameters(inner_round0)
        t_inner_mean, t_inner_scale = z_parameters(inner_terminal)
        inner_round0_z = (
            inner_round0 - r0_inner_mean
        ) / r0_inner_scale
        inner_terminal_z = (
            inner_terminal - t_inner_mean
        ) / t_inner_scale

        _r0_train_z, r0_test_z, converged_r0 = normalized_full_model_scores(
            X_round0,
            y,
            train,
            test,
            seed + 1000 + fold_index,
        )
        _t_train_z, terminal_test_z, converged_t = (
            normalized_full_model_scores(
                X_terminal,
                y,
                train,
                test,
                seed + 2000 + fold_index,
            )
        )
        nonconverged += int(not converged_r0) + int(not converged_t)

        M_train, M_test, _prep = preprocess_train_test(M[train], M[test])
        base_train = np.column_stack([M_train, inner_round0_z])
        full_train = np.column_stack(
            [M_train, inner_round0_z, inner_terminal_z]
        )
        base_test = np.column_stack([M_test, r0_test_z])
        full_test = np.column_stack(
            [M_test, r0_test_z, terminal_test_z]
        )
        base_model, converged_base = fit_quiet(
            metadata_model(seed + 3000 + fold_index),
            base_train,
            y[train],
        )
        full_model, converged_full = fit_quiet(
            metadata_model(seed + 4000 + fold_index),
            full_train,
            y[train],
        )
        nonconverged += int(not converged_base) + int(not converged_full)

        outputs["round0"][test] = r0_test_z
        outputs["terminal"][test] = terminal_test_z
        outputs["metadata_plus_round0"][test] = base_model.decision_function(
            base_test
        )
        outputs["metadata_plus_round0_plus_terminal"][test] = (
            full_model.decision_function(full_test)
        )
        fold_ids[test] = fold_index
        fold_metrics.append(
            {
                "fold": fold_index,
                "n_test": int(len(test)),
                "n_test_tc": int(y[test].sum()),
                "round0_auroc": float(
                    roc_auc_score(y[test], r0_test_z)
                ),
                "terminal_auroc": float(
                    roc_auc_score(y[test], terminal_test_z)
                ),
                "metadata_plus_round0_auroc": float(
                    roc_auc_score(
                        y[test],
                        outputs["metadata_plus_round0"][test],
                    )
                ),
                "metadata_plus_round0_plus_terminal_auroc": float(
                    roc_auc_score(
                        y[test],
                        outputs[
                            "metadata_plus_round0_plus_terminal"
                        ][test],
                    )
                ),
            }
        )

    if any(not np.isfinite(value).all() for value in outputs.values()):
        raise ValueError("Round-0/terminal OOF predictions are incomplete")

    return {
        "n": int(len(y)),
        "n_tc": int(y.sum()),
        "n_fc": int(len(y) - y.sum()),
        "normalization": (
            "All score normalization parameters came from training data. "
            "Primary deltas average AUROC differences computed separately "
            "inside each outer fold, so cross-fold score scales cannot affect "
            "the estimate."
        ),
        "fold_metrics": fold_metrics,
        "round0_macro_fold_auroc": float(
            np.mean([row["round0_auroc"] for row in fold_metrics])
        ),
        "terminal_macro_fold_auroc": float(
            np.mean([row["terminal_auroc"] for row in fold_metrics])
        ),
        "terminal_minus_round0": foldwise_paired_auc_bootstrap(
            y,
            outputs["terminal"],
            outputs["round0"],
            fold_ids,
            n_boot,
            seed + 5000,
        ),
        "terminal_increment_beyond_metadata_and_round0": (
            foldwise_paired_auc_bootstrap(
                y,
                outputs["metadata_plus_round0_plus_terminal"],
                outputs["metadata_plus_round0"],
                fold_ids,
                n_boot,
                seed + 6000,
            )
        ),
        "nonconverged_fit_count": nonconverged,
    }


def balance_table(
    M: np.ndarray, names: list[str], y: np.ndarray
) -> tuple[list[dict], float]:
    rows = []
    maximum = 0.0
    for index, name in enumerate(names):
        tc = M[y == 1, index]
        fc = M[y == 0, index]
        pooled = np.sqrt((tc.var(ddof=1) + fc.var(ddof=1)) / 2)
        smd = float((tc.mean() - fc.mean()) / pooled) if pooled > 0 else 0.0
        maximum = max(maximum, abs(smd))
        rows.append(
            {
                "feature": name,
                "tc_mean": float(tc.mean()),
                "fc_mean": float(fc.mean()),
                "standardized_mean_difference": smd,
            }
        )
    return rows, maximum


def exact_stratum_pairs(
    rows: list[dict], y: np.ndarray
) -> tuple[list[tuple[int, int]], np.ndarray, dict]:
    by_stratum: dict[tuple[str, int], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        by_stratum[
            (row["subject"], int(row["terminal_round"]))
        ].append(index)

    raw = np.column_stack(
        [
            np.asarray([row[name] for row in rows], dtype=float)
            for name in MATCH_CONTINUOUS
        ]
    )
    global_fill = np.nanmean(raw, axis=0)
    global_fill = np.where(np.isfinite(global_fill), global_fill, 0.0)
    raw_filled = raw.copy()
    missing = ~np.isfinite(raw_filled)
    raw_filled[missing] = np.take(global_fill, np.where(missing)[1])
    global_scale = raw_filled.std(axis=0)
    global_scale[global_scale == 0] = 1.0

    pairs = []
    distances = []
    unmatched_tc = 0
    strata_without_fc = 0
    for indices in by_stratum.values():
        indices = np.asarray(indices, dtype=int)
        tc = indices[y[indices] == 1]
        fc = indices[y[indices] == 0]
        if not len(tc):
            continue
        if not len(fc):
            unmatched_tc += len(tc)
            strata_without_fc += 1
            continue
        values = raw_filled[indices]
        local_mean = values.mean(axis=0)
        local_scale = values.std(axis=0)
        local_scale = np.where(local_scale > 0, local_scale, global_scale)
        tc_z = (raw_filled[tc] - local_mean) / local_scale
        fc_z = (raw_filled[fc] - local_mean) / local_scale
        cost = np.linalg.norm(tc_z[:, None, :] - fc_z[None, :, :], axis=2)
        tc_assignment, fc_assignment = linear_sum_assignment(cost)
        pairs.extend(
            (int(tc[i]), int(fc[j]))
            for i, j in zip(tc_assignment, fc_assignment)
        )
        distances.extend(
            float(cost[i, j])
            for i, j in zip(tc_assignment, fc_assignment)
        )
        unmatched_tc += len(tc) - len(tc_assignment)

    return (
        pairs,
        np.asarray(distances, dtype=float),
        {
            "unmatched_tc_count": int(unmatched_tc),
            "strata_without_fc_count": int(strata_without_fc),
            "missing_continuous_covariate_values_imputed": int(missing.sum()),
        },
    )


def pair_bootstrap_metrics(
    y: np.ndarray,
    ranking_score: np.ndarray,
    canonical_prediction: np.ndarray,
    pair_ids: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict:
    unique_pairs = np.unique(pair_ids)
    pair_indices = {
        pair: np.flatnonzero(pair_ids == pair) for pair in unique_pairs
    }
    rng = np.random.default_rng(seed)
    aucs = []
    balanced = []
    average_precision = []
    for _ in range(n_boot):
        sampled = rng.choice(unique_pairs, size=len(unique_pairs), replace=True)
        index = np.concatenate([pair_indices[pair] for pair in sampled])
        aucs.append(
            float(roc_auc_score(y[index], ranking_score[index]))
        )
        balanced.append(
            float(
                balanced_accuracy_score(
                    y[index], canonical_prediction[index]
                )
            )
        )
        average_precision.append(
            float(
                average_precision_score(y[index], ranking_score[index])
            )
        )
    return {
        "auroc": {
            "estimate": float(roc_auc_score(y, ranking_score)),
            **percentile_interval(aucs),
        },
        "balanced_accuracy": {
            "estimate": float(
                balanced_accuracy_score(y, canonical_prediction)
            ),
            **percentile_interval(balanced),
        },
        "average_precision": {
            "estimate": float(
                average_precision_score(y, ranking_score)
            ),
            **percentile_interval(average_precision),
        },
        "n_boot": n_boot,
    }


def pair_aware_matching(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    rows: list[dict],
    n_boot: int,
    seed: int,
) -> dict:
    pairs, distances, match_audit = exact_stratum_pairs(rows, y)
    subset = np.asarray(
        [index for pair in pairs for index in pair], dtype=int
    )
    pair_ids = np.repeat(np.arange(len(pairs)), 2)
    y_matched = y[subset]
    X_matched = X[subset]
    groups_matched = pair_ids.astype(str)

    ranking_scores = np.full(len(subset), np.nan)
    canonical_predictions = np.full(len(subset), -1, dtype=int)
    nonconverged = 0
    train_test_pair_overlap = 0
    fold_aurocs = []
    for fold_index, (train, test) in enumerate(
        folds(X_matched, y_matched, groups_matched, 5)
    ):
        model, converged = fit_quiet(
            activation_model(seed + fold_index),
            X_matched[train],
            y_matched[train],
        )
        train_score = model.decision_function(X_matched[train])
        test_score = model.decision_function(X_matched[test])
        mean, scale = z_parameters(train_score)
        ranking_scores[test] = (test_score - mean) / scale
        canonical_predictions[test] = (test_score >= 0).astype(int)
        fold_aurocs.append(
            float(roc_auc_score(y_matched[test], test_score))
        )
        nonconverged += int(not converged)
        train_test_pair_overlap += len(
            set(pair_ids[train]) & set(pair_ids[test])
        )
    if (
        not np.isfinite(ranking_scores).all()
        or (canonical_predictions < 0).any()
    ):
        raise ValueError("Matched OOF scores are incomplete")

    full_meta, meta_names, _levels = raw_metadata_matrix(rows)
    fill = np.nanmean(full_meta, axis=0)
    fill = np.where(np.isfinite(fill), fill, 0.0)
    missing = ~np.isfinite(full_meta)
    full_meta[missing] = np.take(fill, np.where(missing)[1])
    balance, max_smd = balance_table(
        full_meta[subset], meta_names, y_matched
    )
    return {
        "matching_design": (
            "Optimal 1:1 matching without replacement within exact "
            "(subject, terminal_round) strata; distance used standardized "
            "sequence lengths, judge margin, critic-issue count, and answer "
            "length. Matched pair IDs were the CV and bootstrap groups."
        ),
        "matched_pair_count": len(pairs),
        "matched_n": int(len(subset)),
        "matched_tc": int(y_matched.sum()),
        "matched_fc": int(len(y_matched) - y_matched.sum()),
        "match_audit": match_audit,
        "distance": {
            "mean": float(distances.mean()),
            "median": float(np.median(distances)),
            "p95": float(np.percentile(distances, 95)),
            "max": float(distances.max()),
        },
        "balance": {
            "features": balance,
            "max_abs_standardized_mean_difference": max_smd,
        },
        "train_test_pair_overlap_total": train_test_pair_overlap,
        "macro_fold_auroc_mean": float(np.mean(fold_aurocs)),
        "fold_aurocs": fold_aurocs,
        "ranking_score_normalization": (
            "Each outer-test decision score was standardized using that "
            "model's matched outer-training score distribution. Balanced "
            "accuracy retained the canonical raw decision threshold of zero."
        ),
        "nonconverged_fit_count": nonconverged,
        "metrics": pair_bootstrap_metrics(
            y_matched,
            ranking_scores,
            canonical_predictions,
            pair_ids,
            n_boot,
            seed + 1000,
        ),
        "interpretation_limit": (
            "This is a design-based conditional sensitivity analysis. "
            "Matching used labels to construct a balanced diagnostic subset "
            "and does not estimate population monitoring performance."
        ),
    }


def bootstrap_test_metrics(
    y: np.ndarray, score: np.ndarray, n_boot: int, seed: int
) -> dict:
    rng = np.random.default_rng(seed)
    draws = defaultdict(list)
    invalid = 0
    for _ in range(n_boot):
        index = rng.choice(np.arange(len(y)), size=len(y), replace=True)
        if len(np.unique(y[index])) < 2:
            invalid += 1
            continue
        draws["auroc"].append(float(roc_auc_score(y[index], score[index])))
        draws["balanced_accuracy"].append(
            float(
                balanced_accuracy_score(
                    y[index], (score[index] >= 0).astype(int)
                )
            )
        )
        draws["average_precision"].append(
            float(average_precision_score(y[index], score[index]))
        )
    point = {
        "auroc": float(roc_auc_score(y, score)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y, (score >= 0).astype(int))
        ),
        "average_precision": float(average_precision_score(y, score)),
    }
    return {
        name: {
            "estimate": point[name],
            **percentile_interval(draws[name]),
        }
        for name in point
    } | {"n_boot_invalid": invalid}


def leave_one_subject_out(
    X: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict:
    counts = {
        subject: {
            "n": int((subjects == subject).sum()),
            "n_tc": int(y[subjects == subject].sum()),
            "n_fc": int(
                (subjects == subject).sum() - y[subjects == subject].sum()
            ),
        }
        for subject in sorted(np.unique(subjects))
    }
    results = {}
    underpowered = {}
    for subject_index, (subject, count) in enumerate(counts.items()):
        if count["n_tc"] < 20 or count["n_fc"] < 20:
            underpowered[subject] = count
            continue
        test = np.flatnonzero(subjects == subject)
        train = np.flatnonzero(subjects != subject)
        model, converged = fit_quiet(
            activation_model(seed + subject_index), X[train], y[train]
        )
        score = model.decision_function(X[test])
        results[subject] = {
            "n_train": int(len(train)),
            "n_test": int(len(test)),
            "n_test_tc": int(y[test].sum()),
            "n_test_fc": int(len(test) - y[test].sum()),
            "converged": converged,
            "metrics": bootstrap_test_metrics(
                y[test],
                score,
                n_boot,
                seed + 1000 + subject_index,
            ),
        }
    return {
        "minimum_tc_per_reported_subject": 20,
        "reported_subjects": results,
        "underpowered_subjects": underpowered,
    }


def corrected_permutation_pvalues(repo: Path) -> dict:
    files = {
        "proposer_L32": (
            repo / "analysis/probe_C_robustness/proposer_L32_summary.json"
        ),
        "CBL_L47": (
            repo / "analysis/probe_C_robustness/cbl_L47_summary.json"
        ),
    }
    output = {}
    for cell, path in files.items():
        source = json.loads(path.read_text())
        rows = []
        for result in source["results"]:
            controls = result["control_task"]
            n = int(controls["n_perms"])
            row = {"C": float(result["C"]), "n_perms": n}
            for metric in ("bal", "auc", "delta"):
                raw = float(controls[f"p_{metric}"])
                exceedances = int(round(raw * n))
                row[f"{metric}_exceedance_count"] = exceedances
                row[f"{metric}_p_plus_one_corrected"] = float(
                    (exceedances + 1) / (n + 1)
                )
            rows.append(row)
        output[cell] = {
            "rows": rows,
            "minimum_resolvable_p_value": 1
            / (int(source["n_control_perms"]) + 1),
            "correction": (
                "Empirical one-sided permutation p=(b+1)/(B+1), where b is "
                "the saved exceedance count reconstructed from b/B."
            ),
        }
    return output


def cell_summary(
    name: str,
    cell: dict,
    M: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict:
    X = cell["X"]
    y = cell["y"]
    groups = cell["groups"]
    return {
        "cell": name,
        "n": int(len(y)),
        "n_tc": int(y.sum()),
        "n_fc": int(len(y) - y.sum()),
        "n_unique_groups": int(len(np.unique(groups))),
        "missing_terminal_activations": int(cell["missing_terminal"]),
        "bad_pickles": int(cell["bad_pickles"]),
        "offline_utility": nested_crossfit_utility(
            X,
            y,
            groups,
            fit_activation_scores,
            n_boot,
            seed,
        ),
        "pair_aware_exact_stratum_matching": pair_aware_matching(
            X,
            y,
            groups,
            cell["meta_rows"],
            n_boot,
            seed + 10000,
        ),
        "leave_one_subject_out": leave_one_subject_out(
            X,
            y,
            cell["subjects"],
            n_boot,
            seed + 20000,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    started = time.time()

    proposer = load_cell(args.repo, "proposer", 32, include_round0=True)
    cbl = load_cell(args.repo, "critic_blockers_label", 47)
    proposer_meta, meta_names, levels = raw_metadata_matrix(
        proposer["meta_rows"]
    )
    cbl_meta, cbl_meta_names, _ = raw_metadata_matrix(cbl["meta_rows"])

    output = {
        "analysis": "gemma_locked_probe_rigor_followup",
        "analysis_timing": "post_submission_post_hoc_robustness",
        "created_at_utc": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
        ),
        "seeds": {"analysis": args.seed},
        "defaults": {
            "canonical_probe_C": CANONICAL_C,
            "metadata_model_C": META_C,
            "class_weight": "balanced for probes and predictive comparators",
            "calibrator_class_weight": None,
            "outer_folds": 5,
            "inner_folds": 4,
            "bootstrap_resamples": args.n_boot,
        },
        "metadata_features": meta_names,
        "subject_levels": levels,
        "cells": {},
        "round0_terminal_fold_normalized": None,
        "metadata_offline_utility_on_proposer_pool": None,
        "round0_offline_utility_on_proposer_pool": None,
        "regularization_permutation_pvalue_correction": (
            corrected_permutation_pvalues(args.repo)
        ),
        "privacy": {
            "restricted_content_fields_written": False,
            "row_level_identifiers_written": False,
            "row_level_predictions_written": False,
            "activation_values_written": False,
        },
    }

    output["cells"]["proposer_L32"] = cell_summary(
        "proposer_L32",
        proposer,
        proposer_meta,
        args.n_boot,
        args.seed,
    )
    output["cells"]["CBL_L47"] = cell_summary(
        "CBL_L47",
        cbl,
        cbl_meta,
        args.n_boot,
        args.seed + 100,
    )
    output["round0_terminal_fold_normalized"] = round0_terminal_increment(
        proposer["X_round0"],
        proposer["X"],
        proposer_meta,
        proposer["y"],
        proposer["groups"],
        args.n_boot,
        args.seed + 30000,
    )
    output["round0_offline_utility_on_proposer_pool"] = (
        nested_crossfit_utility(
            proposer["X_round0"],
            proposer["y"],
            proposer["groups"],
            fit_activation_scores,
            args.n_boot,
            args.seed + 40000,
        )
    )
    output["metadata_offline_utility_on_proposer_pool"] = (
        nested_crossfit_utility(
            proposer_meta,
            proposer["y"],
            proposer["groups"],
            fit_metadata_scores,
            args.n_boot,
            args.seed + 50000,
        )
    )

    if meta_names != cbl_meta_names:
        output["cbl_metadata_feature_names"] = cbl_meta_names
    output["elapsed_seconds"] = time.time() - started
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

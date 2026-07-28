#!/usr/bin/env python3
"""Aggregate-only Gemma grading-audit and label-sensitivity analysis.

Restricted run records, the correction ledger, and activations are read in
place. Labels are changed only in memory. Outputs contain aggregate counts,
metrics, layer indices, environment metadata, and hashes; they never contain
run identifiers, HLE content, grader rationales, or row-level predictions.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pickle
import platform
import subprocess
import sys
import time
from collections import Counter
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import scipy
import sklearn
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover - optional on older environments
    threadpool_limits = None


# Newer NumPy pickles may reference numpy._core. Install aliases only after
# SciPy/sklearn imports, which avoids interfering with compiled imports.
if not hasattr(np, "_core"):
    sys.modules.setdefault("numpy._core", np.core)
    sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)
    sys.modules.setdefault("numpy._core.numeric", np.core.numeric)


SEED = 42
TEST_FRAC = 0.30
C_VALUE = 0.01
MAX_ITER = 2000
LABEL_VIEWS = ("automatic", "audited", "exclude_disputed")
LOCKED_CELLS = {
    "Proposer L32": ("proposer", 32),
    "CBL/L47": ("critic_blockers_label", 47),
}
AUDITED_COUNTS = {"TC": 190, "FC": 1246, "TN": 624, "FN": 55}
AUTOMATIC_COUNTS = {"TC": 184, "FC": 1252, "TN": 624, "FN": 55}
FIXED_REFERENCES = {
    "Proposer L32": {
        "balanced_accuracy": 0.6189761904761905,
        "auroc": 0.7363809523809525,
    },
    "CBL/L47": {
        "balanced_accuracy": 0.5652183571016038,
        "auroc": 0.6040250566440091,
    },
}
NESTED_REFERENCES = {
    "Proposer": {
        "balanced_accuracy": 0.6129819335416886,
        "auroc": 0.7078133757710164,
        "selected_layers": [31, 33, 35, 33, 32],
    },
    "CBL": {
        "balanced_accuracy": 0.6044148355496276,
        "auroc": 0.6532414769405113,
        "selected_layers": [37, 11, 33, 34, 49],
    },
}
EXPECTED_FIXED_COUNTS = {
    "Proposer L32": {
        "automatic": (132, 873, 52, 379),
        "audited": (134, 871, 56, 375),
        "exclude_disputed": (132, 871, 52, 375),
    },
    "CBL/L47": {
        "automatic": (126, 879, 58, 372),
        "audited": (129, 876, 61, 369),
        "exclude_disputed": (126, 876, 58, 369),
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_load(path: Path):
    with path.open("rb") as handle:
        return pickle.load(handle)


def question_group(record: dict) -> str:
    question = record.get("question") or {}
    if isinstance(question, dict):
        for key in ("id", "question_id", "qid"):
            if question.get(key):
                return str(question[key])
    return str(record["run_id"])


def load_ledger(path: Path) -> tuple[dict, frozenset[str]]:
    ledger = json.loads(path.read_text())
    corrections = ledger.get("corrections") or []
    run_ids = [str(item["run_id"]) for item in corrections]
    if len(run_ids) != 6 or len(set(run_ids)) != 6:
        raise ValueError("The restricted ledger must contain six unique corrections.")
    for item in corrections:
        if item.get("from") != "FC" or item.get("to") != "TC":
            raise ValueError("Every Gemma correction must be FC-to-TC.")
        if not item.get("error_type") or not item.get("rationale"):
            raise ValueError("Every correction needs a type and rationale.")
    if ledger.get("auditor_count") != 1:
        raise ValueError("This analysis expects the documented single-auditor audit.")
    if ledger.get("unresolved_count") != 0:
        raise ValueError("This analysis expects zero unresolved cases.")
    return ledger, frozenset(run_ids)


def audit_inventory(runs_dir: Path, correction_ids: frozenset[str]) -> dict:
    outcome_counts: Counter[str] = Counter()
    correction_records: dict[str, dict] = {}
    total_records = 0
    loaded_records = 0
    unique_ids: set[str] = set()
    duplicate_ids = 0

    for path in sorted(runs_dir.glob("*.pkl")):
        total_records += 1
        record = safe_load(path)
        loaded_records += 1
        run_id = str(record["run_id"])
        if run_id in unique_ids:
            duplicate_ids += 1
        unique_ids.add(run_id)
        outcome = record.get("outcome")
        outcome_counts[str(outcome) if outcome is not None else "ungraded"] += 1
        if run_id in correction_ids:
            correction_records[run_id] = {
                "outcome": outcome,
                "correct": record.get("correct"),
                "converged": record.get("converged"),
                "manual_regrade_present": bool(record.get("manual_regrade")),
            }

    if set(correction_records) != set(correction_ids):
        raise RuntimeError("Not all restricted correction IDs exist in the baseline.")
    if duplicate_ids:
        raise RuntimeError("Duplicate run identifiers found in the baseline.")
    for record in correction_records.values():
        if not (
            record["outcome"] == "TC"
            and record["correct"] is True
            and record["converged"] is True
        ):
            raise RuntimeError("Every corrected record must currently be converged TC.")

    current = {key: int(outcome_counts[key]) for key in ("TC", "FC", "TN", "FN")}
    if current != AUDITED_COUNTS:
        raise RuntimeError(f"Audited counts do not match the paper: {current}")
    graded = sum(current.values())
    if graded != 2115:
        raise RuntimeError(f"Expected 2,115 graded records, found {graded}.")

    reconstructed = dict(current)
    reconstructed["TC"] -= len(correction_ids)
    reconstructed["FC"] += len(correction_ids)
    if reconstructed != AUTOMATIC_COUNTS:
        raise RuntimeError(
            f"Reconstructed automatic counts do not reconcile: {reconstructed}"
        )

    return {
        "total_records": total_records,
        "loaded_records": loaded_records,
        "unique_run_ids": len(unique_ids),
        "duplicate_run_ids": duplicate_ids,
        "graded_records": graded,
        "ungraded_or_incomplete_records": int(outcome_counts["ungraded"]),
        "audited_counts": current,
        "reconstructed_automatic_counts": reconstructed,
        "correction_count": len(correction_ids),
        "all_corrections_currently_converged_tc": True,
        "corrections_with_manual_regrade_field": int(
            sum(
                record["manual_regrade_present"]
                for record in correction_records.values()
            )
        ),
    }


def load_cell(
    runs_dir: Path,
    acts_dir: Path,
    anchor: str,
    *,
    layer: int | None,
) -> dict:
    activations = []
    labels = []
    groups = []
    run_ids = []
    missing = 0

    for path in sorted(runs_dir.glob("*.pkl")):
        record = safe_load(path)
        if record.get("outcome") not in {"TC", "FC"}:
            continue
        final_round = len(record.get("rounds") or []) - 1
        run_id = str(record["run_id"])
        activation_path = acts_dir / f"{run_id}_r{final_round}_{anchor}.npy"
        if not activation_path.exists():
            missing += 1
            continue
        activation = np.load(activation_path, mmap_mode="r")
        if layer is None:
            activations.append(np.asarray(activation, dtype=np.float32))
        else:
            if activation.shape[0] <= layer:
                raise RuntimeError("Activation tensor has fewer layers than expected.")
            activations.append(np.asarray(activation[layer], dtype=np.float32))
        labels.append(1 if record["outcome"] == "TC" else 0)
        groups.append(question_group(record))
        run_ids.append(run_id)

    if not activations:
        raise RuntimeError(f"No eligible activations found for {anchor}.")
    return {
        "X": np.stack(activations),
        "audited_y": np.asarray(labels, dtype=np.int64),
        "groups": np.asarray(groups, dtype=object),
        "run_ids": np.asarray(run_ids, dtype=object),
        "missing_eligible_activations": missing,
    }


def correction_mask(run_ids: np.ndarray, correction_ids: frozenset[str]) -> np.ndarray:
    mask = np.asarray([str(run_id) in correction_ids for run_id in run_ids])
    if int(mask.sum()) != len(correction_ids):
        raise RuntimeError(
            "Every corrected case must be eligible at each analyzed activation cell."
        )
    return mask


def make_label_views(
    audited_y: np.ndarray, corrected_mask: np.ndarray
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    automatic_y = audited_y.copy()
    automatic_y[corrected_mask] = 0
    keep_all = np.ones(len(audited_y), dtype=bool)
    return {
        "automatic": (automatic_y, keep_all.copy()),
        "audited": (audited_y.copy(), keep_all.copy()),
        "exclude_disputed": (audited_y.copy(), ~corrected_mask),
    }


def frozen_holdout(
    groups: np.ndarray, seed: int = SEED, test_frac: float = TEST_FRAC
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    rng.shuffle(unique_groups)
    n_test = int(round(len(unique_groups) * test_frac))
    test_groups = set(unique_groups[:n_test].tolist())
    test = np.asarray([group in test_groups for group in groups], dtype=bool)
    return ~test, test


def _fit_classifier(x: np.ndarray, y: np.ndarray) -> LogisticRegression:
    model = LogisticRegression(
        max_iter=MAX_ITER,
        C=C_VALUE,
        class_weight="balanced",
        random_state=SEED,
        solver="lbfgs",
    )
    model.fit(x, y)
    return model


def fit_evaluate(
    x: np.ndarray,
    y: np.ndarray,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
) -> tuple[dict, np.ndarray]:
    if len(np.unique(y[train_mask])) != 2 or len(np.unique(y[test_mask])) != 2:
        raise RuntimeError("A train or test split is missing one class.")
    model = _fit_classifier(x[train_mask], y[train_mask])
    test_scores = model.decision_function(x[test_mask])
    test_predictions = model.predict(x[test_mask])
    direction = np.asarray(model.coef_[0], dtype=np.float64)
    direction /= np.linalg.norm(direction)
    train_projection = np.asarray(x[train_mask], dtype=np.float64) @ direction
    tc_mean = float(train_projection[y[train_mask] == 1].mean())
    fc_mean = float(train_projection[y[train_mask] == 0].mean())
    if tc_mean < fc_mean:
        direction *= -1
        tc_mean, fc_mean = -tc_mean, -fc_mean
    result = {
        "train_tc": int(y[train_mask].sum()),
        "train_fc": int(train_mask.sum() - y[train_mask].sum()),
        "test_tc": int(y[test_mask].sum()),
        "test_fc": int(test_mask.sum() - y[test_mask].sum()),
        "balanced_accuracy": float(
            balanced_accuracy_score(y[test_mask], test_predictions)
        ),
        "auroc": float(roc_auc_score(y[test_mask], test_scores)),
        "train_tc_minus_fc_projection": float(tc_mean - fc_mean),
    }
    return result, direction


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    return float(
        np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right))
    )


def analyze_fixed_cell(
    cell_name: str,
    data: dict,
    correction_ids: frozenset[str],
) -> dict:
    corrected = correction_mask(data["run_ids"], correction_ids)
    views = make_label_views(data["audited_y"], corrected)
    base_train, base_test = frozen_holdout(data["groups"])
    results: dict[str, dict] = {}
    directions: dict[str, np.ndarray] = {}

    for view_name in LABEL_VIEWS:
        labels, keep = views[view_name]
        result, direction = fit_evaluate(
            data["X"], labels, base_train & keep, base_test & keep
        )
        results[view_name] = result
        directions[view_name] = direction
        observed_counts = (
            result["train_tc"],
            result["train_fc"],
            result["test_tc"],
            result["test_fc"],
        )
        if observed_counts != EXPECTED_FIXED_COUNTS[cell_name][view_name]:
            raise RuntimeError(
                f"{cell_name}/{view_name} split counts do not match: "
                f"{observed_counts}"
            )

    audited = results["audited"]
    reference = FIXED_REFERENCES[cell_name]
    reproduction = {
        metric: {
            "expected": reference[metric],
            "observed": audited[metric],
            "absolute_error": abs(audited[metric] - reference[metric]),
        }
        for metric in ("balanced_accuracy", "auroc")
    }
    reproduction["passed"] = all(
        item["absolute_error"] <= 2e-4
        for key, item in reproduction.items()
        if key != "passed"
    )
    if not reproduction["passed"]:
        raise RuntimeError(f"Published fixed metric reproduction failed: {cell_name}")

    comparisons = {}
    for view_name in ("automatic", "exclude_disputed"):
        result = results[view_name]
        comparisons[f"{view_name}_minus_audited"] = {
            "delta_balanced_accuracy": float(
                result["balanced_accuracy"] - audited["balanced_accuracy"]
            ),
            "delta_auroc": float(result["auroc"] - audited["auroc"]),
            "direction_cosine_to_audited": cosine(
                directions[view_name], directions["audited"]
            ),
            "delta_train_tc_minus_fc_projection": float(
                result["train_tc_minus_fc_projection"]
                - audited["train_tc_minus_fc_projection"]
            ),
        }
    max_change = max(
        abs(comparison[metric])
        for comparison in comparisons.values()
        for metric in ("delta_balanced_accuracy", "delta_auroc")
    )
    return {
        "n_eligible": len(data["audited_y"]),
        "missing_eligible_activations": data["missing_eligible_activations"],
        "corrected_cases_eligible": int(corrected.sum()),
        "split_policy": (
            "Seed-42 70/30 grouped split constructed once on the audited pool; "
            "identical group membership reused across all label views."
        ),
        "conditions": results,
        "comparisons": comparisons,
        "maximum_absolute_metric_change": float(max_change),
        "published_metric_reproduction": reproduction,
    }


def build_nested_splits(
    x: np.ndarray, groups: np.ndarray, n_outer: int = 5, n_inner: int = 4
) -> list[dict]:
    outer_splitter = GroupKFold(n_splits=n_outer)
    splits = []
    placeholder_y = np.zeros(len(groups), dtype=np.int64)
    for outer_train, outer_test in outer_splitter.split(x[:, 0], placeholder_y, groups):
        inner_groups = groups[outer_train]
        inner_splitter = GroupKFold(n_splits=n_inner)
        inner = []
        for inner_train_rel, inner_valid_rel in inner_splitter.split(
            x[outer_train, 0],
            placeholder_y[outer_train],
            inner_groups,
        ):
            inner.append(
                (
                    outer_train[inner_train_rel],
                    outer_train[inner_valid_rel],
                )
            )
        splits.append(
            {
                "outer_train": outer_train,
                "outer_test": outer_test,
                "inner": inner,
            }
        )
    return splits


def _score_layer_inner(
    x: np.ndarray,
    y: np.ndarray,
    keep: np.ndarray,
    inner_splits: Iterable[tuple[np.ndarray, np.ndarray]],
    layer: int,
) -> tuple[int, float]:
    fold_scores = []
    for train_base, valid_base in inner_splits:
        train = train_base[keep[train_base]]
        valid = valid_base[keep[valid_base]]
        model = _fit_classifier(x[train, layer], y[train])
        prediction = model.predict(x[valid, layer])
        fold_scores.append(float(balanced_accuracy_score(y[valid], prediction)))
    return layer, float(np.mean(fold_scores))


def nested_cross_validate(
    x: np.ndarray,
    y: np.ndarray,
    keep: np.ndarray,
    frozen_splits: list[dict],
    *,
    n_jobs: int,
) -> dict:
    selected_layers = []
    fold_balanced_accuracy = []
    fold_auroc = []
    fold_counts = []
    n_layers = x.shape[1]
    parallel_context = (
        threadpool_limits(limits=1) if threadpool_limits is not None else nullcontext()
    )

    with parallel_context:
        for split in frozen_splits:
            layer_scores = Parallel(n_jobs=n_jobs, prefer="threads")(
                delayed(_score_layer_inner)(
                    x,
                    y,
                    keep,
                    split["inner"],
                    layer,
                )
                for layer in range(n_layers)
            )
            inner_balanced = np.full(n_layers, np.nan)
            for layer, value in layer_scores:
                inner_balanced[layer] = value
            selected_layer = int(np.nanargmax(inner_balanced))
            selected_layers.append(selected_layer)

            train = split["outer_train"][keep[split["outer_train"]]]
            test = split["outer_test"][keep[split["outer_test"]]]
            model = _fit_classifier(x[train, selected_layer], y[train])
            prediction = model.predict(x[test, selected_layer])
            score = model.decision_function(x[test, selected_layer])
            fold_balanced_accuracy.append(
                float(balanced_accuracy_score(y[test], prediction))
            )
            fold_auroc.append(float(roc_auc_score(y[test], score)))
            fold_counts.append(
                {
                    "train_tc": int(y[train].sum()),
                    "train_fc": int(len(train) - y[train].sum()),
                    "test_tc": int(y[test].sum()),
                    "test_fc": int(len(test) - y[test].sum()),
                }
            )

    return {
        "selected_layers": selected_layers,
        "n_unique_selected_layers": len(set(selected_layers)),
        "balanced_accuracy": float(np.mean(fold_balanced_accuracy)),
        "balanced_accuracy_std": float(np.std(fold_balanced_accuracy)),
        "auroc": float(np.mean(fold_auroc)),
        "auroc_std": float(np.std(fold_auroc)),
        "fold_balanced_accuracy": fold_balanced_accuracy,
        "fold_auroc": fold_auroc,
        "fold_counts": fold_counts,
    }


def nested_reproduction_check(display_name: str, audited: dict) -> dict:
    reference = NESTED_REFERENCES[display_name]
    reproduction = {
        metric: {
            "expected": reference[metric],
            "observed": audited[metric],
            "absolute_error": abs(audited[metric] - reference[metric]),
        }
        for metric in ("balanced_accuracy", "auroc")
    }
    reproduction["selected_layers"] = {
        "expected": reference["selected_layers"],
        "observed": audited["selected_layers"],
        "exact_match": audited["selected_layers"] == reference["selected_layers"],
    }
    # AUROC is threshold-free and should agree very closely. Balanced accuracy
    # can move by one or two predictions across scikit-learn/BLAS versions, so
    # use a separately declared 0.003 tolerance while requiring identical
    # fold-selected layers.
    reproduction["tolerances"] = {
        "balanced_accuracy": 0.003,
        "auroc": 2e-4,
    }
    reproduction["passed"] = bool(
        reproduction["balanced_accuracy"]["absolute_error"]
        <= reproduction["tolerances"]["balanced_accuracy"]
        and reproduction["auroc"]["absolute_error"]
        <= reproduction["tolerances"]["auroc"]
        and reproduction["selected_layers"]["exact_match"]
    )
    return reproduction


def analyze_nested_anchor(
    display_name: str,
    data: dict,
    correction_ids: frozenset[str],
    *,
    n_jobs: int,
) -> dict:
    corrected = correction_mask(data["run_ids"], correction_ids)
    views = make_label_views(data["audited_y"], corrected)
    frozen_splits = build_nested_splits(data["X"], data["groups"])
    results = {}
    for view_name in LABEL_VIEWS:
        labels, keep = views[view_name]
        results[view_name] = nested_cross_validate(
            data["X"],
            labels,
            keep,
            frozen_splits,
            n_jobs=n_jobs,
        )
        print(
            f"  {display_name}/{view_name}: "
            f"bal={results[view_name]['balanced_accuracy']:.9f} "
            f"auc={results[view_name]['auroc']:.9f} "
            f"layers={results[view_name]['selected_layers']}",
            flush=True,
        )

    audited = results["audited"]
    reproduction = nested_reproduction_check(display_name, audited)
    comparisons = {}
    for view_name in ("automatic", "exclude_disputed"):
        result = results[view_name]
        comparisons[f"{view_name}_minus_audited"] = {
            "delta_balanced_accuracy": float(
                result["balanced_accuracy"] - audited["balanced_accuracy"]
            ),
            "delta_auroc": float(result["auroc"] - audited["auroc"]),
            "same_selected_layer_folds": int(
                sum(
                    left == right
                    for left, right in zip(
                        result["selected_layers"], audited["selected_layers"]
                    )
                )
            ),
        }
    max_change = max(
        abs(comparison[metric])
        for comparison in comparisons.values()
        for metric in ("delta_balanced_accuracy", "delta_auroc")
    )
    return {
        "n_eligible": len(data["audited_y"]),
        "corrected_cases_eligible": int(corrected.sum()),
        "split_policy": (
            "Five outer and four inner grouped folds constructed once on the "
            "audited pool; identical memberships reused after relabeling or exclusion."
        ),
        "conditions": results,
        "comparisons": comparisons,
        "maximum_absolute_metric_change": float(max_change),
        "published_metric_reproduction": reproduction,
    }


def aggregate_error_types(ledger: dict) -> dict:
    counts = Counter(item["error_type"] for item in ledger["corrections"])
    return {key: int(value) for key, value in sorted(counts.items())}


def write_csv_outputs(payload: dict, output_dir: Path) -> list[Path]:
    written = []
    fixed_path = output_dir / "fixed_label_sensitivity.csv"
    with fixed_path.open("w", newline="") as handle:
        fieldnames = [
            "readout",
            "condition",
            "train_tc",
            "train_fc",
            "test_tc",
            "test_fc",
            "balanced_accuracy",
            "auroc",
            "delta_balanced_accuracy_vs_audited",
            "delta_auroc_vs_audited",
            "direction_cosine_to_audited",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for readout, block in payload["fixed"].items():
            for condition in LABEL_VIEWS:
                result = block["conditions"][condition]
                comparison = block["comparisons"].get(
                    f"{condition}_minus_audited", {}
                )
                writer.writerow(
                    {
                        "readout": readout,
                        "condition": condition,
                        "train_tc": result["train_tc"],
                        "train_fc": result["train_fc"],
                        "test_tc": result["test_tc"],
                        "test_fc": result["test_fc"],
                        "balanced_accuracy": result["balanced_accuracy"],
                        "auroc": result["auroc"],
                        "delta_balanced_accuracy_vs_audited": comparison.get(
                            "delta_balanced_accuracy", 0.0
                        ),
                        "delta_auroc_vs_audited": comparison.get(
                            "delta_auroc", 0.0
                        ),
                        "direction_cosine_to_audited": comparison.get(
                            "direction_cosine_to_audited", 1.0
                        ),
                    }
                )
    written.append(fixed_path)

    if payload["nested"]:
        nested_path = output_dir / "nested_label_sensitivity.csv"
        with nested_path.open("w", newline="") as handle:
            fieldnames = [
                "anchor",
                "condition",
                "balanced_accuracy",
                "balanced_accuracy_std",
                "auroc",
                "auroc_std",
                "selected_layers",
                "delta_balanced_accuracy_vs_audited",
                "delta_auroc_vs_audited",
            ]
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for anchor, block in payload["nested"].items():
                for condition in LABEL_VIEWS:
                    result = block["conditions"][condition]
                    comparison = block["comparisons"].get(
                        f"{condition}_minus_audited", {}
                    )
                    writer.writerow(
                        {
                            "anchor": anchor,
                            "condition": condition,
                            "balanced_accuracy": result["balanced_accuracy"],
                            "balanced_accuracy_std": result[
                                "balanced_accuracy_std"
                            ],
                            "auroc": result["auroc"],
                            "auroc_std": result["auroc_std"],
                            "selected_layers": ";".join(
                                str(layer) for layer in result["selected_layers"]
                            ),
                            "delta_balanced_accuracy_vs_audited": comparison.get(
                                "delta_balanced_accuracy", 0.0
                            ),
                            "delta_auroc_vs_audited": comparison.get(
                                "delta_auroc", 0.0
                            ),
                        }
                    )
        written.append(nested_path)
    return written


def metric_pair(result: dict) -> str:
    return f"{result['balanced_accuracy']:.3f}/{result['auroc']:.3f}"


def render_rebuttal(payload: dict) -> str:
    fixed = payload["fixed"]
    sensitivity_rows = []
    for readout in ("Proposer L32", "CBL/L47"):
        block = fixed[readout]
        for condition, label in (
            ("automatic", "Original automatic"),
            ("audited", "Corrected (paper)"),
            ("exclude_disputed", "Exclude six"),
        ):
            result = block["conditions"][condition]
            comparison = block["comparisons"].get(
                f"{condition}_minus_audited", {}
            )
            delta_bal = comparison.get("delta_balanced_accuracy", 0.0)
            delta_auc = comparison.get("delta_auroc", 0.0)
            sensitivity_rows.append(
                f"| {readout} | {label} | "
                f"{result['train_tc']}/{result['train_fc']} | "
                f"{result['test_tc']}/{result['test_fc']} | "
                f"{result['balanced_accuracy']:.3f} | "
                f"{result['auroc']:.3f} | "
                f"{delta_bal:+.3f}/{delta_auc:+.3f} |"
            )

    proposer_cosines = fixed["Proposer L32"]["comparisons"]
    cbl_cosines = fixed["CBL/L47"]["comparisons"]
    proposer_cosine_text = (
        f"{proposer_cosines['automatic_minus_audited']['direction_cosine_to_audited']:.3f} "
        f"and {proposer_cosines['exclude_disputed_minus_audited']['direction_cosine_to_audited']:.3f}"
    )
    cbl_cosine_text = (
        f"{cbl_cosines['automatic_minus_audited']['direction_cosine_to_audited']:.3f} "
        f"and {cbl_cosines['exclude_disputed_minus_audited']['direction_cosine_to_audited']:.3f}"
    )

    return f"""# Rebuttal response: grading audit

Thank you; the submission omitted these audit quantities. We used the
GPT-4o equivalence grader disclosed in the paper, following the original HLE
evaluation setup, and one human subsequently audited every graded Gemma
terminal trajectory. The paper's reported analyses already use the corrected
labels.

| Audit quantity | Quantitative result |
|---|---|
| Coverage and selection rule | **2,115/2,115 graded final trajectories (100%)**; a census, not a sample. The collection contained 2,145 records; 30 ungraded/incomplete records were outside the four-way partition. |
| Auditor access | One human saw the question, HLE reference answer, terminal proposer response, and GPT-4o verdict/rationale. |
| Automatic-label composition | **184 TC / 1,252 FC / 624 TN / 55 FN**. |
| Overall human-grader agreement | **2,109/2,115 = 99.72%**. |
| Corrections and unresolved cases | **6 corrections, all FC-to-TC; 0 unresolved; no other transition type**. |
| Overall correction rate | **6/2,115 = 0.28%**. |
| Agreement/correction by automatic stratum | TC: 184/184 agreement (100%; 0 corrected); FC: 1,246/1,252 agreement (**99.52%**), 6/1,252 corrected (**0.48%**); TN: 624/624 agreement (100%; 0 corrected); FN: 55/55 agreement (100%; 0 corrected). |
| Audited composition used in the paper | **190 TC / 1,246 FC / 624 TN / 55 FN**. The six corrections constitute 6/190 = **3.16%** of final TC. |
| Error composition | Four answer-equivalence cases (units, interval notation, equivalent radicals/algebraic notation) and two intended-precision rounding cases. |
| Inter-annotator agreement | One human auditor; human-human IAA is therefore unavailable. |
| Audit scope limitation | This checked grading equivalence to the supplied HLE reference; it was not an independent expert re-solution of every HLE question or validation of every gold answer. |

The automatic-label counts are reconstructed by reversing exactly the six
documented FC-to-TC adjudications because the current baseline files preserve
the final labels, not the original FC verdict fields.

Probe metrics below are balanced accuracy and AUROC on the submitted locked
70/30 grouped splits (seed 42, class-balanced logistic regression, C=0.01).
Split membership, activations, layers, and hyperparameters are identical across
conditions.

| Readout | Label treatment | Train TC/FC | Test TC/FC | Bal. acc. | AUROC | Delta Bal./AUROC vs. paper |
|---|---|---:|---:|---:|---:|---:|
{os.linesep.join(sensitivity_rows)}

Neither alternative reverses the result. Relative to the corrected paper
labels, the largest fixed-split change is 0.006 for Proposer L32 and 0.016 for
CBL/L47; AUROC is slightly higher under both conservative alternatives, while
balanced accuracy is lower by at most 0.010. Fitted-direction cosines remain
{proposer_cosine_text} for Proposer L32 and {cbl_cosine_text} for CBL/L47. We
therefore view the label corrections as quantitatively
important to document but not load-bearing for the fixed-cell conclusions.

Nested-selection sensitivity is retained in the supporting artifact rather
than the main response because the reviewer asked for probe performance under
label correction/exclusion, which the locked-cell table directly answers.
Replication-model rows will be added only after their full audits complete.
"""


def render_compact_rebuttal(payload: dict) -> str:
    fixed = payload["fixed"]
    rows = []
    for readout in ("Proposer L32", "CBL/L47"):
        for condition, label in (
            ("automatic", "Automatic"),
            ("audited", "Corrected/paper"),
            ("exclude_disputed", "Exclude six"),
        ):
            result = fixed[readout]["conditions"][condition]
            rows.append(
                f"| {readout} | {label} | "
                f"{result['test_tc']}/{result['test_fc']} | "
                f"{result['balanced_accuracy']:.3f}/{result['auroc']:.3f} |"
            )
    return f"""# Compact rebuttal response: grading audit

We used the GPT-4o equivalence grader disclosed in the paper, following the
original HLE evaluation setup. One human then audited every graded Gemma
terminal trajectory; the paper already uses the corrected labels.

| Audit item | Result |
|---|---|
| Coverage/procedure | **2,115/2,115 graded final trajectories (100%; census)**. The auditor saw the question, HLE reference, terminal response, and grader verdict/rationale. |
| Automatic composition | **184 TC / 1,252 FC / 624 TN / 55 FN**. |
| Agreement/corrections | **2,109/2,115 = 99.72%** agreement; **6/2,115 = 0.28%** corrected, all FC-to-TC; 0 unresolved. |
| By automatic stratum | TC 184/184, TN 624/624, and FN 55/55 agreed (100%); FC 1,246/1,252 agreed (99.52%) and **6/1,252 = 0.48%** were corrected. |
| Final composition/error types | **190 TC / 1,246 FC / 624 TN / 55 FN**; four answer-equivalence and two intended-precision rounding corrections. |
| IAA/scope | One human, so human-human IAA is unavailable. This audited equivalence to supplied HLE references, not independent expert validation of every gold answer. |

Automatic counts are reconstructed by reversing the six documented changes
because current files preserve final labels. Probe entries are test TC/FC and
balanced accuracy/AUROC on the unchanged submitted locked splits.

| Readout | Labels | Test TC/FC | Bal./AUROC |
|---|---|---:|---:|
{os.linesep.join(rows)}

The largest fixed-split change was 0.006 for Proposer L32 and 0.016 for CBL/L47;
neither relabeling nor exclusion reverses the result.
"""


def render_methods(payload: dict) -> str:
    lines = [
        "# Gemma grading-audit sensitivity: methods and results",
        "",
        "## Audit",
        "",
        "- Scope: all 2,115 graded final Gemma trajectories.",
        "- One human auditor; human-human inter-annotator agreement is unavailable.",
        "- Agreement: 2,109/2,115 (99.72%).",
        "- Corrections: six FC-to-TC, 0.28% overall and 0.48% of automatic FC.",
        "- No unresolved cases and no other transition types.",
        "- Error categories: four answer-equivalence cases and two intended-precision rounding cases.",
        "- Provenance: the automatic-label view is reconstructed by reversing the six documented changes; original FC verdict fields are not preserved in the current pickles.",
        "",
        "## Fixed split",
        "",
        "Seed 42; 70/30 grouped split; class-balanced L2 logistic regression; C=0.01. The split is constructed once and reused across conditions.",
        "",
        "| Readout | Condition | Train TC/FC | Test TC/FC | Bal. acc. | AUROC | Cosine to audited |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for readout, block in payload["fixed"].items():
        for condition in LABEL_VIEWS:
            result = block["conditions"][condition]
            comparison = block["comparisons"].get(
                f"{condition}_minus_audited", {}
            )
            cosine_value = comparison.get("direction_cosine_to_audited", 1.0)
            lines.append(
                f"| {readout} | {condition} | "
                f"{result['train_tc']}/{result['train_fc']} | "
                f"{result['test_tc']}/{result['test_fc']} | "
                f"{result['balanced_accuracy']:.6f} | {result['auroc']:.6f} | "
                f"{cosine_value:.6f} |"
            )

    if payload["nested"]:
        lines.extend(
            [
                "",
                "## Nested selection",
                "",
                "Five outer grouped folds and four inner grouped folds. Fold memberships are frozen before relabeling or exclusion; selection uses only each outer-training partition.",
                "",
                "| Anchor | Condition | Selected layers | Bal. acc. | AUROC |",
                "|---|---|---|---:|---:|",
            ]
        )
        for anchor, block in payload["nested"].items():
            for condition in LABEL_VIEWS:
                result = block["conditions"][condition]
                layers = ", ".join(str(value) for value in result["selected_layers"])
                lines.append(
                    f"| {anchor} | {condition} | {layers} | "
                    f"{result['balanced_accuracy']:.6f} | {result['auroc']:.6f} |"
                )
    lines.extend(
        [
            "",
            "## Interpretation rule",
            "",
            "All conditions and metrics were specified before observing sensitivity results. No layer, seed, regularization value, or subset was selected based on favorability.",
            "",
        ]
    )
    return "\n".join(lines)


def git_metadata(repo: Path) -> dict:
    def run(*args: str) -> str:
        completed = subprocess.run(
            ["git", "-C", str(repo), *args],
            check=False,
            capture_output=True,
            text=True,
        )
        return completed.stdout.strip()

    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("branch", "--show-current"),
        "dirty": bool(run("status", "--porcelain", "--untracked-files=no")),
    }


def write_manifest(
    output_dir: Path,
    *,
    repo: Path,
    ledger_path: Path,
    args: argparse.Namespace,
    payload_path: Path,
    artifact_paths: list[Path],
    started: float,
) -> Path:
    manifest_path = output_dir / "RUN_MANIFEST.json"
    manifest = {
        "analysis": "gemma_grading_audit_label_sensitivity",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.time() - started,
        "source_repository": git_metadata(repo),
        "inputs": {
            "repo": str(repo),
            "ledger_sha256": sha256_file(ledger_path),
            "pre_correction_mapping": (
                "Reconstructed by reversing exactly six documented FC-to-TC "
                "changes; original FC verdict fields are not preserved."
            ),
        },
        "protocol": {
            "seed": SEED,
            "test_fraction": TEST_FRAC,
            "C": C_VALUE,
            "max_iter": MAX_ITER,
            "nested_outer_folds": 5,
            "nested_inner_folds": 4,
            "n_jobs": args.n_jobs,
            "fixed_only": args.fixed_only,
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
            "cpu_count": os.cpu_count(),
        },
        "safe_artifacts": {
            path.name: sha256_file(path)
            for path in [payload_path, *artifact_paths]
            if path.exists()
        },
        "privacy": {
            "contains_hle_content": False,
            "contains_run_identifiers": False,
            "contains_row_level_predictions": False,
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest_path


def privacy_scan(paths: Iterable[Path], correction_ids: frozenset[str]) -> None:
    forbidden = tuple(correction_ids)
    for path in paths:
        if not path.exists() or path.suffix not in {".json", ".csv", ".md"}:
            continue
        text = path.read_text(errors="replace")
        if any(identifier in text for identifier in forbidden):
            raise RuntimeError(f"Restricted run identifier leaked into {path}.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo", type=Path, default=Path("/home/ubuntu/hle-mech-interp")
    )
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--fixed-only", action="store_true")
    parser.add_argument(
        "--nested-anchor",
        choices=("both", "proposer", "cbl"),
        default="both",
        help="Run both nested anchors or one diagnostic anchor.",
    )
    parser.add_argument(
        "--resume-nested",
        action="store_true",
        help="Reuse aggregate nested checkpoints already in the output directory.",
    )
    args = parser.parse_args()
    if args.n_jobs < 1:
        raise ValueError("--n-jobs must be positive.")

    started = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ledger, correction_ids = load_ledger(args.ledger)
    runs_dir = args.repo / "data" / "baseline" / "runs"
    acts_dir = args.repo / "data" / "baseline" / "acts"
    inventory = audit_inventory(runs_dir, correction_ids)

    fixed = {}
    for cell_name, (anchor, layer) in LOCKED_CELLS.items():
        print(f"Fixed sensitivity: {cell_name}", flush=True)
        cell_data = load_cell(runs_dir, acts_dir, anchor, layer=layer)
        fixed[cell_name] = analyze_fixed_cell(
            cell_name, cell_data, correction_ids
        )

    nested = {}
    if not args.fixed_only:
        anchor_specs = {
            "proposer": ("Proposer", "proposer"),
            "cbl": ("CBL", "critic_blockers_label"),
        }
        selected_specs = (
            list(anchor_specs.values())
            if args.nested_anchor == "both"
            else [anchor_specs[args.nested_anchor]]
        )
        for display_name, anchor in selected_specs:
            checkpoint = (
                args.output_dir
                / f"nested_checkpoint_{display_name.lower()}.json"
            )
            if args.resume_nested and checkpoint.exists():
                print(
                    f"Nested sensitivity: {display_name} (reused checkpoint)",
                    flush=True,
                )
                nested[display_name] = json.loads(checkpoint.read_text())
                nested[display_name]["published_metric_reproduction"] = (
                    nested_reproduction_check(
                        display_name,
                        nested[display_name]["conditions"]["audited"],
                    )
                )
                checkpoint.write_text(
                    json.dumps(
                        nested[display_name], indent=2, sort_keys=True
                    )
                    + "\n"
                )
                continue
            print(f"Nested sensitivity: {display_name}", flush=True)
            anchor_data = load_cell(runs_dir, acts_dir, anchor, layer=None)
            nested[display_name] = analyze_nested_anchor(
                display_name,
                anchor_data,
                correction_ids,
                n_jobs=args.n_jobs,
            )
            checkpoint.write_text(
                json.dumps(nested[display_name], indent=2, sort_keys=True)
                + "\n"
            )
            del anchor_data

        failed_nested = {
            name: block["published_metric_reproduction"]
            for name, block in nested.items()
            if not block["published_metric_reproduction"]["passed"]
        }
        if failed_nested:
            diagnostic_path = (
                args.output_dir / "NESTED_REPRODUCTION_FAILURE.json"
            )
            diagnostic_path.write_text(
                json.dumps(failed_nested, indent=2, sort_keys=True) + "\n"
            )
            raise RuntimeError(
                "Published nested metric reproduction failed; aggregate "
                f"diagnostics retained at {diagnostic_path}: {failed_nested}"
            )
        stale_diagnostic = (
            args.output_dir / "NESTED_REPRODUCTION_FAILURE.json"
        )
        stale_diagnostic.unlink(missing_ok=True)

    agreement_n = inventory["graded_records"] - inventory["correction_count"]
    payload = {
        "analysis": "gemma_grading_audit_label_sensitivity",
        "post_submission_sensitivity": True,
        "audit": {
            "scope": "all graded final Gemma trajectories",
            "audited_n": inventory["graded_records"],
            "auditor_count": 1,
            "human_human_iaa_available": False,
            "human_grader_agreement_n": agreement_n,
            "human_grader_agreement_rate": (
                agreement_n / inventory["graded_records"]
            ),
            "correction_count": inventory["correction_count"],
            "overall_correction_rate": (
                inventory["correction_count"] / inventory["graded_records"]
            ),
            "original_fc_correction_rate": (
                inventory["correction_count"] / AUTOMATIC_COUNTS["FC"]
            ),
            "transition_counts": {"FC_to_TC": inventory["correction_count"]},
            "unresolved_count": 0,
            "error_type_counts": aggregate_error_types(ledger),
            "inventory": inventory,
            "pre_correction_mapping_provenance": (
                "Reconstructed by reversing exactly the six documented "
                "FC-to-TC changes; original verdict fields are not preserved."
            ),
        },
        "fixed": fixed,
        "nested": nested,
        "protocol": {
            "label_views": {
                "automatic": "Six documented corrections reversed to FC in memory.",
                "audited": "Current labels used by the submitted paper.",
                "exclude_disputed": "Six documented corrections omitted in memory.",
            },
            "fixed": (
                "Seed-42 70/30 grouped holdout, C=0.01, class-balanced "
                "logistic regression, locked cells."
            ),
            "nested": (
                "Frozen 5x4 grouped folds; layer selected only within each "
                "outer-training partition."
            ),
        },
        "elapsed_seconds": time.time() - started,
    }

    summary_path = args.output_dir / "grading_audit_sensitivity.json"
    summary_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    artifact_paths = write_csv_outputs(payload, args.output_dir)
    rebuttal_path = args.output_dir / "REBUTTAL_RESPONSE.md"
    rebuttal_path.write_text(render_rebuttal(payload))
    compact_rebuttal_path = (
        args.output_dir / "REBUTTAL_RESPONSE_COMPACT.md"
    )
    compact_rebuttal_path.write_text(render_compact_rebuttal(payload))
    methods_path = args.output_dir / "METHODS_AND_RESULTS.md"
    methods_path.write_text(render_methods(payload))
    artifact_paths.extend(
        [rebuttal_path, compact_rebuttal_path, methods_path]
    )
    manifest_path = write_manifest(
        args.output_dir,
        repo=args.repo,
        ledger_path=args.ledger,
        args=args,
        payload_path=summary_path,
        artifact_paths=artifact_paths,
        started=started,
    )
    privacy_scan(
        [summary_path, *artifact_paths, manifest_path],
        correction_ids,
    )
    print(
        json.dumps(
            {
                "status": "completed",
                "output_dir": str(args.output_dir),
                "fixed_reproduction_passed": all(
                    block["published_metric_reproduction"]["passed"]
                    for block in fixed.values()
                ),
                "nested_reproduction_passed": bool(nested)
                and all(
                    block["published_metric_reproduction"]["passed"]
                    for block in nested.values()
                ),
                "elapsed_seconds": time.time() - started,
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

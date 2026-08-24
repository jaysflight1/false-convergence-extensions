#!/usr/bin/env python3
"""Selection-aware round-0 versus terminal proposer analysis.

The layer is selected from terminal activations using inner folds contained
entirely within each outer-training partition. Round-0 and terminal probes are
then fit at that selected layer and evaluated on the same untouched outer-test
rows. A second comparison asks whether the terminal probe score adds held-out
predictive information beyond measured metadata and the round-0 probe score.

The default output is aggregate-only. Raw records, question text, activations,
labels, and row-level predictions are never written to the public aggregate;
an explicit opt-in path can store restricted OOF predictions privately.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.metadata
import json
import math
import os
import pickle
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from threadpoolctl import threadpool_limits

from fully_nested_probe_selection import (
    C_DEFAULT,
    INNER_FOLDS,
    MAX_ITER_DEFAULT,
    N_LAYERS,
    OUTER_FOLDS,
    build_nested_splits,
    question_id,
    safe_pickle_load,
    sha256_json,
)


SEED_DEFAULT = 20260824
BOOTSTRAP_DEFAULT = 2000
META_C_DEFAULT = 1.0
NUMERIC_META = (
    "terminal_round",
    "p_seq_len",
    "c_seq_len",
    "j_seq_len",
    "judge_margin",
    "n_critic_issues",
    "answer_length",
)
TIE_BREAK_RULE = (
    "higher mean inner balanced accuracy; then higher mean inner AUROC; "
    "then lower layer number"
)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def package_version(distribution: str) -> str:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        json.dump(json_safe(payload), handle, indent=2)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def extract_metadata(record: Mapping[str, Any]) -> dict[str, Any]:
    final_round = len(record.get("rounds") or []) - 1
    round_record = record["rounds"][final_round]
    issues = round_record.get("critic_issues") or []
    final_text = (
        record.get("proposer_final_text")
        or round_record.get("proposer")
        or ""
    )
    margin = round_record.get("judge_margin")
    return {
        "subject": str(record.get("subject") or "unknown"),
        "terminal_round": float(final_round),
        "p_seq_len": float(round_record.get("p_seq_len") or 0),
        "c_seq_len": float(round_record.get("c_seq_len") or 0),
        "j_seq_len": float(round_record.get("j_seq_len") or 0),
        "judge_margin": float(margin) if margin is not None else np.nan,
        "n_critic_issues": float(len(issues)),
        "answer_length": float(len(final_text)),
    }


@dataclass(frozen=True)
class TemporalRow:
    run_id: str
    question_id: str
    label: int
    outcome: str
    final_round: int
    round0_path: Path
    terminal_path: Path
    metadata: Mapping[str, Any]


@dataclass
class TemporalManifest:
    rows: list[TemporalRow]
    audit: dict[str, Any]
    n_layers: int
    hidden_dim: int

    @property
    def y(self) -> np.ndarray:
        return np.asarray([row.label for row in self.rows], dtype=np.int8)

    @property
    def groups(self) -> np.ndarray:
        return np.asarray([row.question_id for row in self.rows], dtype=object)


def build_temporal_manifest(
    runs_dir: Path,
    acts_dir: Path,
    n_layers: int = N_LAYERS,
) -> TemporalManifest:
    rows: list[TemporalRow] = []
    outcomes: Counter[str] = Counter()
    excluded: Counter[str] = Counter()
    shapes: Counter[str] = Counter()
    dtypes: Counter[str] = Counter()
    unreadable = 0
    expected_shape: tuple[int, int] | None = None
    tc_fc_count = 0

    for run_path in sorted(runs_dir.glob("*.pkl")):
        record = safe_pickle_load(run_path)
        if record is None:
            unreadable += 1
            continue
        outcome = str(record.get("outcome"))
        outcomes[outcome] += 1
        if outcome not in {"TC", "FC"}:
            continue
        tc_fc_count += 1
        final_round = len(record.get("rounds") or []) - 1
        if final_round < 0:
            excluded["no_rounds"] += 1
            continue
        run_id = str(record.get("run_id") or run_path.stem)
        round0_path = acts_dir / f"{run_id}_r0_proposer.npy"
        terminal_path = acts_dir / f"{run_id}_r{final_round}_proposer.npy"
        if not round0_path.exists():
            excluded["missing_round0"] += 1
            continue
        if not terminal_path.exists():
            excluded["missing_terminal"] += 1
            continue
        valid = True
        for activation_path in {round0_path, terminal_path}:
            try:
                activation = np.load(activation_path, mmap_mode="r")
            except Exception:
                excluded["unreadable_activation"] += 1
                valid = False
                break
            shape = tuple(int(value) for value in activation.shape)
            shapes[str(shape)] += 1
            dtypes[str(activation.dtype)] += 1
            if activation.ndim != 2 or activation.shape[0] != n_layers:
                excluded["invalid_activation_shape"] += 1
                valid = False
                break
            if expected_shape is None:
                expected_shape = shape
            elif shape != expected_shape:
                excluded["inconsistent_activation_shape"] += 1
                valid = False
                break
        if not valid:
            continue
        group_id, _source = question_id(record)
        rows.append(
            TemporalRow(
                run_id=run_id,
                question_id=group_id,
                label=1 if outcome == "TC" else 0,
                outcome=outcome,
                final_round=final_round,
                round0_path=round0_path,
                terminal_path=terminal_path,
                metadata=extract_metadata(record),
            )
        )

    if expected_shape is None:
        raise ValueError("No valid round-0/terminal proposer pairs found")
    class_counts = Counter(row.outcome for row in rows)
    groups = Counter(row.question_id for row in rows)
    cohort_hash = sha256_json(
        [
            [row.run_id, row.question_id, row.label, row.final_round]
            for row in rows
        ]
    )
    return TemporalManifest(
        rows=rows,
        audit={
            "run_record_count": int(sum(outcomes.values())),
            "unreadable_record_count": unreadable,
            "outcome_counts": dict(outcomes),
            "tc_fc_record_count": tc_fc_count,
            "eligible_count": len(rows),
            "eligible_class_counts": dict(class_counts),
            "unique_question_groups": len(groups),
            "group_size_histogram": dict(Counter(groups.values())),
            "exclusion_counts": dict(excluded),
            "activation_shape_counts": dict(shapes),
            "activation_dtype_counts": dict(dtypes),
            "cohort_sha256": cohort_hash,
        },
        n_layers=expected_shape[0],
        hidden_dim=expected_shape[1],
    )


def load_terminal_matrix(manifest: TemporalManifest) -> np.ndarray:
    matrix = np.empty(
        (len(manifest.rows), manifest.n_layers, manifest.hidden_dim),
        dtype=np.float32,
    )
    for index, row in enumerate(manifest.rows):
        matrix[index] = np.load(row.terminal_path, mmap_mode="r")
    return matrix


def load_selected_round0_layers(
    manifest: TemporalManifest, layers: Sequence[int]
) -> dict[int, np.ndarray]:
    unique_layers = sorted(set(int(layer) for layer in layers))
    matrices = {
        layer: np.empty(
            (len(manifest.rows), manifest.hidden_dim), dtype=np.float32
        )
        for layer in unique_layers
    }
    for index, row in enumerate(manifest.rows):
        activation = np.load(row.round0_path, mmap_mode="r")
        for layer in unique_layers:
            matrices[layer][index] = activation[layer]
    return matrices


def activation_model(seed: int, c_value: float) -> LogisticRegression:
    return LogisticRegression(
        C=c_value,
        class_weight="balanced",
        max_iter=MAX_ITER_DEFAULT,
        random_state=seed,
        solver="lbfgs",
    )


def metadata_model(seed: int, c_value: float) -> LogisticRegression:
    return LogisticRegression(
        C=c_value,
        class_weight="balanced",
        max_iter=MAX_ITER_DEFAULT,
        random_state=seed,
        solver="lbfgs",
    )


def safe_auc(y: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, scores))


def score_terminal_layer(
    matrix: np.ndarray,
    y: np.ndarray,
    split_definitions: Sequence[Mapping[str, Any]],
    layer: int,
    c_value: float,
    seed: int,
) -> tuple[int, list[dict[str, Any]]]:
    fold_rows = []
    x_layer = matrix[:, layer, :]
    for outer_index, split in enumerate(split_definitions):
        balances = []
        aucs = []
        for inner_index, (train, validation) in enumerate(split["inner_splits"]):
            model = activation_model(
                seed + outer_index * 100 + inner_index, c_value
            )
            model.fit(x_layer[train], y[train])
            scores = model.decision_function(x_layer[validation])
            prediction = model.predict(x_layer[validation])
            balances.append(
                float(balanced_accuracy_score(y[validation], prediction))
            )
            aucs.append(safe_auc(y[validation], scores))
        fold_rows.append(
            {
                "mean_balanced_accuracy": float(np.mean(balances)),
                "mean_auroc": float(np.mean(aucs)),
                "inner_balanced_accuracy": balances,
                "inner_auroc": aucs,
            }
        )
    return layer, fold_rows


def select_layers(
    matrix: np.ndarray,
    y: np.ndarray,
    split_definitions: Sequence[Mapping[str, Any]],
    layers: Sequence[int],
    c_value: float,
    seed: int,
    n_jobs: int,
) -> tuple[list[int], list[list[dict[str, Any]]]]:
    with threadpool_limits(limits=1):
        scored = Parallel(n_jobs=n_jobs, prefer="threads", batch_size=1)(
            delayed(score_terminal_layer)(
                matrix,
                y,
                split_definitions,
                int(layer),
                c_value,
                seed,
            )
            for layer in layers
        )
    tables: list[list[dict[str, Any]]] = [
        [] for _ in split_definitions
    ]
    for layer, fold_rows in scored:
        for outer_index, metrics in enumerate(fold_rows):
            tables[outer_index].append({"layer": layer, **metrics})

    selected = []
    for table in tables:
        winner = max(
            table,
            key=lambda row: (
                row["mean_balanced_accuracy"],
                row["mean_auroc"],
                -row["layer"],
            ),
        )
        selected.append(int(winner["layer"]))
    return selected, tables


def inner_oof_scores(
    X: np.ndarray,
    y: np.ndarray,
    inner_splits: Sequence[tuple[np.ndarray, np.ndarray]],
    c_value: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    outer_train = np.unique(
        np.concatenate([validation for _, validation in inner_splits])
    )
    position = {int(index): offset for offset, index in enumerate(outer_train)}
    output = np.full(len(outer_train), np.nan)
    for inner_index, (train, validation) in enumerate(inner_splits):
        model = activation_model(seed + inner_index, c_value)
        model.fit(X[train], y[train])
        scores = model.decision_function(X[validation])
        for global_index, score in zip(validation, scores, strict=True):
            output[position[int(global_index)]] = float(score)
    if not np.isfinite(output).all():
        raise AssertionError("Inner OOF activation scores are incomplete")
    return outer_train, output


def z_parameters(values: np.ndarray) -> tuple[float, float]:
    mean = float(np.mean(values))
    scale = float(np.std(values))
    return mean, scale if scale > 0 else 1.0


def fit_activation_test_scores(
    X: np.ndarray,
    y: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    c_value: float,
    seed: int,
) -> np.ndarray:
    model = activation_model(seed, c_value)
    model.fit(X[train], y[train])
    train_scores = model.decision_function(X[train])
    test_scores = model.decision_function(X[test])
    mean, scale = z_parameters(train_scores)
    return (test_scores - mean) / scale


def fold_metadata_matrices(
    rows: Sequence[Mapping[str, Any]],
    train: np.ndarray,
    test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, int]]:
    subjects = sorted({str(rows[index]["subject"]) for index in train})
    names = list(NUMERIC_META) + [f"subject={value}" for value in subjects]

    def raw(indices: np.ndarray) -> np.ndarray:
        columns = [
            np.asarray([rows[index][name] for index in indices], dtype=float)
            for name in NUMERIC_META
        ]
        for subject in subjects:
            columns.append(
                np.asarray(
                    [float(rows[index]["subject"] == subject) for index in indices]
                )
            )
        return np.column_stack(columns)

    train_matrix = raw(train)
    test_matrix = raw(test)
    fill = np.nanmean(train_matrix, axis=0)
    fill = np.where(np.isfinite(fill), fill, 0.0)
    train_missing = ~np.isfinite(train_matrix)
    test_missing = ~np.isfinite(test_matrix)
    if train_missing.any():
        train_matrix[train_missing] = np.take(
            fill, np.where(train_missing)[1]
        )
    if test_missing.any():
        test_matrix[test_missing] = np.take(fill, np.where(test_missing)[1])
    mean = train_matrix.mean(axis=0)
    scale = train_matrix.std(axis=0)
    scale[scale == 0] = 1.0
    return (
        (train_matrix - mean) / scale,
        (test_matrix - mean) / scale,
        names,
        {
            "train_imputed_values": int(train_missing.sum()),
            "test_imputed_values": int(test_missing.sum()),
            "unseen_test_subjects": len(
                {str(rows[index]["subject"]) for index in test} - set(subjects)
            ),
        },
    )


def paired_fold_bootstrap(
    y: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    fold_ids: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    folds = sorted(set(int(value) for value in fold_ids))
    fold_deltas = []
    for fold in folds:
        indices = np.flatnonzero(fold_ids == fold)
        fold_deltas.append(
            safe_auc(y[indices], left[indices])
            - safe_auc(y[indices], right[indices])
        )
    rng = np.random.default_rng(seed)
    draws = []
    invalid = 0
    for _ in range(n_boot):
        deltas = []
        for fold in folds:
            indices = np.flatnonzero(fold_ids == fold)
            sample = rng.choice(indices, size=len(indices), replace=True)
            if len(np.unique(y[sample])) < 2:
                break
            deltas.append(
                safe_auc(y[sample], left[sample])
                - safe_auc(y[sample], right[sample])
            )
        if len(deltas) != len(folds):
            invalid += 1
            continue
        draws.append(float(np.mean(deltas)))
    if not draws:
        raise RuntimeError("Every paired bootstrap resample was invalid")
    return {
        "estimate_macro_mean_fold_delta_auroc": float(np.mean(fold_deltas)),
        "fold_delta_aurocs": fold_deltas,
        "ci_low": float(np.percentile(draws, 2.5)),
        "ci_high": float(np.percentile(draws, 97.5)),
        "bootstrap_fraction_le_zero": float(
            np.mean(np.asarray(draws) <= 0)
        ),
        "n_boot_valid": len(draws),
        "n_boot_invalid": invalid,
    }


def evaluate_selected_layers(
    manifest: TemporalManifest,
    terminal_matrix: np.ndarray,
    round0_by_layer: Mapping[int, np.ndarray],
    selected_layers: Sequence[int],
    selection_tables: Sequence[Sequence[Mapping[str, Any]]],
    split_definitions: Sequence[Mapping[str, Any]],
    c_value: float,
    meta_c: float,
    n_boot: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    y = manifest.y
    metadata_rows = [row.metadata for row in manifest.rows]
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

    for outer_index, split in enumerate(split_definitions):
        train = split["train_idx"]
        test = split["test_idx"]
        layer = int(selected_layers[outer_index])
        round0 = round0_by_layer[layer]
        terminal = terminal_matrix[:, layer, :]
        inner_indices_r0, inner_round0 = inner_oof_scores(
            round0,
            y,
            split["inner_splits"],
            c_value,
            seed + outer_index * 1000,
        )
        inner_indices_terminal, inner_terminal = inner_oof_scores(
            terminal,
            y,
            split["inner_splits"],
            c_value,
            seed + 500 + outer_index * 1000,
        )
        if not np.array_equal(inner_indices_r0, train):
            raise AssertionError("Round-0 inner OOF order differs from outer train")
        if not np.array_equal(inner_indices_terminal, train):
            raise AssertionError("Terminal inner OOF order differs from outer train")
        r0_mean, r0_scale = z_parameters(inner_round0)
        terminal_mean, terminal_scale = z_parameters(inner_terminal)
        inner_round0_z = (inner_round0 - r0_mean) / r0_scale
        inner_terminal_z = (inner_terminal - terminal_mean) / terminal_scale
        round0_test_z = fit_activation_test_scores(
            round0,
            y,
            train,
            test,
            c_value,
            seed + 10000 + outer_index,
        )
        terminal_test_z = fit_activation_test_scores(
            terminal,
            y,
            train,
            test,
            c_value,
            seed + 20000 + outer_index,
        )
        metadata_train, metadata_test, metadata_names, prep = (
            fold_metadata_matrices(metadata_rows, train, test)
        )
        base_train = np.column_stack([metadata_train, inner_round0_z])
        full_train = np.column_stack(
            [metadata_train, inner_round0_z, inner_terminal_z]
        )
        base_test = np.column_stack([metadata_test, round0_test_z])
        full_test = np.column_stack(
            [metadata_test, round0_test_z, terminal_test_z]
        )
        base_model = metadata_model(seed + 30000 + outer_index, meta_c)
        full_model = metadata_model(seed + 40000 + outer_index, meta_c)
        base_model.fit(base_train, y[train])
        full_model.fit(full_train, y[train])

        outputs["round0"][test] = round0_test_z
        outputs["terminal"][test] = terminal_test_z
        outputs["metadata_plus_round0"][test] = base_model.decision_function(
            base_test
        )
        outputs["metadata_plus_round0_plus_terminal"][test] = (
            full_model.decision_function(full_test)
        )
        fold_ids[test] = outer_index
        selected_row = next(
            row for row in selection_tables[outer_index] if row["layer"] == layer
        )
        fold_metrics.append(
            {
                "outer_fold": outer_index,
                "selected_layer": layer,
                "inner_mean_terminal_balanced_accuracy": selected_row[
                    "mean_balanced_accuracy"
                ],
                "inner_mean_terminal_auroc": selected_row["mean_auroc"],
                "n_train": int(len(train)),
                "n_test": int(len(test)),
                "n_test_tc": int(y[test].sum()),
                "n_test_fc": int(len(test) - y[test].sum()),
                "round0_auroc": safe_auc(y[test], round0_test_z),
                "terminal_auroc": safe_auc(y[test], terminal_test_z),
                "metadata_plus_round0_auroc": safe_auc(
                    y[test], outputs["metadata_plus_round0"][test]
                ),
                "metadata_plus_round0_plus_terminal_auroc": safe_auc(
                    y[test],
                    outputs["metadata_plus_round0_plus_terminal"][test],
                ),
                "metadata_feature_count": len(metadata_names),
                "metadata_preprocessing": prep,
            }
        )

    if any(not np.isfinite(values).all() for values in outputs.values()):
        raise AssertionError("Outer OOF predictions are incomplete")
    if np.any(fold_ids < 0):
        raise AssertionError("Outer fold assignment is incomplete")

    round0_aurocs = [row["round0_auroc"] for row in fold_metrics]
    terminal_aurocs = [row["terminal_auroc"] for row in fold_metrics]
    base_aurocs = [row["metadata_plus_round0_auroc"] for row in fold_metrics]
    full_aurocs = [
        row["metadata_plus_round0_plus_terminal_auroc"]
        for row in fold_metrics
    ]
    result = {
        "fold_metrics": fold_metrics,
        "round0_macro_mean_fold_auroc": float(np.mean(round0_aurocs)),
        "terminal_macro_mean_fold_auroc": float(np.mean(terminal_aurocs)),
        "metadata_plus_round0_macro_mean_fold_auroc": float(
            np.mean(base_aurocs)
        ),
        "metadata_plus_round0_plus_terminal_macro_mean_fold_auroc": float(
            np.mean(full_aurocs)
        ),
        "terminal_minus_round0": paired_fold_bootstrap(
            y,
            outputs["terminal"],
            outputs["round0"],
            fold_ids,
            n_boot,
            seed + 50000,
        ),
        "terminal_increment_beyond_metadata_and_round0": (
            paired_fold_bootstrap(
                y,
                outputs["metadata_plus_round0_plus_terminal"],
                outputs["metadata_plus_round0"],
                fold_ids,
                n_boot,
                seed + 60000,
            )
        ),
    }
    return result, {**outputs, "fold_ids": fold_ids}


def write_private_oof(
    path: Path,
    manifest: TemporalManifest,
    outputs: Mapping[str, np.ndarray],
) -> None:
    """Write restricted row-level output only when explicitly requested."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "run_id",
        "question_id",
        "true_label",
        "outer_fold",
        "round0_score",
        "terminal_score",
        "metadata_plus_round0_score",
        "metadata_plus_round0_plus_terminal_score",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, row in enumerate(manifest.rows):
            writer.writerow(
                {
                    "run_id": row.run_id,
                    "question_id": row.question_id,
                    "true_label": row.label,
                    "outer_fold": int(outputs["fold_ids"][index]),
                    "round0_score": float(outputs["round0"][index]),
                    "terminal_score": float(outputs["terminal"][index]),
                    "metadata_plus_round0_score": float(
                        outputs["metadata_plus_round0"][index]
                    ),
                    "metadata_plus_round0_plus_terminal_score": float(
                        outputs["metadata_plus_round0_plus_terminal"][index]
                    ),
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--private-oof-output", type=Path)
    parser.add_argument("--outer-folds", type=int, default=OUTER_FOLDS)
    parser.add_argument("--inner-folds", type=int, default=INNER_FOLDS)
    parser.add_argument("--n-layers", type=int, default=N_LAYERS)
    parser.add_argument("--n-boot", type=int, default=BOOTSTRAP_DEFAULT)
    parser.add_argument("--seed", type=int, default=SEED_DEFAULT)
    parser.add_argument("--C", type=float, default=C_DEFAULT)
    parser.add_argument("--metadata-C", type=float, default=META_C_DEFAULT)
    parser.add_argument("--n-jobs", type=int, default=5)
    args = parser.parse_args()

    started = time.perf_counter()
    runs_dir = args.repo / "data" / "baseline" / "runs"
    acts_dir = args.repo / "data" / "baseline" / "acts"
    manifest = build_temporal_manifest(
        runs_dir, acts_dir, n_layers=args.n_layers
    )
    y = manifest.y
    groups = manifest.groups
    splits = build_nested_splits(
        y,
        groups,
        n_outer=args.outer_folds,
        n_inner=args.inner_folds,
    )
    terminal_matrix = load_terminal_matrix(manifest)
    selected_layers, selection_tables = select_layers(
        terminal_matrix,
        y,
        splits,
        layers=range(manifest.n_layers),
        c_value=args.C,
        seed=args.seed,
        n_jobs=args.n_jobs,
    )
    round0_by_layer = load_selected_round0_layers(manifest, selected_layers)
    evaluation, private_outputs = evaluate_selected_layers(
        manifest,
        terminal_matrix,
        round0_by_layer,
        selected_layers,
        selection_tables,
        splits,
        c_value=args.C,
        meta_c=args.metadata_C,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    del terminal_matrix
    del round0_by_layer
    gc.collect()

    summary = {
        "schema_version": 1,
        "analysis": "fully_nested_round0_terminal_proposer",
        "analysis_status": "complete",
        "configuration": {
            "outer_folds": args.outer_folds,
            "inner_folds": args.inner_folds,
            "layers": list(range(manifest.n_layers)),
            "layer_selection_source": "terminal proposer activations",
            "layer_selection_scope": "outer-training partition only",
            "selection_primary_metric": "balanced_accuracy",
            "selection_secondary_metric": "AUROC",
            "tie_break_rule": TIE_BREAK_RULE,
            "probe_C": args.C,
            "metadata_stack_C": args.metadata_C,
            "class_weight": "balanced",
            "feature_scaling": "none for residual vectors; foldwise train-only imputation and z-scoring for metadata",
            "positive_class": "TC",
            "bootstrap_resamples": args.n_boot,
            "bootstrap_unit": (
                "outer-test rows resampled within fold; identical to question-"
                "group resampling in this cohort because every group is singleton"
            ),
            "seed": args.seed,
        },
        "cohort": manifest.audit,
        "layer_selection": {
            "selected_layers": selected_layers,
            "inner_aggregate_tables_by_outer_fold": selection_tables,
        },
        "results": evaluation,
        "provenance": {
            "analysis_code_sha256": sha256_file(Path(__file__)),
            "python": sys.version.split()[0],
            "packages": {
                "numpy": package_version("numpy"),
                "scikit-learn": package_version("scikit-learn"),
                "scipy": package_version("scipy"),
                "joblib": package_version("joblib"),
                "threadpoolctl": package_version("threadpoolctl"),
                "psutil": package_version("psutil"),
            },
        },
        "runtime_seconds": time.perf_counter() - started,
        "privacy": {
            "restricted_content_written": False,
            "row_level_labels_written_to_summary": False,
            "row_level_predictions_written_to_summary": False,
            "private_oof_written": args.private_oof_output is not None,
        },
        "scientific_scope": (
            "This evaluates terminal incremental label information under "
            "training-confined proposer-layer selection. It does not isolate "
            "interaction from answer-content changes or establish model use."
        ),
    }
    atomic_write_json(args.output, summary)
    if args.private_oof_output is not None:
        write_private_oof(args.private_oof_output, manifest, private_outputs)


if __name__ == "__main__":
    main()

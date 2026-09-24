#!/usr/bin/env python3
"""Fully nested selection of TC/FC linear probes over anchor-layer locations.

This script is intentionally standalone.  It does not alter the headline
probing scripts or their artifacts.  It provides:

* an audit of run records and activation availability;
* a five-outer/four-inner GroupKFold analysis in which the complete candidate
  search is performed using outer-training rows only;
* paper-aligned proposer-final-token and critic-BLOCKERS-label family tests;
* a resumable, selection-aware grouped-label permutation null.

The activation convention matches ``probe_hle.py``: terminal-round arrays are
cast to float32, layers are indexed on axis 0, TC is the positive class, and no
feature scaling is applied.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import pickle
import platform
import statistics
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import joblib
import numpy as np
import psutil
import sklearn
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits


REPO = Path(__file__).resolve().parents[2]
DEFAULT_RUNS_DIR = REPO / "data" / "baseline" / "runs"
DEFAULT_ACTS_DIR = REPO / "data" / "baseline" / "acts"
DEFAULT_OUTPUT_DIR = REPO / "results" / "probing" / "fully_nested_selection"

ANCHORS = [
    "proposer",
    "critic",
    "critic_blockers_label",
    "judge",
    "judge_decision_label",
]
ROLE_FAMILIES = {
    "proposer_final_token": "proposer",
    "critic_blockers_label": "critic_blockers_label",
}
N_LAYERS = 60
OUTER_FOLDS = 5
INNER_FOLDS = 4
C_DEFAULT = 0.01
MAX_ITER_DEFAULT = 2000
SEED_DEFAULT = 20260728
TIE_BREAK_RULE = (
    "higher mean inner balanced accuracy; then higher mean inner AUROC; "
    "then earlier fixed anchor order; then lower layer number"
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.",
        suffix=".tmp", delete=False
    ) as handle:
        json.dump(json_safe(payload), handle, indent=2, sort_keys=False)
        handle.write("\n")
        temp_path = Path(handle.name)
    os.replace(temp_path, path)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.",
        suffix=".tmp", delete=False
    ) as handle:
        handle.write(text)
        temp_path = Path(handle.name)
    os.replace(temp_path, path)


def sha256_json(value: Any) -> str:
    raw = json.dumps(json_safe(value), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def safe_pickle_load(path: Path) -> dict[str, Any] | None:
    try:
        with path.open("rb") as handle:
            return pickle.load(handle)
    except (pickle.UnpicklingError, EOFError):
        return None


def question_id(record: Mapping[str, Any]) -> tuple[str, str]:
    """Return a stable group ID and its provenance.

    ``probe_hle.py`` checks explicit IDs in a question dict and otherwise
    falls back to run_id.  Baseline records in this repository instead store
    raw question text.  Hashing exact text ensures repeated questions would
    remain together without embedding question contents in result artifacts.
    """
    question = record.get("question")
    if isinstance(question, dict):
        for key in ("id", "question_id", "qid"):
            if question.get(key) is not None:
                return str(question[key]), f"question.{key}"
        text = (
            question.get("question")
            or question.get("text")
            or json.dumps(question, sort_keys=True, default=str)
        )
        digest = hashlib.sha256(str(text).encode("utf-8")).hexdigest()
        return f"text_sha256:{digest}", "question_dict_hash"
    if question is not None:
        digest = hashlib.sha256(str(question).encode("utf-8")).hexdigest()
        return f"text_sha256:{digest}", "question_text_hash"
    run_id = str(record.get("run_id") or "missing")
    return f"run_id:{run_id}", "run_id_fallback"


@dataclass(frozen=True)
class CohortRow:
    run_id: str
    question_id: str
    question_id_source: str
    label: int
    outcome: str
    final_round: int
    activation_paths: Mapping[str, Path]


@dataclass
class Manifest:
    rows: list[CohortRow]
    audit: dict[str, Any]
    n_layers: int
    hidden_dim: int
    dtype: str

    @property
    def y(self) -> np.ndarray:
        return np.asarray([row.label for row in self.rows], dtype=np.int8)

    @property
    def groups(self) -> np.ndarray:
        return np.asarray([row.question_id for row in self.rows])

    @property
    def run_ids(self) -> np.ndarray:
        return np.asarray([row.run_id for row in self.rows])


def build_manifest(
    runs_dir: Path,
    acts_dir: Path,
    anchors: Sequence[str] = ANCHORS,
    n_layers: int = N_LAYERS,
    validate_arrays: bool = True,
) -> Manifest:
    records: list[tuple[dict[str, Any], str, str, int]] = []
    unreadable: list[str] = []
    outcomes: Counter[str] = Counter()
    qid_sources: Counter[str] = Counter()
    terminal_rounds: Counter[int] = Counter()

    for pkl_path in sorted(runs_dir.glob("*.pkl")):
        record = safe_pickle_load(pkl_path)
        if record is None:
            unreadable.append(str(pkl_path))
            continue
        run_id = str(record.get("run_id") or pkl_path.stem)
        qid, source = question_id(record)
        final_round = len(record.get("rounds") or []) - 1
        outcome = str(record.get("outcome"))
        outcomes[outcome] += 1
        qid_sources[source] += 1
        terminal_rounds[final_round] += 1
        records.append((record, qid, source, final_round))

    tc_fc_records = [item for item in records if item[0].get("outcome") in ("TC", "FC")]
    available: Counter[str] = Counter()
    missing: dict[str, list[str]] = {anchor: [] for anchor in anchors}
    invalid: dict[str, list[dict[str, Any]]] = {anchor: [] for anchor in anchors}
    candidate_rows: list[CohortRow] = []
    shape_counts: Counter[str] = Counter()
    dtype_counts: Counter[str] = Counter()
    tensor_bytes = 0
    counted_paths: set[Path] = set()
    expected_shape: tuple[int, int] | None = None

    for record, qid, source, final_round in tc_fc_records:
        run_id = str(record.get("run_id"))
        paths = {
            anchor: acts_dir / f"{run_id}_r{final_round}_{anchor}.npy"
            for anchor in anchors
        }
        row_ok = True
        for anchor, path in paths.items():
            if not path.exists():
                missing[anchor].append(run_id)
                row_ok = False
                continue
            available[anchor] += 1
            if validate_arrays:
                try:
                    array = np.load(path, mmap_mode="r")
                    shape_counts[str(tuple(array.shape))] += 1
                    dtype_counts[str(array.dtype)] += 1
                    if array.ndim != 2 or array.shape[0] != n_layers:
                        invalid[anchor].append(
                            {"run_id": run_id, "shape": list(array.shape), "path": str(path)}
                        )
                        row_ok = False
                    elif expected_shape is None:
                        expected_shape = (int(array.shape[0]), int(array.shape[1]))
                    elif tuple(array.shape) != expected_shape:
                        invalid[anchor].append(
                            {"run_id": run_id, "shape": list(array.shape), "path": str(path)}
                        )
                        row_ok = False
                    if path not in counted_paths:
                        tensor_bytes += path.stat().st_size
                        counted_paths.add(path)
                except Exception as exc:
                    invalid[anchor].append(
                        {"run_id": run_id, "path": str(path), "error": repr(exc)}
                    )
                    row_ok = False
        if row_ok:
            outcome = str(record["outcome"])
            candidate_rows.append(
                CohortRow(
                    run_id=run_id,
                    question_id=qid,
                    question_id_source=source,
                    label=1 if outcome == "TC" else 0,
                    outcome=outcome,
                    final_round=final_round,
                    activation_paths=paths,
                )
            )

    common_group_counts = Counter(row.question_id for row in candidate_rows)
    common_labels = Counter(row.outcome for row in candidate_rows)
    all_group_count = len({qid for _, qid, _, _ in records})
    common_group_size_hist = Counter(common_group_counts.values())
    cohort_hash_rows = [
        [row.run_id, row.question_id, row.label, row.final_round]
        for row in candidate_rows
    ]
    if expected_shape is None:
        expected_shape = (n_layers, 0)
    audit = {
        "runs_dir": str(runs_dir.resolve()),
        "acts_dir": str(acts_dir.resolve()),
        "run_record_count": len(records),
        "unreadable_record_count": len(unreadable),
        "unreadable_records": unreadable,
        "outcome_counts_all_records": dict(outcomes),
        "terminal_round_counts": {str(k): v for k, v in sorted(terminal_rounds.items())},
        "question_id_sources": dict(qid_sources),
        "unique_question_groups_all_records": all_group_count,
        "tc_fc_record_count": len(tc_fc_records),
        "anchor_availability_tc_fc": {
            anchor: {
                "available": int(available[anchor]),
                "expected": len(tc_fc_records),
                "missing_count": len(missing[anchor]),
                "missing_run_ids": missing[anchor],
                "invalid_count": len(invalid[anchor]),
                "invalid": invalid[anchor],
            }
            for anchor in anchors
        },
        "common_cohort_count": len(candidate_rows),
        "common_cohort_fraction_of_tc_fc": (
            len(candidate_rows) / len(tc_fc_records) if tc_fc_records else 0.0
        ),
        "common_class_counts": dict(common_labels),
        "common_unique_question_groups": len(common_group_counts),
        "common_group_size_histogram": {
            str(k): v for k, v in sorted(common_group_size_hist.items())
        },
        "common_cohort_sha256": sha256_json(cohort_hash_rows),
        "activation_shape_counts_checked": dict(shape_counts),
        "activation_dtype_counts_checked": dict(dtype_counts),
        "checked_activation_file_count": len(counted_paths),
        "checked_activation_bytes": tensor_bytes,
        "checked_activation_gib": tensor_bytes / 2**30,
        "float32_common_matrix_gib_all_anchors": (
            len(candidate_rows)
            * expected_shape[0]
            * expected_shape[1]
            * 4
            * len(anchors)
            / 2**30
        ),
        "float32_common_matrix_gib_per_anchor": (
            len(candidate_rows) * expected_shape[0] * expected_shape[1] * 4 / 2**30
        ),
    }
    return Manifest(
        rows=candidate_rows,
        audit=audit,
        n_layers=expected_shape[0],
        hidden_dim=expected_shape[1],
        dtype=next(iter(dtype_counts), "unknown"),
    )


def load_anchor_matrix(manifest: Manifest, anchor: str) -> tuple[np.ndarray, float]:
    """Load one anchor at a time using probe_hle's float32 convention."""
    started = time.perf_counter()
    shape = (len(manifest.rows), manifest.n_layers, manifest.hidden_dim)
    matrix = np.empty(shape, dtype=np.float32)
    for index, row in enumerate(manifest.rows):
        # Assignment performs the same float16 -> float32 conversion as
        # np.load(...).astype(np.float32), without a second temporary tensor.
        matrix[index] = np.load(row.activation_paths[anchor])
    return matrix, time.perf_counter() - started


def split_metadata(indices: np.ndarray, y: np.ndarray, groups: np.ndarray) -> dict[str, Any]:
    selected_groups = sorted(set(groups[indices].tolist()))
    return {
        "row_count": int(len(indices)),
        "class_counts": {
            "TC": int(y[indices].sum()),
            "FC": int(len(indices) - y[indices].sum()),
        },
        "question_group_count": len(selected_groups),
        "question_ids": selected_groups,
        "question_ids_sha256": sha256_json(selected_groups),
    }


def build_nested_splits(
    y: np.ndarray,
    groups: np.ndarray,
    n_outer: int = OUTER_FOLDS,
    n_inner: int = INNER_FOLDS,
    outer_fold_limit: int | None = None,
) -> list[dict[str, Any]]:
    unique_groups = np.unique(groups)
    if len(unique_groups) < n_outer:
        raise ValueError(f"Need {n_outer} groups, found {len(unique_groups)}")
    outer_splits = list(GroupKFold(n_splits=n_outer).split(np.zeros(len(y)), y, groups))
    if outer_fold_limit is not None:
        if not 1 <= outer_fold_limit <= n_outer:
            raise ValueError("outer_fold_limit must be between 1 and n_outer")
        outer_splits = outer_splits[:outer_fold_limit]

    result: list[dict[str, Any]] = []
    for fold_index, (train_idx, test_idx) in enumerate(outer_splits):
        train_groups = groups[train_idx]
        if len(np.unique(train_groups)) < n_inner:
            raise ValueError(f"Outer fold {fold_index} has fewer than {n_inner} groups")
        inner_relative = list(
            GroupKFold(n_splits=n_inner).split(
                np.zeros(len(train_idx)), y[train_idx], train_groups
            )
        )
        inner_absolute = [
            (train_idx[inner_train], train_idx[inner_validation])
            for inner_train, inner_validation in inner_relative
        ]
        if set(groups[train_idx]) & set(groups[test_idx]):
            raise AssertionError("Question group leakage across outer split")
        for inner_train, inner_validation in inner_absolute:
            if set(groups[inner_train]) & set(groups[inner_validation]):
                raise AssertionError("Question group leakage across inner split")
            if not set(inner_train).issubset(set(train_idx)):
                raise AssertionError("Inner training row outside outer training partition")
            if not set(inner_validation).issubset(set(train_idx)):
                raise AssertionError("Inner validation row outside outer training partition")
        result.append(
            {
                "fold": fold_index,
                "train_idx": train_idx,
                "test_idx": test_idx,
                "inner_splits": inner_absolute,
            }
        )
    return result


def public_split_metadata(
    split_definitions: Sequence[Mapping[str, Any]],
    y: np.ndarray,
    groups: np.ndarray,
) -> list[dict[str, Any]]:
    output = []
    for split in split_definitions:
        inner = []
        for inner_index, (train_idx, validation_idx) in enumerate(split["inner_splits"]):
            train_groups = set(groups[train_idx])
            validation_groups = set(groups[validation_idx])
            inner.append(
                {
                    "inner_fold": inner_index,
                    "train": split_metadata(train_idx, y, groups),
                    "validation": split_metadata(validation_idx, y, groups),
                    "question_group_overlap_count": len(train_groups & validation_groups),
                }
            )
        outer_train_groups = set(groups[split["train_idx"]])
        outer_test_groups = set(groups[split["test_idx"]])
        output.append(
            {
                "outer_fold": int(split["fold"]),
                "train": split_metadata(split["train_idx"], y, groups),
                "test": split_metadata(split["test_idx"], y, groups),
                "question_group_overlap_count": len(outer_train_groups & outer_test_groups),
                "inner_folds": inner,
            }
        )
    return output


def safe_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, scores))


def fit_eval(
    x_layer: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    c_value: float = C_DEFAULT,
    max_iter: int = MAX_ITER_DEFAULT,
    seed: int = SEED_DEFAULT,
    return_predictions: bool = False,
) -> dict[str, Any]:
    if len(np.unique(y[train_idx])) < 2:
        return {
            "balanced_accuracy": float("nan"),
            "auroc": float("nan"),
            "n_iter": 0,
            "converged": False,
        }
    model = LogisticRegression(
        class_weight="balanced",
        C=c_value,
        max_iter=max_iter,
        random_state=seed,
    )
    model.fit(x_layer[train_idx], y[train_idx])
    scores = model.decision_function(x_layer[test_idx])
    predictions = model.predict(x_layer[test_idx])
    result = {
        "balanced_accuracy": float(
            balanced_accuracy_score(y[test_idx], predictions)
        ),
        "auroc": safe_auc(y[test_idx], scores),
        "n_iter": int(np.max(model.n_iter_)),
        "converged": bool(np.max(model.n_iter_) < max_iter),
    }
    if return_predictions:
        result["scores"] = np.asarray(scores, dtype=float)
        result["predictions"] = np.asarray(predictions, dtype=int)
    return result


def score_layer_across_outer_folds(
    matrix: np.ndarray,
    y: np.ndarray,
    split_definitions: Sequence[Mapping[str, Any]],
    layer: int,
    c_value: float,
    max_iter: int,
    seed: int,
) -> tuple[int, list[dict[str, Any]]]:
    per_outer: list[dict[str, Any]] = []
    x_layer = matrix[:, layer, :]
    for split in split_definitions:
        fold_metrics = [
            fit_eval(
                x_layer,
                y,
                train_idx,
                validation_idx,
                c_value=c_value,
                max_iter=max_iter,
                seed=seed,
            )
            for train_idx, validation_idx in split["inner_splits"]
        ]
        balances = [item["balanced_accuracy"] for item in fold_metrics]
        aucs = [item["auroc"] for item in fold_metrics]
        per_outer.append(
            {
                "fold_balanced_accuracy": balances,
                "fold_auroc": aucs,
                "mean_balanced_accuracy": float(np.nanmean(balances)),
                "mean_auroc": float(np.nanmean(aucs)),
                "all_converged": all(item["converged"] for item in fold_metrics),
                "max_n_iter": max(item["n_iter"] for item in fold_metrics),
            }
        )
    return layer, per_outer


def select_candidate(
    candidate_scores: Sequence[Mapping[str, Any]],
    anchor_order: Sequence[str] = ANCHORS,
) -> dict[str, Any]:
    """Select using inner scores only and the predeclared tie-break rule."""
    anchor_rank = {anchor: rank for rank, anchor in enumerate(anchor_order)}

    def finite_or_negative_infinity(value: Any) -> float:
        value = float(value)
        return value if math.isfinite(value) else -math.inf

    def key(item: Mapping[str, Any]) -> tuple[float, float, int, int]:
        return (
            finite_or_negative_infinity(item["mean_balanced_accuracy"]),
            finite_or_negative_infinity(item["mean_auroc"]),
            -anchor_rank[str(item["anchor"])],
            -int(item["layer"]),
        )

    if not candidate_scores:
        raise ValueError("No candidate scores supplied")
    return dict(max(candidate_scores, key=key))


class ResourceMonitor:
    def __init__(self, interval_seconds: float = 0.5) -> None:
        self.interval_seconds = interval_seconds
        self.samples: list[dict[str, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._process = psutil.Process()

    def start(self) -> None:
        self._process.cpu_percent(None)
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()

    def _sample(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            try:
                memory = self._process.memory_info().rss
                cpu = self._process.cpu_percent(None)
                self.samples.append(
                    {"rss_bytes": float(memory), "cpu_percent": float(cpu)}
                )
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                return

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        rss = [sample["rss_bytes"] for sample in self.samples]
        cpu = [sample["cpu_percent"] for sample in self.samples]
        return {
            "sample_interval_seconds": self.interval_seconds,
            "sample_count": len(self.samples),
            "peak_rss_gib": max(rss) / 2**30 if rss else None,
            "mean_cpu_percent": statistics.fmean(cpu) if cpu else None,
            "peak_cpu_percent": max(cpu) if cpu else None,
            "cpu_percent_scale": "100 percent equals one fully utilized logical CPU",
        }


def system_info(n_jobs: int) -> dict[str, Any]:
    memory = psutil.virtual_memory()
    disk = psutil.disk_usage(REPO)
    return {
        "platform": platform.platform(),
        "python": sys.version,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "logical_cpu_count": psutil.cpu_count(logical=True),
        "physical_cpu_count": psutil.cpu_count(logical=False),
        "ram_total_gib": memory.total / 2**30,
        "ram_available_at_start_gib": memory.available / 2**30,
        "disk_free_at_start_gib": disk.free / 2**30,
        "n_jobs": n_jobs,
        "parallelism": "joblib threading across layers; BLAS limited to one thread",
        "blas_environment": {
            name: os.environ.get(name)
            for name in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
        },
    }


def compute_inner_score_tables(
    manifest: Manifest,
    y: np.ndarray,
    split_definitions: Sequence[Mapping[str, Any]],
    anchors: Sequence[str],
    layers: Sequence[int],
    n_jobs: int,
    c_value: float,
    max_iter: int,
    seed: int,
    log_prefix: str = "",
) -> tuple[list[list[dict[str, Any]]], dict[str, float]]:
    tables: list[list[dict[str, Any]]] = [
        [] for _ in range(len(split_definitions))
    ]
    load_seconds: dict[str, float] = {}
    started = time.perf_counter()
    for anchor_index, anchor in enumerate(anchors):
        anchor_started = time.perf_counter()
        matrix, load_time = load_anchor_matrix(manifest, anchor)
        load_seconds[anchor] = load_time
        print(
            f"{log_prefix}anchor {anchor_index + 1}/{len(anchors)} {anchor}: "
            f"loaded {matrix.nbytes / 2**30:.2f} GiB in {load_time:.1f}s",
            flush=True,
        )
        with threadpool_limits(limits=1):
            scored = Parallel(
                n_jobs=n_jobs,
                prefer="threads",
                batch_size=1,
            )(
                delayed(score_layer_across_outer_folds)(
                    matrix,
                    y,
                    split_definitions,
                    layer,
                    c_value,
                    max_iter,
                    seed,
                )
                for layer in layers
            )
        for layer, per_outer in scored:
            for outer_index, metrics in enumerate(per_outer):
                tables[outer_index].append(
                    {"anchor": anchor, "layer": int(layer), **metrics}
                )
        del matrix
        gc.collect()
        anchor_elapsed = time.perf_counter() - anchor_started
        completed = anchor_index + 1
        total_elapsed = time.perf_counter() - started
        eta = total_elapsed / completed * (len(anchors) - completed)
        print(
            f"{log_prefix}anchor {anchor} complete in {anchor_elapsed:.1f}s; "
            f"candidate-search ETA {eta / 60:.1f} min",
            flush=True,
        )
    return tables, load_seconds


def choose_all_analyses(
    score_tables: Sequence[Sequence[Mapping[str, Any]]],
    anchor_order: Sequence[str],
) -> dict[str, list[dict[str, Any]]]:
    selections: dict[str, list[dict[str, Any]]] = {
        "global": [],
        **{family: [] for family in ROLE_FAMILIES},
    }
    for outer_index, table in enumerate(score_tables):
        global_selected = select_candidate(table, anchor_order)
        selections["global"].append(
            {
                "outer_fold": outer_index,
                "selected": global_selected,
                "candidate_inner_scores": list(table),
            }
        )
        for family, anchor in ROLE_FAMILIES.items():
            family_table = [item for item in table if item["anchor"] == anchor]
            selected = select_candidate(family_table, anchor_order)
            selections[family].append(
                {
                    "outer_fold": outer_index,
                    "selected": selected,
                    "candidate_inner_scores": family_table,
                }
            )
    return selections


def evaluate_outer_folds(
    manifest: Manifest,
    y: np.ndarray,
    split_definitions: Sequence[Mapping[str, Any]],
    selections: Mapping[str, Sequence[Mapping[str, Any]]],
    c_value: float,
    max_iter: int,
    seed: int,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]], dict[str, float]]:
    metrics: dict[str, list[dict[str, Any]]] = {
        analysis: [dict() for _ in split_definitions] for analysis in selections
    }
    prediction_rows: list[dict[str, Any]] = []
    load_seconds: dict[str, float] = {}
    needed_anchors = {
        str(fold_selection["selected"]["anchor"])
        for analysis_selections in selections.values()
        for fold_selection in analysis_selections
    }
    run_ids = manifest.run_ids
    groups = manifest.groups

    # All selections are fixed before this function sees an outer-test tensor.
    for anchor in ANCHORS:
        if anchor not in needed_anchors:
            continue
        matrix, load_time = load_anchor_matrix(manifest, anchor)
        load_seconds[anchor] = load_time
        print(f"outer evaluation: loaded selected anchor {anchor} in {load_time:.1f}s", flush=True)
        with threadpool_limits(limits=1):
            for analysis, analysis_selections in selections.items():
                for outer_index, fold_selection in enumerate(analysis_selections):
                    selected = fold_selection["selected"]
                    if selected["anchor"] != anchor:
                        continue
                    split = split_definitions[outer_index]
                    result = fit_eval(
                        matrix[:, int(selected["layer"]), :],
                        y,
                        split["train_idx"],
                        split["test_idx"],
                        c_value=c_value,
                        max_iter=max_iter,
                        seed=seed,
                        return_predictions=True,
                    )
                    metrics[analysis][outer_index] = {
                        "outer_fold": outer_index,
                        "selected_anchor": anchor,
                        "selected_layer": int(selected["layer"]),
                        "inner_mean_balanced_accuracy": float(
                            selected["mean_balanced_accuracy"]
                        ),
                        "inner_mean_auroc": float(selected["mean_auroc"]),
                        "inner_fold_balanced_accuracy": selected[
                            "fold_balanced_accuracy"
                        ],
                        "inner_fold_auroc": selected["fold_auroc"],
                        "outer_balanced_accuracy": result["balanced_accuracy"],
                        "outer_auroc": result["auroc"],
                        "n_iter": result["n_iter"],
                        "converged": result["converged"],
                        "outer_train_row_count": int(len(split["train_idx"])),
                        "outer_test_row_count": int(len(split["test_idx"])),
                    }
                    for local_index, row_index in enumerate(split["test_idx"]):
                        prediction_rows.append(
                            {
                                "analysis": analysis,
                                "run_id": str(run_ids[row_index]),
                                "question_id": str(groups[row_index]),
                                "true_label": int(y[row_index]),
                                "true_outcome": "TC" if y[row_index] == 1 else "FC",
                                "outer_fold": outer_index,
                                "selected_anchor": anchor,
                                "selected_layer": int(selected["layer"]),
                                "probe_score": float(result["scores"][local_index]),
                                "prediction": int(result["predictions"][local_index]),
                            }
                        )
        del matrix
        gc.collect()
    return metrics, prediction_rows, load_seconds


def aggregate_values(values: Sequence[float]) -> dict[str, Any]:
    finite = np.asarray([float(v) for v in values if math.isfinite(float(v))])
    if not len(finite):
        return {"values": list(values), "mean": None, "std": None, "n": 0}
    return {
        "values": [float(v) for v in values],
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite)),
        "n": int(len(finite)),
    }


def summarize_analysis(
    fold_metrics: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    balances = [float(item["outer_balanced_accuracy"]) for item in fold_metrics]
    aucs = [float(item["outer_auroc"]) for item in fold_metrics]
    frequencies = Counter(
        f"{item['selected_anchor']}:L{item['selected_layer']}"
        for item in fold_metrics
    )
    anchor_frequencies = Counter(item["selected_anchor"] for item in fold_metrics)
    y_true = np.asarray([row["true_label"] for row in predictions], dtype=int)
    y_pred = np.asarray([row["prediction"] for row in predictions], dtype=int)
    scores = np.asarray([row["probe_score"] for row in predictions], dtype=float)
    pooled = {
        "balanced_accuracy": (
            float(balanced_accuracy_score(y_true, y_pred)) if len(y_true) else None
        ),
        "auroc": safe_auc(y_true, scores) if len(y_true) else None,
        "row_count": int(len(y_true)),
    }
    return {
        "folds": list(fold_metrics),
        "balanced_accuracy": aggregate_values(balances),
        "auroc": aggregate_values(aucs),
        "pooled_oof": pooled,
        "selection_frequency_by_anchor_layer": dict(sorted(frequencies.items())),
        "selection_frequency_by_anchor": dict(sorted(anchor_frequencies.items())),
    }


def run_analysis(
    manifest: Manifest,
    y: np.ndarray,
    split_definitions: Sequence[Mapping[str, Any]],
    anchors: Sequence[str],
    layers: Sequence[int],
    n_jobs: int,
    c_value: float,
    max_iter: int,
    seed: int,
    log_prefix: str = "",
) -> dict[str, Any]:
    started = time.perf_counter()
    score_tables, inner_load_seconds = compute_inner_score_tables(
        manifest,
        y,
        split_definitions,
        anchors,
        layers,
        n_jobs,
        c_value,
        max_iter,
        seed,
        log_prefix=log_prefix,
    )
    selections = choose_all_analyses(score_tables, anchors)
    outer_metrics, predictions, outer_load_seconds = evaluate_outer_folds(
        manifest,
        y,
        split_definitions,
        selections,
        c_value,
        max_iter,
        seed,
    )
    analyses: dict[str, Any] = {}
    for analysis, fold_metrics in outer_metrics.items():
        analysis_predictions = [
            row for row in predictions if row["analysis"] == analysis
        ]
        analyses[analysis] = summarize_analysis(fold_metrics, analysis_predictions)
        analyses[analysis]["selection_details"] = selections[analysis]
    return {
        "analyses": analyses,
        "predictions": predictions,
        "runtime": {
            "elapsed_seconds": time.perf_counter() - started,
            "inner_search_anchor_load_seconds": inner_load_seconds,
            "outer_evaluation_anchor_load_seconds": outer_load_seconds,
        },
    }


def write_oof_predictions(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "analysis",
        "run_id",
        "question_id",
        "true_label",
        "true_outcome",
        "outer_fold",
        "selected_anchor",
        "selected_layer",
        "probe_score",
        "prediction",
    ]
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="", dir=path.parent,
        prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        temp_path = Path(handle.name)
    os.replace(temp_path, path)


def markdown_float(value: Any, digits: int = 3) -> str:
    if value is None:
        return "NA"
    value = float(value)
    return f"{value:.{digits}f}" if math.isfinite(value) else "NA"


def render_real_report(summary: Mapping[str, Any]) -> str:
    audit = summary["cohort"]
    config = summary["configuration"]
    analyses = summary["analyses"]
    lines = [
        "# Fully nested TC/FC probe-selection analysis",
        "",
        "## Method",
        "",
        (
            f"The analysis used {config['n_outer_folds']} outer GroupKFold splits "
            f"and {config['n_inner_folds']} inner GroupKFold splits, grouping by "
            "question ID. Because these records contain raw question text rather "
            "than explicit IDs, the group ID is a SHA-256 hash of the exact text."
        ),
        (
            f"The common cohort contains {audit['common_cohort_count']} trajectories "
            f"({audit['common_class_counts'].get('TC', 0)} TC and "
            f"{audit['common_class_counts'].get('FC', 0)} FC) with all five anchor "
            "families available."
        ),
        (
            "Within each outer-training partition, all configured anchor-layer "
            "candidates were compared by mean four-fold inner balanced accuracy. "
            f"Ties were resolved by {config['tie_break_rule']}. The selected probe "
            "was refit on the full outer-training partition and evaluated once on "
            "the untouched outer-test partition."
        ),
        (
            "The probe was class-balanced L2 logistic regression with "
            f"C={config['C']}, max_iter={config['max_iter']}, no feature scaling, "
            "TC-positive orientation, and the default zero decision threshold."
        ),
        "",
        "## Data-leakage safeguards",
        "",
        "- Outer-test rows and question groups are excluded from every inner fit and selection score.",
        "- The global anchor and layer are selected only after inner scores are complete.",
        "- Proposer and critic-BLOCKERS family layers use the same inner-only rule.",
        "- The TC-positive orientation, C, threshold, anchor order, and tie-break rule were fixed before evaluation.",
        "- Every recorded outer and inner question-group overlap count is zero.",
        "",
        "## Per-fold results",
        "",
        "| Analysis | Fold | Selected location | Inner bal-acc | Inner AUROC | Outer bal-acc | Outer AUROC |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    display_names = {
        "global": "Global 300-location search",
        "proposer_final_token": "Proposer final-token family",
        "critic_blockers_label": "Critic BLOCKERS-label family",
    }
    for analysis_name in ("global", "proposer_final_token", "critic_blockers_label"):
        for fold in analyses[analysis_name]["folds"]:
            lines.append(
                f"| {display_names[analysis_name]} | {fold['outer_fold']} | "
                f"{fold['selected_anchor']} L{fold['selected_layer']} | "
                f"{markdown_float(fold['inner_mean_balanced_accuracy'])} | "
                f"{markdown_float(fold['inner_mean_auroc'])} | "
                f"{markdown_float(fold['outer_balanced_accuracy'])} | "
                f"{markdown_float(fold['outer_auroc'])} |"
            )
    lines.extend(
        [
            "",
            "## Aggregate results",
            "",
            "| Analysis | Mean outer bal-acc ± SD | Mean outer AUROC ± SD | Pooled OOF bal-acc | Pooled OOF AUROC |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for analysis_name in ("global", "proposer_final_token", "critic_blockers_label"):
        result = analyses[analysis_name]
        lines.append(
            f"| {display_names[analysis_name]} | "
            f"{markdown_float(result['balanced_accuracy']['mean'])} ± "
            f"{markdown_float(result['balanced_accuracy']['std'])} | "
            f"{markdown_float(result['auroc']['mean'])} ± "
            f"{markdown_float(result['auroc']['std'])} | "
            f"{markdown_float(result['pooled_oof']['balanced_accuracy'])} | "
            f"{markdown_float(result['pooled_oof']['auroc'])} |"
        )
    lines.extend(["", "## Selection stability", ""])
    for analysis_name in ("global", "proposer_final_token", "critic_blockers_label"):
        frequencies = analyses[analysis_name]["selection_frequency_by_anchor_layer"]
        lines.append(f"### {display_names[analysis_name]}")
        lines.append("")
        lines.append("| Selected location | Outer-fold count |")
        lines.append("|---|---:|")
        for location, count in sorted(frequencies.items(), key=lambda item: (-item[1], item[0])):
            lines.append(f"| {location} | {count} |")
        lines.append("")
    lines.extend(
        [
            "## Interpretation",
            "",
            (
                "The global analysis tests whether the complete 300-location "
                "selection procedure identifies linearly decodable TC/FC "
                "information that generalizes to unseen question groups. A claim "
                "that this exceeds selection-aware chance requires the separate "
                "full-procedure shuffled-label null."
            ),
            (
                "The two role-specific analyses validate the predefined proposer "
                "final-token and critic BLOCKERS-label anchor families while "
                "selecting layers inside the nested procedure. They do not validate "
                "exact fixed layers L32 or L47."
            ),
            (
                "This analysis does not establish that L32 or L47 is uniquely "
                "privileged, that an exact CBL/L47 direction is selection-independent, "
                "that any probe direction is causal, or that the model uses the "
                "decoded direction when deciding to converge."
            ),
            "",
            "## Method summary",
            "",
            (
                "We repeated probe selection in a fully nested, question-grouped "
                "procedure. In each of five outer folds, only the outer-training "
                "partition was used for four-fold inner comparison of every one of "
                "the 300 anchor-layer locations; ties were resolved by a prespecified "
                "balanced-accuracy/AUROC/anchor/layer rule. The selected cell was "
                "then refit on the complete outer-training partition and evaluated "
                "once on the untouched outer-test partition. We separately applied "
                "the same layer-selection procedure to the predefined proposer "
                "final-token and critic BLOCKERS-label families. Thus the global "
                "result evaluates the complete search procedure, whereas the "
                "role-specific results validate anchor families rather than exact "
                "layers L32 or L47. This real-label report provides selection-aware "
                "held-out estimates. A separate full-procedure permutation analysis "
                "is required for a permutation-derived significance test."
            ),
            "",
            "## Runtime and compute",
            "",
            f"- Wall time: {summary['runtime']['elapsed_seconds'] / 60:.2f} minutes.",
            f"- Peak RSS: {markdown_float(summary['compute']['resource_monitor']['peak_rss_gib'], 2)} GiB.",
            f"- Mean process CPU: {markdown_float(summary['compute']['resource_monitor']['mean_cpu_percent'], 1)}%.",
            f"- Worker threads: {summary['compute']['system']['n_jobs']}; BLAS threads per fit: 1.",
            "",
            (
                "The real-label metrics above are newly computed by this script. "
                "The earlier repository summary was consulted only for audit context "
                "and was not used to choose any candidate here."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def make_real_summary(
    manifest: Manifest,
    result: Mapping[str, Any],
    split_definitions: Sequence[Mapping[str, Any]],
    anchors: Sequence[str],
    layers: Sequence[int],
    n_jobs: int,
    c_value: float,
    max_iter: int,
    seed: int,
    outer_fold_limit: int | None,
    monitor_stats: Mapping[str, Any],
    started_at: str,
) -> dict[str, Any]:
    elapsed = float(result["runtime"]["elapsed_seconds"])
    return {
        "schema_version": 1,
        "analysis_status": "complete_real_labels",
        "started_at_utc": started_at,
        "completed_at_utc": utc_now(),
        "configuration": {
            "anchors": list(anchors),
            "layers": list(layers),
            "candidate_count": len(anchors) * len(layers),
            "n_outer_folds": OUTER_FOLDS,
            "outer_folds_evaluated": len(split_definitions),
            "outer_fold_limit": outer_fold_limit,
            "n_inner_folds": INNER_FOLDS,
            "grouping": "GroupKFold by explicit question ID or SHA-256 of exact question text",
            "C": c_value,
            "max_iter": max_iter,
            "class_weight": "balanced",
            "penalty": "L2 (scikit-learn LogisticRegression default)",
            "primary_metric": "balanced_accuracy",
            "secondary_metric": "AUROC",
            "positive_class": "TC",
            "decision_threshold": 0.0,
            "feature_scaling": "none",
            "activation_convention": "terminal round; layer axis 0; cast to float32",
            "random_seed": seed,
            "tie_break_rule": TIE_BREAK_RULE,
            "role_families": ROLE_FAMILIES,
        },
        "cohort": manifest.audit,
        "split_metadata": public_split_metadata(
            split_definitions, manifest.y, manifest.groups
        ),
        "analyses": result["analyses"],
        "oof_predictions_file": "oof_predictions.csv",
        "runtime": {
            **result["runtime"],
            "elapsed_minutes": elapsed / 60,
        },
        "compute": {
            "system": system_info(n_jobs),
            "resource_monitor": dict(monitor_stats),
        },
        "scientific_scope": {
            "global_supported_if_above_selection_aware_null": [
                "A complete search procedure can identify a TC/FC readout that generalizes to unseen question groups.",
                "TC/FC information is linearly decodable somewhere in the searched representation family.",
            ],
            "role_specific_supported_if_generalizes": [
                "The proposer and/or critic-BLOCKERS anchor families contain decodable TC/FC information."
            ],
            "not_established": [
                "L32 or L47 is uniquely privileged.",
                "The exact CBL/L47 direction is selection-independent.",
                "The probe direction is causal.",
                "The model uses the decoded direction when deciding to converge.",
            ],
        },
    }


def parse_layers(specification: str) -> list[int]:
    layers: set[int] = set()
    for chunk in specification.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            start_text, end_text = chunk.split("-", 1)
            layers.update(range(int(start_text), int(end_text) + 1))
        else:
            layers.add(int(chunk))
    result = sorted(layers)
    if not result or result[0] < 0 or result[-1] >= N_LAYERS:
        raise argparse.ArgumentTypeError(f"Layers must be within 0..{N_LAYERS - 1}")
    return result


def parse_anchors(specification: str) -> list[str]:
    result = [item.strip() for item in specification.split(",") if item.strip()]
    unknown = [anchor for anchor in result if anchor not in ANCHORS]
    if unknown:
        raise argparse.ArgumentTypeError(f"Unknown anchors: {unknown}")
    if not result:
        raise argparse.ArgumentTypeError("At least one anchor is required")
    # Preserve the fixed scientific anchor order, irrespective of CLI order.
    return [anchor for anchor in ANCHORS if anchor in result]


def set_blas_environment() -> None:
    for variable in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[variable] = "1"


def run_real_command(args: argparse.Namespace, smoke: bool = False) -> dict[str, Any]:
    set_blas_environment()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(
        Path(args.runs_dir),
        Path(args.acts_dir),
        anchors=ANCHORS,
        n_layers=N_LAYERS,
        validate_arrays=True,
    )
    if not manifest.rows:
        raise RuntimeError("Common five-anchor TC/FC cohort is empty")
    atomic_write_json(output_dir / "audit.json", manifest.audit)
    y = manifest.y
    groups = manifest.groups
    split_definitions = build_nested_splits(
        y,
        groups,
        n_outer=OUTER_FOLDS,
        n_inner=INNER_FOLDS,
        outer_fold_limit=args.outer_fold_limit,
    )
    started_at = utc_now()
    monitor = ResourceMonitor()
    monitor.start()
    result = run_analysis(
        manifest,
        y,
        split_definitions,
        args.anchors,
        args.layers,
        args.n_jobs,
        args.C,
        args.max_iter,
        args.seed,
        log_prefix="[smoke] " if smoke else "[real] ",
    )
    monitor_stats = monitor.stop()
    summary = make_real_summary(
        manifest,
        result,
        split_definitions,
        args.anchors,
        args.layers,
        args.n_jobs,
        args.C,
        args.max_iter,
        args.seed,
        args.outer_fold_limit,
        monitor_stats,
        started_at,
    )
    summary["analysis_status"] = "complete_smoke_test" if smoke else "complete_real_labels"
    write_oof_predictions(output_dir / "oof_predictions.csv", result["predictions"])
    atomic_write_json(output_dir / "fully_nested_summary.json", summary)
    atomic_write_text(output_dir / "fully_nested_report.md", render_real_report(summary))
    print(f"Saved real-label outputs to {output_dir}", flush=True)
    return summary


def permute_labels_by_question_group(
    y: np.ndarray,
    groups: np.ndarray,
    run_ids: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Permute whole label blocks among equal-size question groups.

    This preserves global class balance and the within-question joint label
    pattern.  In the present baseline every question group is a singleton, so
    it is exactly a trajectory-label permutation and group-/trajectory-level
    exchangeability coincide.
    """
    rng = np.random.default_rng(seed)
    grouped_indices: dict[str, list[int]] = defaultdict(list)
    for index, group in enumerate(groups):
        grouped_indices[str(group)].append(index)
    strata: dict[int, list[str]] = defaultdict(list)
    for group, indices in grouped_indices.items():
        strata[len(indices)].append(group)
    permuted = np.empty_like(y)
    stratum_metadata: dict[str, Any] = {}
    for group_size, target_groups in sorted(strata.items()):
        target_groups = sorted(target_groups)
        donor_groups = list(target_groups)
        rng.shuffle(donor_groups)
        for target_group, donor_group in zip(target_groups, donor_groups):
            target_idx = sorted(
                grouped_indices[target_group], key=lambda i: str(run_ids[i])
            )
            donor_idx = sorted(
                grouped_indices[donor_group], key=lambda i: str(run_ids[i])
            )
            permuted[target_idx] = y[donor_idx]
        stratum_metadata[str(group_size)] = {
            "question_group_count": len(target_groups),
            "row_count": len(target_groups) * group_size,
        }
    if Counter(permuted.tolist()) != Counter(y.tolist()):
        raise AssertionError("Permutation did not preserve global class balance")
    metadata = {
        "method": "whole question-label blocks permuted among groups of equal row count",
        "strata_by_group_size": stratum_metadata,
        "all_groups_singleton": all(len(v) == 1 for v in grouped_indices.values()),
        "preserves_global_class_balance": True,
        "preserves_within_question_label_pattern": True,
        "seed": seed,
        "permuted_label_sha256": hashlib.sha256(permuted.tobytes()).hexdigest(),
    }
    return permuted, metadata


def corrected_empirical_p(real_value: float, null_values: Sequence[float]) -> float:
    finite_null = [float(value) for value in null_values if math.isfinite(float(value))]
    if not finite_null:
        raise ValueError("No finite null values")
    exceedances = sum(value >= real_value for value in finite_null)
    return float((exceedances + 1) / (len(finite_null) + 1))


def checkpoint_path(checkpoint_dir: Path, permutation_index: int) -> Path:
    return checkpoint_dir / f"permutation_{permutation_index:04d}.json"


def completed_permutation_indices(checkpoint_dir: Path) -> set[int]:
    completed: set[int] = set()
    for path in checkpoint_dir.glob("permutation_*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            index = int(payload["permutation_index"])
            if payload.get("status") == "complete":
                completed.add(index)
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            continue
    return completed


def run_resumable_permutations(
    n_permutations: int,
    checkpoint_dir: Path,
    compute_one: Callable[[int], Mapping[str, Any]],
) -> list[dict[str, Any]]:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    completed = completed_permutation_indices(checkpoint_dir)
    started = time.perf_counter()
    newly_completed = 0
    for index in range(n_permutations):
        path = checkpoint_path(checkpoint_dir, index)
        if index in completed:
            continue
        result = dict(compute_one(index))
        payload = {
            "schema_version": 1,
            "status": "complete",
            "permutation_index": index,
            "completed_at_utc": utc_now(),
            **result,
        }
        atomic_write_json(path, payload)
        newly_completed += 1
        elapsed = time.perf_counter() - started
        remaining = n_permutations - len(completed) - newly_completed
        eta = elapsed / newly_completed * remaining if newly_completed else 0.0
        print(
            f"permutation {index + 1}/{n_permutations} checkpointed; "
            f"new-run ETA {eta / 60:.1f} min",
            flush=True,
        )
    results = []
    for index in range(n_permutations):
        path = checkpoint_path(checkpoint_dir, index)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("status") != "complete":
            raise RuntimeError(f"Incomplete checkpoint: {path}")
        results.append(payload)
    return results


def minimal_checkpoint_result(result: Mapping[str, Any]) -> dict[str, Any]:
    analyses = {}
    for name, analysis in result["analyses"].items():
        analyses[name] = {
            "balanced_accuracy": analysis["balanced_accuracy"],
            "auroc": analysis["auroc"],
            "pooled_oof": analysis["pooled_oof"],
            "folds": analysis["folds"],
            "selection_frequency_by_anchor_layer": analysis[
                "selection_frequency_by_anchor_layer"
            ],
        }
    return {"analyses": analyses, "runtime": result["runtime"]}


def render_null_report(summary: Mapping[str, Any]) -> str:
    lines = [
        "# Selection-aware shuffled-label null",
        "",
        "## Method",
        "",
        (
            "For every permutation, labels were shuffled as whole question-group "
            "blocks among groups with the same row count. This preserves global "
            "class balance and within-question label dependence. In this dataset "
            "all question groups are singletons, so group-block permutation is "
            "identical to trajectory-label permutation."
        ),
        (
            "Each permuted dataset repeated the complete five-outer/four-inner "
            "candidate search, used the same fixed tie-break rule, refit the "
            "inner-selected candidate on each full outer-training partition, and "
            "evaluated it once on the corresponding untouched outer-test partition."
        ),
        "",
        "## Results",
        "",
        "| Analysis | Real mean outer bal-acc | Null mean ± SD | Null max | Corrected empirical p |",
        "|---|---:|---:|---:|---:|",
    ]
    display_names = {
        "global": "Global 300-location search",
        "proposer_final_token": "Proposer final-token family",
        "critic_blockers_label": "Critic BLOCKERS-label family",
    }
    for name in ("global", "proposer_final_token", "critic_blockers_label"):
        result = summary["analyses"][name]
        lines.append(
            f"| {display_names[name]} | {markdown_float(result['real_mean'])} | "
            f"{markdown_float(result['null_mean'])} ± {markdown_float(result['null_std'])} | "
            f"{markdown_float(result['null_max'])} | "
            f"{markdown_float(result['corrected_empirical_p'], 4)} |"
        )
    lines.extend(
        [
            "",
            (
                f"The empirical p-value is `(null >= real + 1) / "
                f"({summary['n_permutations_completed']} + 1)` and therefore can "
                "never be zero."
            ),
            "",
            "## Runtime",
            "",
            f"- Completed permutations: {summary['n_permutations_completed']}.",
            f"- Mean seconds per permutation: {markdown_float(summary['runtime']['mean_seconds_per_permutation'], 1)}.",
            f"- Estimated 100-permutation compute time: {markdown_float(summary['runtime']['estimated_seconds_100'] / 3600, 2)} hours.",
            f"- Estimated 200-permutation compute time: {markdown_float(summary['runtime']['estimated_seconds_200'] / 3600, 2)} hours.",
            (
                "- Checkpoints are one JSON file per permutation; rerunning with a "
                "larger `--n-permutations` skips completed indices without duplication."
            ),
            "",
            "## Interpretation",
            "",
            (
                "A global result above this selection-aware null supports the claim "
                "that the complete search procedure can locate a TC/FC readout that "
                "generalizes to unseen question groups, and that TC/FC information "
                "is linearly decodable somewhere in the searched representation family."
            ),
            (
                "Role-specific results above their corresponding null support "
                "decodability in the proposer and/or critic-BLOCKERS anchor family. "
                "They do not establish unique privilege of L32 or L47, "
                "selection-independence of an exact direction, causality, or use of "
                "the direction by the model."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def run_null_command(args: argparse.Namespace) -> dict[str, Any]:
    set_blas_environment()
    output_dir = Path(args.output_dir)
    real_summary_path = output_dir / "fully_nested_summary.json"
    if not real_summary_path.exists():
        raise FileNotFoundError(
            f"Run the complete real-label analysis first: missing {real_summary_path}"
        )
    real_summary = json.loads(real_summary_path.read_text(encoding="utf-8"))
    if real_summary.get("configuration", {}).get("candidate_count") != 300:
        raise ValueError("Selection-aware null requires a completed 300-candidate real run")
    manifest = build_manifest(
        Path(args.runs_dir),
        Path(args.acts_dir),
        anchors=ANCHORS,
        n_layers=N_LAYERS,
        validate_arrays=True,
    )
    if manifest.audit["common_cohort_sha256"] != real_summary["cohort"]["common_cohort_sha256"]:
        raise ValueError("Current common cohort differs from the real-label run")
    split_definitions = build_nested_splits(
        manifest.y,
        manifest.groups,
        n_outer=OUTER_FOLDS,
        n_inner=INNER_FOLDS,
    )
    checkpoint_dir = output_dir / "null_checkpoints"
    monitor = ResourceMonitor()
    monitor.start()

    def compute_one(index: int) -> Mapping[str, Any]:
        permutation_seed = int(
            np.random.SeedSequence([args.seed, index]).generate_state(1)[0]
        )
        y_permuted, permutation_metadata = permute_labels_by_question_group(
            manifest.y, manifest.groups, manifest.run_ids, permutation_seed
        )
        started = time.perf_counter()
        result = run_analysis(
            manifest,
            y_permuted,
            split_definitions,
            ANCHORS,
            list(range(N_LAYERS)),
            args.n_jobs,
            args.C,
            args.max_iter,
            args.seed,
            log_prefix=f"[null {index + 1}] ",
        )
        return {
            "permutation_seed": permutation_seed,
            "permutation": permutation_metadata,
            "elapsed_seconds": time.perf_counter() - started,
            **minimal_checkpoint_result(result),
        }

    checkpoints = run_resumable_permutations(
        args.n_permutations, checkpoint_dir, compute_one
    )
    monitor_stats = monitor.stop()
    analysis_summary: dict[str, Any] = {}
    for name in ("global", "proposer_final_token", "critic_blockers_label"):
        real_mean = float(real_summary["analyses"][name]["balanced_accuracy"]["mean"])
        null_values = [
            float(item["analyses"][name]["balanced_accuracy"]["mean"])
            for item in checkpoints
        ]
        analysis_summary[name] = {
            "real_mean": real_mean,
            "null_values": null_values,
            "null_mean": float(np.mean(null_values)),
            "null_std": float(np.std(null_values)),
            "null_min": float(np.min(null_values)),
            "null_max": float(np.max(null_values)),
            "exceedance_count": int(sum(value >= real_mean for value in null_values)),
            "corrected_empirical_p": corrected_empirical_p(real_mean, null_values),
        }
    durations = [float(item["elapsed_seconds"]) for item in checkpoints]
    mean_duration = float(np.mean(durations))
    null_summary = {
        "schema_version": 1,
        "analysis_status": "complete_selection_aware_null",
        "completed_at_utc": utc_now(),
        "n_permutations_requested": args.n_permutations,
        "n_permutations_completed": len(checkpoints),
        "base_seed": args.seed,
        "permutation_method": checkpoints[0]["permutation"] if checkpoints else None,
        "metric": "mean outer-fold balanced accuracy",
        "p_value_formula": "(number of null results >= real result + 1) / (number of permutations + 1)",
        "analyses": analysis_summary,
        "runtime": {
            "per_permutation_seconds": durations,
            "mean_seconds_per_permutation": mean_duration,
            "std_seconds_per_permutation": float(np.std(durations)),
            "estimated_seconds_100": mean_duration * 100,
            "estimated_seconds_200": mean_duration * 200,
        },
        "compute": {
            "system": system_info(args.n_jobs),
            "resource_monitor": monitor_stats,
        },
        "checkpoint_directory": "null_checkpoints",
        "resumable_command": (
            f"{sys.executable} {Path(__file__).resolve()} null "
            f"--output-dir {output_dir.resolve()} --n-permutations 100 "
            f"--n-jobs {args.n_jobs} --seed {args.seed}"
        ),
    }
    atomic_write_json(output_dir / "selection_aware_null.json", null_summary)
    atomic_write_text(
        output_dir / "selection_aware_null_report.md",
        render_null_report(null_summary),
    )
    print(f"Saved selection-aware null outputs to {output_dir}", flush=True)
    return null_summary


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR))
    parser.add_argument("--acts-dir", default=str(DEFAULT_ACTS_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--n-jobs", type=int, default=min(5, os.cpu_count() or 1))
    parser.add_argument("--C", type=float, default=C_DEFAULT)
    parser.add_argument("--max-iter", type=int, default=MAX_ITER_DEFAULT)
    parser.add_argument("--seed", type=int, default=SEED_DEFAULT)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit_parser = subparsers.add_parser("audit", help="Audit records and activations")
    add_common_arguments(audit_parser)

    real_parser = subparsers.add_parser("real", help="Run complete real-label analysis")
    add_common_arguments(real_parser)
    real_parser.add_argument("--anchors", type=parse_anchors, default=list(ANCHORS))
    real_parser.add_argument("--layers", type=parse_layers, default=list(range(N_LAYERS)))
    real_parser.add_argument("--outer-fold-limit", type=int, default=None)

    smoke_parser = subparsers.add_parser("smoke", help="Run a reduced real-data smoke test")
    add_common_arguments(smoke_parser)
    smoke_parser.set_defaults(
        output_dir=str(DEFAULT_OUTPUT_DIR / "smoke"),
        anchors=["proposer", "critic_blockers_label"],
        layers=[0, 32, 47],
        outer_fold_limit=2,
    )
    smoke_parser.add_argument("--anchors", type=parse_anchors)
    smoke_parser.add_argument("--layers", type=parse_layers)
    smoke_parser.add_argument("--outer-fold-limit", type=int)

    null_parser = subparsers.add_parser(
        "null", help="Run/resume selection-aware label permutations"
    )
    add_common_arguments(null_parser)
    null_parser.add_argument("--n-permutations", type=int, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.n_jobs < 1:
        raise ValueError("--n-jobs must be positive")
    if args.command == "audit":
        manifest = build_manifest(
            Path(args.runs_dir), Path(args.acts_dir), validate_arrays=True
        )
        output_dir = Path(args.output_dir)
        atomic_write_json(output_dir / "audit.json", manifest.audit)
        print(json.dumps(json_safe(manifest.audit), indent=2))
    elif args.command == "real":
        run_real_command(args, smoke=False)
    elif args.command == "smoke":
        run_real_command(args, smoke=True)
    elif args.command == "null":
        if args.n_permutations < 1:
            raise ValueError("--n-permutations must be positive")
        run_null_command(args)
    else:
        raise AssertionError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    main()

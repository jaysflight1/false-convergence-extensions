#!/usr/bin/env python3
"""Measure locked-probe coefficient stability under grouped bootstrapping.

The script reads trusted restricted run records and activation arrays in place.
It writes one aggregate CSV row per probe cell and never writes questions,
answers, labels, row identifiers, predictions, or activation values.
"""

from __future__ import annotations

import argparse
import csv
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed, parallel_backend
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


if not hasattr(np, "_core"):
    sys.modules.setdefault("numpy._core", np.core)
    sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)


LOCKED_SPLIT_SEED = 42
BOOTSTRAP_SEED = 20260723
PROBE_C = 0.01
CELLS = {
    "proposer_L32": ("proposer", 32, 0),
    "CBL_L47": ("critic_blockers_label", 47, 100000),
}
FIELDS = [
    "cell",
    "n_train",
    "n_test",
    "n_boot_valid",
    "n_boot_invalid",
    "cosine_median",
    "cosine_p05",
    "cosine_p95",
    "fraction_positive_cosine",
    "heldout_auroc_median",
    "heldout_auroc_p05",
    "heldout_auroc_p95",
]


def load_trusted_pickle(path: Path) -> dict:
    """Load a trusted local artifact; pickle is unsafe for untrusted input."""
    with path.open("rb") as handle:
        return pickle.load(handle)


def question_group(record: dict) -> str:
    question = record.get("question") or {}
    if isinstance(question, dict):
        for key in ("id", "question_id", "qid"):
            if question.get(key):
                return str(question[key])
    return str(record.get("run_id"))


def load_cell(repo: Path, anchor: str, layer: int) -> tuple:
    runs_dir = repo / "data" / "baseline" / "runs"
    acts_dir = repo / "data" / "baseline" / "acts"
    vectors, labels, groups = [], [], []
    for path in sorted(runs_dir.glob("*.pkl")):
        record = load_trusted_pickle(path)
        outcome = record.get("outcome")
        if outcome not in ("TC", "FC"):
            continue
        terminal_round = len(record["rounds"]) - 1
        activation_path = (
            acts_dir / f"{record['run_id']}_r{terminal_round}_{anchor}.npy"
        )
        if not activation_path.exists():
            continue
        activation = np.load(activation_path, mmap_mode="r")
        vectors.append(np.asarray(activation[layer], dtype=np.float32))
        labels.append(1 if outcome == "TC" else 0)
        groups.append(question_group(record))
    if not vectors:
        raise RuntimeError(f"No eligible records for {anchor} layer {layer}")
    return (
        np.stack(vectors),
        np.asarray(labels, dtype=np.int8),
        np.asarray(groups),
    )


def fit_probe(X: np.ndarray, y: np.ndarray, seed: int):
    model = LogisticRegression(
        C=PROBE_C,
        class_weight="balanced",
        max_iter=2000,
        random_state=seed,
    )
    model.fit(X, y)
    return model


def locked_split(groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(LOCKED_SPLIT_SEED)
    unique = np.unique(groups).copy()
    rng.shuffle(unique)
    n_test = int(round(len(unique) * 0.30))
    test_groups = set(unique[:n_test].tolist())
    test = np.asarray(
        [index for index, group in enumerate(groups) if group in test_groups]
    )
    train = np.asarray(
        [index for index, group in enumerate(groups) if group not in test_groups]
    )
    if set(groups[train]) & set(groups[test]):
        raise RuntimeError("Train/test group overlap")
    return train, test


def group_index(groups: np.ndarray) -> tuple[np.ndarray, dict]:
    mapping = defaultdict(list)
    for index, group in enumerate(groups):
        mapping[group].append(index)
    unique = np.asarray(sorted(mapping), dtype=object)
    arrays = {
        group: np.asarray(indices, dtype=int)
        for group, indices in mapping.items()
    }
    return unique, arrays


def oriented_direction(
    model,
    X: np.ndarray,
    y: np.ndarray,
) -> np.ndarray | None:
    raw = model.coef_[0].astype(np.float64)
    norm = np.linalg.norm(raw)
    if not np.isfinite(norm) or norm == 0:
        return None
    direction = raw / norm
    difference = float(
        (X[y == 1] @ direction).mean() - (X[y == 0] @ direction).mean()
    )
    if difference < 0:
        direction *= -1
    return direction


def one_bootstrap(
    seed: int,
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    canonical: np.ndarray,
) -> dict | None:
    rng = np.random.default_rng(seed)
    unique, mapping = group_index(groups_train)
    selected = rng.choice(unique, size=len(unique), replace=True)
    indices = np.concatenate([mapping[group] for group in selected])
    if len(np.unique(y_train[indices])) < 2:
        return None
    try:
        model = fit_probe(X_train[indices], y_train[indices], seed)
    except Exception:
        return None
    direction = oriented_direction(model, X_train[indices], y_train[indices])
    if direction is None:
        return None
    return {
        "cosine": float(direction @ canonical),
        "heldout_auroc": float(
            roc_auc_score(y_test, model.decision_function(X_test))
        ),
    }


def summarize(
    cell: str,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_fits: int,
    n_jobs: int,
    seed: int,
) -> dict:
    train, test = locked_split(groups)
    canonical_model = fit_probe(X[train], y[train], LOCKED_SPLIT_SEED)
    canonical = oriented_direction(canonical_model, X[train], y[train])
    if canonical is None:
        raise RuntimeError(f"Degenerate canonical direction for {cell}")
    with parallel_backend("loky", inner_max_num_threads=1):
        results = Parallel(
            n_jobs=n_jobs,
            max_nbytes="20M",
            mmap_mode="r",
            verbose=0,
        )(
            delayed(one_bootstrap)(
                seed + index,
                X[train],
                y[train],
                groups[train],
                X[test],
                y[test],
                canonical,
            )
            for index in range(n_fits)
        )
    valid = [result for result in results if result is not None]
    if not valid:
        raise RuntimeError(f"No valid bootstrap fits for {cell}")
    cosine = np.asarray([result["cosine"] for result in valid])
    auroc = np.asarray([result["heldout_auroc"] for result in valid])
    return {
        "cell": cell,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "n_boot_valid": int(len(valid)),
        "n_boot_invalid": int(n_fits - len(valid)),
        "cosine_median": float(np.median(cosine)),
        "cosine_p05": float(np.percentile(cosine, 5)),
        "cosine_p95": float(np.percentile(cosine, 95)),
        "fraction_positive_cosine": float(np.mean(cosine > 0)),
        "heldout_auroc_median": float(np.median(auroc)),
        "heldout_auroc_p05": float(np.percentile(auroc, 5)),
        "heldout_auroc_p95": float(np.percentile(auroc, 95)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-fits", type=int, default=1000)
    parser.add_argument("--n-jobs", type=int, default=24)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    args = parser.parse_args()

    rows = []
    for cell, (anchor, layer, offset) in CELLS.items():
        X, y, groups = load_cell(args.repo, anchor, layer)
        rows.append(
            summarize(
                cell,
                X,
                y,
                groups,
                args.n_fits,
                args.n_jobs,
                args.seed + offset,
            )
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

"""Shared independent ranking and split checks; no semantic experiment results."""
from __future__ import annotations
import hashlib, json
from collections import Counter
from pathlib import Path
import numpy as np
SEED = 20260824
COHORT_SHA256 = "a4ecf41d180e11925c18de8737d572c8a74bf4a7f26ea65fd9afb3b45f26f76e"
SPLIT_SHA256 = "6b7a675cce0f0c5c2127eaf1765b61bcb8a4c5ebb61348e916f78a5dab35151f"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    state = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            state.update(block)
    return state.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def rank_auc(labels, scores):
    """Mann-Whitney AUROC with average ranks for every tied score block."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    require(labels.ndim == scores.ndim == 1 and len(labels) == len(scores), "AUROC dimensions differ")
    require(np.isin(labels, [0, 1]).all() and np.isfinite(scores).all(), "Invalid AUROC inputs")
    positives = int(np.sum(labels))
    negatives = len(labels) - positives
    require(positives > 0 and negatives > 0, "AUROC requires both classes")
    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    ends = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1, len(scores)]
    starts = np.r_[0, ends[:-1]]
    # Occupied ranks start+1 through end have mean (start+1+end)/2.
    rank_values = np.repeat((starts + 1 + ends) / 2.0, ends - starts)
    positive_rank_sum = float(rank_values[labels[order] == 1].sum())
    return (positive_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def group_partitions(indices, groups, count):
    """Reconstruct historical size-balanced groups independently from its module."""
    indices = list(map(int, indices))
    sizes = Counter(groups[index] for index in indices)
    require(len(sizes) >= count, "Insufficient groups")
    order = sorted(sizes, key=lambda group: (sizes[group], group), reverse=True)
    weights, assignments = [0] * count, {}
    for group in order:
        fold = min(range(count), key=lambda k: (weights[k], k))
        assignments[group] = fold
        weights[fold] += sizes[group]
    return [([index for index in indices if assignments[groups[index]] != fold],
             [index for index in indices if assignments[groups[index]] == fold]) for fold in range(count)]


def reconstruct_splits(groups):
    return [{"fold": fold, "train_idx": train, "test_idx": test,
             "inner_splits": [[a, b] for a, b in group_partitions(train, groups, 4)]}
            for fold, (train, test) in enumerate(group_partitions(range(len(groups)), groups, 5))]


def fold_metrics(labels, scores, folds):
    return [rank_auc(labels[folds == fold], scores[folds == fold]) for fold in range(5)]


def bootstrap_contrast(labels, left, right, folds, draws, seed):
    indices = [np.flatnonzero(folds == fold) for fold in range(5)]
    differences = [rank_auc(labels[ii], left[ii]) - rank_auc(labels[ii], right[ii]) for ii in indices]
    generator = np.random.default_rng(seed)
    sampled_differences, invalid = [], 0
    for _ in range(draws):
        samples = [generator.choice(ii, size=len(ii), replace=True) for ii in indices]
        if any(np.unique(labels[sample]).size < 2 for sample in samples):
            invalid += 1
            continue
        sampled_differences.append(float(np.mean([rank_auc(labels[sample], left[sample]) -
                                                  rank_auc(labels[sample], right[sample]) for sample in samples])))
    require(sampled_differences, "No valid bootstrap draws")
    values = np.asarray(sampled_differences)
    result = {"estimate_macro_mean_fold_delta_auroc": float(np.mean(differences)),
              "fold_delta_aurocs": differences, "ci_low": float(np.quantile(values, 0.025)),
              "ci_high": float(np.quantile(values, 0.975)),
              "bootstrap_fraction_le_zero": float(np.mean(values <= 0)),
              "n_boot_valid": len(values), "n_boot_invalid": invalid}
    return result, {"strictly_negative": int(np.sum(values < -1e-12)),
                    "numerically_zero": int(np.sum(np.abs(values) <= 1e-12))}

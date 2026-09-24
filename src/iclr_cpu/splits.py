"""Explicit group-size tie ordering avoids platform-dependent NumPy quicksort."""
import numpy as np


def grouped(indices, groups, n_splits):
    indices = np.asarray(indices, dtype=int)
    unique, inverse = np.unique(groups[indices], return_inverse=True)
    if len(unique) < n_splits:
        raise ValueError("Too few question groups")
    counts = np.bincount(inverse)
    # Descending size, then descending sorted group index. This reconstructs
    # the archived singleton-fold census; full numerical checks are separate.
    order = np.argsort(counts, kind="stable")[::-1]
    weights = np.zeros(n_splits)
    group_fold = np.zeros(len(unique), dtype=int)
    for group in order:
        fold = int(np.argmin(weights))
        weights[fold] += counts[group]
        group_fold[group] = fold
    row_fold = group_fold[inverse]
    return [(indices[row_fold != f], indices[row_fold == f]) for f in range(n_splits)]


def nested_splits(y, groups, n_outer=5, n_inner=4):
    result = []
    for f, (train, test) in enumerate(grouped(np.arange(len(y)), groups, n_outer)):
        result.append({"fold": f, "train_idx": train, "test_idx": test,
                       "inner_splits": grouped(train, groups, n_inner)})
    return result

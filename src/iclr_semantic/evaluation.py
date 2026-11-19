"""Shared nested-fitting helpers retained under the original import path.
Only helpers used by the reasoning-verifier analysis are included.
No semantic embedding experiment or result is included.
"""
from __future__ import annotations
import hashlib, json, os, platform, tempfile, warnings
from pathlib import Path
import numpy as np
import scipy, sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from src.iclr_cpu.splits import grouped, nested_splits
SEED = 20260824


def json_safe(value):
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
    return value


def json_hash(value):
    encoded = json.dumps(json_safe(value), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=".semantic-", delete=False) as f:
        tmp = Path(f.name)
        json.dump(json_safe(value), f, indent=2, allow_nan=False)
        f.write("\n")
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def atomic_npz(path, **values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, prefix=".semantic-", delete=False) as f:
        tmp = Path(f.name)
        np.savez_compressed(f, **values)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def runtime_identity():
    return {"python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "scikit-learn": sklearn.__version__}


def logistic(c, seed):
    return LogisticRegression(C=c, class_weight="balanced", solver="lbfgs",
                              max_iter=2000, random_state=seed)


def checked_fit(model, x, y):
    if len(np.unique(y)) != 2:
        raise ValueError("A fitting partition does not contain both classes")
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(x, y)
    return model


def normalize_scores(train_scores, test_scores):
    center, scale = float(np.mean(train_scores)), float(np.std(train_scores))
    if not np.isfinite(center) or not np.isfinite(scale):
        raise ValueError("Nonfinite training-score normalization")
    if scale == 0:
        scale = 1.0
    return (test_scores - center) / scale


def validate_splits(y, groups, splits):
    y, groups = np.asarray(y), np.asarray(groups)
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Labels must be binary")
    seen = []
    for split in splits:
        train, test = split["train_idx"], split["test_idx"]
        if set(train) & set(test) or set(train) | set(test) != set(range(len(y))):
            raise ValueError("Outer partition does not exactly partition the cohort")
        if set(groups[train]) & set(groups[test]):
            raise ValueError("Question group crosses an outer fold")
        seen.extend(test)
        inner_seen = []
        for fit, valid in split["inner_splits"]:
            if set(fit) & set(valid) or set(fit) | set(valid) != set(train):
                raise ValueError("Inner partition does not partition its outer train set")
            if set(groups[fit]) & set(groups[valid]):
                raise ValueError("Question group crosses an inner fold")
            if len(np.unique(y[fit])) != 2 or len(np.unique(y[valid])) != 2:
                raise ValueError("Inner fold lacks a class")
            inner_seen.extend(valid)
        if sorted(inner_seen) != sorted(train.tolist()):
            raise ValueError("Inner validation coverage is not exactly once")
        if len(np.unique(y[test])) != 2:
            raise ValueError("Outer test fold lacks a class")
    if sorted(seen) != list(range(len(y))):
        raise ValueError("Outer test coverage is not exactly once")


def cache_signature(rows, splits, receipt_sha256):
    """Exactly the historical terminal selection signature, not a new search."""
    return json_hash({"kind": "terminal", "splits": splits, "layers": tuple(range(60)),
                      "C": 0.01, "seed": SEED,
                      "cohort": [[r["run_id"], r["label"], r["question_id"]] for r in rows],
                      "input_receipt_sha256": receipt_sha256,
                      "numpy": np.__version__, "sklearn": sklearn.__version__})


def validated_cache_layers(path, rows, splits, receipt_sha256):
    state = json.loads(Path(path).read_text())
    if state.get("signature") != cache_signature(rows, splits, receipt_sha256):
        raise ValueError(f"Historical selection cache signature mismatch: {Path(path).name}")
    if set(state.get("layers", {})) != {str(i) for i in range(60)}:
        raise ValueError("Historical cache does not contain all 60 layers")
    winners = []
    for fold in range(len(splits)):
        table = []
        for layer in range(60):
            values = state["layers"][str(layer)]
            if len(values) != len(splits):
                raise ValueError("Historical cache fold count mismatch")
            r = values[fold]
            if r["layer"] != layer:
                raise ValueError("Historical cache layer identity mismatch")
            for key, mean_key in [("inner_balanced_accuracy", "mean_balanced_accuracy"),
                                  ("inner_auroc", "mean_auroc")]:
                a = np.asarray(r[key], dtype=float)
                if len(a) != len(splits[fold]["inner_splits"]) or not np.isfinite(a).all():
                    raise ValueError("Historical cache inner metrics are incomplete")
                if not np.isclose(a.mean(), r[mean_key], atol=1e-12, rtol=0):
                    raise ValueError("Historical cache mean disagrees with its folds")
            table.append(r)
        winners.append(max(table, key=lambda r: (r["mean_balanced_accuracy"], r["mean_auroc"], -r["layer"]))["layer"])
    return winners


def load_historical_selections(rows, y, groups, splits, private):
    private = Path(private)
    receipt = file_hash(private / "activation_receipts.json")
    files = [private / "selection_terminal_outer.json"]
    outer_layers = validated_cache_layers(files[0], rows, splits, receipt)
    inner_layers = []
    for f, split in enumerate(splits):
        selected = []
        for i, (fit, valid) in enumerate(split["inner_splits"]):
            sub = [{"fold": 0, "train_idx": fit, "test_idx": valid,
                    "inner_splits": grouped(fit, groups, 4)}]
            path = private / f"selection_stack_outer{f}_inner{i}_terminal.json"
            files.append(path)
            selected.append(validated_cache_layers(path, rows, sub, receipt)[0])
        inner_layers.append(selected)
    return outer_layers, inner_layers, {p.name: file_hash(p) for p in files}


class TerminalArrays:
    def __init__(self, rows, directory, receipts):
        self.rows = rows
        self.directory = Path(directory)
        self.receipts = {r["path"]: r for r in receipts["files"]}
        self._layers = {}

    def validate(self):
        seen = set()
        identities = []
        for r in self.rows:
            relative = r["terminal_path"]
            name = Path(relative).name
            if name in seen:
                raise ValueError("Terminal basename is not unique")
            seen.add(name)
            p = self.directory / name
            receipt = self.receipts[relative]
            if p.stat().st_size != receipt["bytes"] or file_hash(p) != receipt["sha256"]:
                raise ValueError("Restored terminal array does not match its original receipt")
            a = np.load(p, mmap_mode="r", allow_pickle=False)
            if a.shape != (60, 5376) or a.dtype != np.float16 or not np.isfinite(a).all():
                raise ValueError("Invalid terminal activation shape, dtype or value")
            identities.append([name, receipt["sha256"]])
        return json_hash(identities)

    def layer(self, layer):
        if layer not in self._layers:
            x = np.empty((len(self.rows), 5376), dtype=np.float32)
            for i, r in enumerate(self.rows):
                a = np.load(self.directory / Path(r["terminal_path"]).name, mmap_mode="r", allow_pickle=False)
                x[i] = a[layer]
            self._layers[layer] = x
        return self._layers[layer]


def terminal_scores(x, y, train, test, seed, normalize=False):
    model = checked_fit(logistic(0.01, seed), x[train], y[train])
    scores = model.decision_function(x[test])
    if normalize:
        scores = normalize_scores(model.decision_function(x[train]), scores)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite terminal prediction")
    return scores


def fold_aurocs(y, scores, fold_ids):
    return [float(roc_auc_score(y[fold_ids == f], scores[fold_ids == f])) for f in sorted(set(fold_ids))]


def ensure_run_identity(output, identity):
    output = Path(output)
    if output.is_symlink():
        raise ValueError("Output directory must not be a symlink")
    output.mkdir(parents=True, exist_ok=True)
    path = output / "run_identity.json"
    digest = json_hash(identity)
    if path.exists():
        previous = json.loads(path.read_text())
        if previous.get("identity_sha256") != digest or previous.get("identity") != json_safe(identity):
            raise ValueError("Resume identity mismatch; choose a new output directory")
    elif any(output.iterdir()):
        raise ValueError("Refusing a nonempty output directory without run identity")
    else:
        atomic_json(path, {"identity_sha256": digest, "identity": identity})
    return digest

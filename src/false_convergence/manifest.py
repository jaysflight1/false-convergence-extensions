"""Pinned HLE manifest construction without benchmark redistribution."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Iterable

from .artifacts import atomic_write_text, sha256_file


class ManifestError(ValueError):
    pass


def question_hash(question: str) -> str:
    import hashlib

    normalized = " ".join(question.split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _load_hle(repo_id: str, revision: str, expected_items: int) -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    path = None
    errors = []
    for filename in (
        "test.jsonl",
        "data/test.jsonl",
        "data/test-00000-of-00001.parquet",
    ):
        try:
            path = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    repo_type="dataset",
                    revision=revision,
                )
            )
            break
        except Exception as exc:  # surfaced together without leaking data
            errors.append(f"{filename}: {type(exc).__name__}")
    if path is None:
        raise ManifestError("unable to download pinned HLE dataset: " + ", ".join(errors))

    raw: Iterable[dict[str, Any]]
    if path.suffix == ".jsonl":
        raw = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    elif path.suffix == ".parquet":
        import pandas as pd

        raw = pd.read_parquet(path).to_dict(orient="records")
    else:
        raise ManifestError(f"unsupported HLE file type: {path.suffix}")

    examples = [
        dict(example)
        for example in raw
        if not example.get("image") and not example.get("image_url")
    ][:expected_items]
    if len(examples) != expected_items:
        raise ManifestError(
            f"expected {expected_items} text-only HLE items, found {len(examples)}"
        )
    return examples


def _baseline_hashes(runs_dir: Path) -> dict[int, str]:
    hashes: dict[int, str] = {}
    for path in sorted(runs_dir.glob("run_*.pkl")):
        try:
            index = int(path.stem.removeprefix("run_"))
        except ValueError as exc:
            raise ManifestError(f"invalid baseline run filename: {path.name}") from exc
        # These are trusted, author-owned private experiment records. Never
        # load pickle records received from an untrusted source.
        with path.open("rb") as handle:
            record = pickle.load(handle)
        question = record.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ManifestError(f"baseline record {path.name} has no question")
        hashes[index] = question_hash(question)
    return hashes


def build_manifest(
    *,
    repo_id: str,
    revision: str,
    expected_items: int,
    private_path: Path,
    public_path: Path,
    baseline_runs_dir: Path | None,
) -> dict[str, Any]:
    if len(revision.strip()) < 7:
        raise ManifestError("an immutable HLE revision is required")
    examples = _load_hle(repo_id, revision, expected_items)
    baseline = _baseline_hashes(baseline_runs_dir) if baseline_runs_dir else {}

    private_rows = []
    public_rows = []
    for index, example in enumerate(examples):
        question = example.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ManifestError(f"HLE item {index} has no question")
        digest = question_hash(question)
        if index in baseline and baseline[index] != digest:
            raise ManifestError(
                f"baseline mismatch at item {index}; refusing an unpaired manifest"
            )
        row = {
            "manifest_schema_version": 1,
            "item_id": f"hle_{index:04d}",
            "run_id": f"run_{index:04d}",
            "index": index,
            "question_sha256": digest,
            "subject": example.get("category", "unknown"),
            "dataset_revision": revision,
        }
        public_rows.append(row)
        private_rows.append(
            {
                **row,
                "question": question,
                "gold": example.get("answer", ""),
            }
        )

    if baseline and len(baseline) < expected_items - 10:
        raise ManifestError(
            f"only {len(baseline)} baseline records matched; expected nearly {expected_items}"
        )

    atomic_write_text(
        private_path,
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in private_rows),
    )
    atomic_write_text(
        public_path,
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in public_rows),
    )
    return {
        "items": len(private_rows),
        "baseline_items_verified": len(baseline),
        "private_manifest_sha256": sha256_file(private_path),
        "public_manifest_sha256": sha256_file(public_path),
        "dataset_revision": revision,
    }


def load_private_manifest(
    path: Path,
    *,
    expected_items: int | None = None,
    expected_revision: str | None = None,
) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if expected_items is not None and len(rows) != expected_items:
        raise ManifestError(f"manifest has {len(rows)} rows; expected {expected_items}")
    seen = set()
    for expected_index, row in enumerate(rows):
        if row.get("index") != expected_index:
            raise ManifestError(f"manifest index discontinuity at row {expected_index}")
        if row.get("run_id") in seen:
            raise ManifestError(f"duplicate run ID: {row.get('run_id')}")
        seen.add(row.get("run_id"))
        if question_hash(row.get("question", "")) != row.get("question_sha256"):
            raise ManifestError(f"question hash mismatch at row {expected_index}")
        if expected_revision and row.get("dataset_revision") != expected_revision:
            raise ManifestError(f"dataset revision mismatch at row {expected_index}")
    return rows

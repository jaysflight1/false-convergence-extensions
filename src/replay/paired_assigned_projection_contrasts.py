#!/usr/bin/env python3
"""Paired assigned-condition replay contrasts from restricted row records.

The input may contain HLE-derived text and identifiers. This script reads only
source ID, assigned condition, and terminal projection movement. Its output is
aggregate-only and never includes source IDs, text, grades, or row-level
values.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np


CORRECTED = "answer_changed"
CONTROLS = ("style_only", "wrong_changed_matched")
EXPECTED = {CORRECTED, *CONTROLS}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def finite(value: Any) -> bool:
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def load_minimal_rows(path: Path) -> Iterable[tuple[str, str, float | None]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            source = str(row["source_run_id"])
            condition = str(row["assigned_condition"])
            raw_value = row.get("delta_cbl_l47_proj")
            value = float(raw_value) if finite(raw_value) else None
            yield source, condition, value


def pair_rows(
    rows: Iterable[tuple[str, str, float | None]],
) -> tuple[dict[str, dict[str, float | None]], dict[str, Any]]:
    by_source: dict[str, dict[str, float | None]] = defaultdict(dict)
    condition_counts: Counter[str] = Counter()
    valid_counts: Counter[str] = Counter()
    row_count = 0
    duplicates = 0
    for source, condition, value in rows:
        row_count += 1
        condition_counts[condition] += 1
        valid_counts[condition] += int(value is not None)
        if condition in by_source[source]:
            duplicates += 1
        by_source[source][condition] = value
    if duplicates:
        raise ValueError(f"Found {duplicates} duplicate source-condition rows")
    condition_set_counts = Counter(
        "|".join(sorted(conditions)) for conditions in by_source.values()
    )
    audit = {
        "row_count": row_count,
        "unique_source_count": len(by_source),
        "condition_counts": dict(condition_counts),
        "valid_projection_counts": dict(valid_counts),
        "source_condition_set_counts": dict(condition_set_counts),
        "all_sources_have_three_expected_conditions": all(
            set(conditions) == EXPECTED for conditions in by_source.values()
        ),
        "duplicate_source_condition_count": duplicates,
    }
    return by_source, audit


def bootstrap_mean(values: np.ndarray, n_boot: int, seed: int) -> dict[str, Any]:
    if len(values) == 0:
        raise ValueError("No valid paired differences")
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        sample = rng.integers(0, len(values), size=len(values))
        draws[index] = float(values[sample].mean())
    return {
        "n_valid_source_pairs": int(len(values)),
        "estimate_mean_difference": float(values.mean()),
        "ci_low": float(np.percentile(draws, 2.5)),
        "ci_high": float(np.percentile(draws, 97.5)),
        "bootstrap_fraction_le_zero": float(np.mean(draws <= 0)),
        "n_boot": n_boot,
    }


def analyze(
    by_source: dict[str, dict[str, float | None]], n_boot: int, seed: int
) -> dict[str, Any]:
    contrasts = {}
    for offset, control in enumerate(CONTROLS):
        values = []
        for conditions in by_source.values():
            corrected = conditions.get(CORRECTED)
            comparison = conditions.get(control)
            if corrected is None or comparison is None:
                continue
            values.append(corrected - comparison)
        contrasts[f"{CORRECTED}_minus_{control}"] = bootstrap_mean(
            np.asarray(values, dtype=float), n_boot, seed + offset
        )
    return contrasts


def atomic_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.",
        suffix=".tmp", delete=False
    ) as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260824)
    args = parser.parse_args()

    by_source, audit = pair_rows(load_minimal_rows(args.input))
    payload = {
        "schema_version": 1,
        "analysis": "paired_assigned_replay_projection_contrasts",
        "estimand": (
            "mean within-source difference in replay-terminal minus source-"
            "terminal CBL/L47 projection movement"
        ),
        "positive_direction": "toward TC",
        "outcome_conditioning": "none",
        "bootstrap_unit": "source trajectory",
        "configuration": {"n_boot": args.n_boot, "seed": args.seed},
        "audit": audit,
        "contrasts": analyze(by_source, args.n_boot, args.seed),
        "restricted_input_sha256": sha256_file(args.input),
        "analysis_code_sha256": sha256_file(Path(__file__)),
        "privacy": {
            "aggregate_only": True,
            "source_ids_included": False,
            "text_included": False,
            "row_level_values_included": False,
            "grades_included": False,
            "paths_included": False,
        },
        "scope": (
            "Assigned-source paired diagnostic. Text is changed rather than "
            "activations, so the contrast does not establish causal mediation."
        ),
    }
    atomic_write(args.output, payload)


if __name__ == "__main__":
    main()

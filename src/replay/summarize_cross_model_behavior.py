#!/usr/bin/env python3
"""Aggregate restricted cross-model replay rows into a public-safe summary."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


PROFILES = (
    "glm4_32b_0414",
    "llama3_3_70b_instruct",
    "mistral_small_3_2_24b_instruct_2506",
)
MODEL_IDS = {
    "glm4_32b_0414": "zai-org/GLM-4-32B-0414",
    "llama3_3_70b_instruct": "meta-llama/Llama-3.3-70B-Instruct",
    "mistral_small_3_2_24b_instruct_2506": "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
}
CONDITIONS = ("style_only", "wrong_changed_matched", "answer_changed")
PUBLIC_CONDITION_NAMES = {
    "style_only": "style_only",
    "wrong_changed_matched": "matched_wrong",
    "answer_changed": "corrected",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"line {line_no}: expected an object")
            rows.append(value)
    return rows


def _ci95(values: Iterable[float]) -> tuple[float, float]:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("cannot form an interval from no bootstrap values")
    low = ordered[int(0.025 * (len(ordered) - 1))]
    high = ordered[int(0.975 * (len(ordered) - 1))]
    return low, high


def _validate_rows(rows: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    by_profile: dict[str, dict[str, dict[str, Any]]] = {
        profile: {} for profile in PROFILES
    }
    seen: set[tuple[str, str, str]] = set()
    for index, row in enumerate(rows):
        profile = row.get("profile")
        condition = row.get("condition")
        source = row.get("source_run_id")
        if profile not in PROFILES:
            raise ValueError(f"row {index}: unexpected profile {profile!r}")
        if condition not in CONDITIONS:
            raise ValueError(f"row {index}: unexpected condition {condition!r}")
        if not isinstance(source, str) or not source:
            raise ValueError(f"row {index}: missing source identifier")
        if row.get("source_outcome") not in (None, "FC"):
            raise ValueError(f"row {index}: replay source is not FC")
        if not isinstance(row.get("reopened_loop"), bool):
            raise ValueError(f"row {index}: reopened_loop must be boolean")
        key = (profile, source, condition)
        if key in seen:
            raise ValueError(f"duplicate profile/source/condition row: {key}")
        seen.add(key)
        by_profile[profile].setdefault(source, {})[condition] = row

    required = set(CONDITIONS)
    for profile, sources in by_profile.items():
        if not sources:
            raise ValueError(f"{profile}: no replay sources")
        for source, conditions in sources.items():
            if set(conditions) != required:
                raise ValueError(f"{profile}/{source}: incomplete condition triple")
    return by_profile


def _condition_summary(
    sources: dict[str, dict[str, dict[str, Any]]], condition: str
) -> dict[str, Any]:
    rows = [conditions[condition] for conditions in sources.values()]
    reopened = sum(row["reopened_loop"] for row in rows)
    n = len(rows)
    return {
        "records": n,
        "reopened": reopened,
        "reopened_rate": reopened / n,
        "reopened_percent": 100.0 * reopened / n,
    }


def _paired_contrast(
    sources: dict[str, dict[str, dict[str, Any]]],
    baseline: str,
    rng: random.Random,
    n_boot: int,
) -> dict[str, Any]:
    source_ids = sorted(sources)
    differences = [
        float(sources[source]["answer_changed"]["reopened_loop"])
        - float(sources[source][baseline]["reopened_loop"])
        for source in source_ids
    ]
    boot = []
    for _ in range(n_boot):
        sample = [rng.choice(source_ids) for _ in source_ids]
        boot.append(
            statistics.fmean(
                float(sources[source]["answer_changed"]["reopened_loop"])
                - float(sources[source][baseline]["reopened_loop"])
                for source in sample
            )
        )
    low, high = _ci95(boot)
    return {
        "contrast": f"corrected_minus_{PUBLIC_CONDITION_NAMES[baseline]}",
        "paired_sources": len(source_ids),
        "difference": statistics.fmean(differences),
        "difference_percentage_points": 100.0 * statistics.fmean(differences),
        "ci95": [low, high],
        "ci95_percentage_points": [100.0 * low, 100.0 * high],
    }


def summarize(
    rows: list[dict[str, Any]],
    restricted_input_sha256: str,
    n_boot: int = 2000,
    seed: int = 13,
) -> dict[str, Any]:
    if n_boot < 100:
        raise ValueError("n_boot must be at least 100")
    by_profile = _validate_rows(rows)
    rng = random.Random(seed)
    models = []
    for profile in PROFILES:
        sources = by_profile[profile]
        conditions = {
            PUBLIC_CONDITION_NAMES[condition]: _condition_summary(sources, condition)
            for condition in CONDITIONS
        }
        models.append(
            {
                "profile": profile,
                "model_id": MODEL_IDS[profile],
                "source_outcome": "FC",
                "source_count": len(sources),
                "conditions": conditions,
                "paired_contrasts": [
                    _paired_contrast(sources, "style_only", rng, n_boot),
                    _paired_contrast(
                        sources, "wrong_changed_matched", rng, n_boot
                    ),
                ],
            }
        )
    return {
        "schema_version": 1,
        "analysis": "cross_model_fixed_prefix_behavioral_replay",
        "analysis_status": "complete_aggregate_from_restricted_inputs",
        "conditions": {
            "corrected": "answer and visible reasoning rewritten to support the reference",
            "style_only": "wording changed while the original wrong answer is retained",
            "matched_wrong": "answer changed to a different wrong answer of approximately matched form",
        },
        "reopening_definition": "the first replayed judge requests revision and a later round runs",
        "bootstrap": {
            "unit": "source trajectory",
            "resamples": n_boot,
            "seed": seed,
            "interval": "percentile 95%",
        },
        "models": models,
        "restricted_input_sha256": restricted_input_sha256,
        "privacy": {
            "aggregate_only": True,
            "question_text_included": False,
            "reference_answers_included": False,
            "transcripts_included": False,
            "row_identifiers_included": False,
            "row_level_grades_included": False,
            "activation_values_included": False,
            "absolute_paths_included": False,
            "host_identifiers_included": False,
        },
    }


def atomic_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    rows = read_jsonl(args.records)
    payload = summarize(
        rows,
        restricted_input_sha256=sha256_file(args.records),
        n_boot=args.n_boot,
        seed=args.seed,
    )
    if not math.isfinite(
        payload["models"][0]["paired_contrasts"][0]["difference"]
    ):
        raise ValueError("non-finite replay contrast")
    atomic_write(args.output, payload)


if __name__ == "__main__":
    main()

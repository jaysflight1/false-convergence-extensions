#!/usr/bin/env python3
"""Build a reviewer-safe aggregate from restricted cross-model probe outputs.

The input summaries are produced by ``src/probing/probe_hle.py``.  This
exporter deliberately retains fold-level layer choices and aggregate metrics
while dropping all row-level material, paths, upstream Git revisions, and
activation values.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


ANCHORS = (
    "proposer",
    "critic",
    "critic_blockers_label",
    "judge",
    "judge_decision_label",
)
PAPER_ANCHORS = ("critic_blockers_label", "judge_decision_label")
EXPECTED_MODELS = {
    "glm4_32b_0414": {
        "model_id": "zai-org/GLM-4-32B-0414",
        "layers": 61,
        "hidden_size": 6144,
    },
    "llama3_3_70b_instruct": {
        "model_id": "meta-llama/Llama-3.3-70B-Instruct",
        "layers": 80,
        "hidden_size": 8192,
    },
    "mistral_small_3_2_24b_instruct_2506": {
        "model_id": "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
        "layers": 40,
        "hidden_size": 5120,
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_number(value: Any, label: str) -> float:
    if not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    return float(value)


def _parse_mapping(values: list[str], option: str) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"{option} expects PROFILE=PATH, got {value!r}")
        profile, raw_path = value.split("=", 1)
        if profile in parsed:
            raise ValueError(f"duplicate {option} profile: {profile}")
        parsed[profile] = Path(raw_path)
    return parsed


def _sanitize_anchor(profile: str, anchor: str, row: dict[str, Any]) -> dict[str, Any]:
    picked = row.get("picked_layers_per_fold")
    if not isinstance(picked, list) or len(picked) != 5:
        raise ValueError(f"{profile}/{anchor}: expected five picked layers")
    if not all(isinstance(layer, int) and layer >= 0 for layer in picked):
        raise ValueError(f"{profile}/{anchor}: invalid picked layer")
    n_tc = row.get("n_tc")
    n_fc = row.get("n_fc")
    if not isinstance(n_tc, int) or not isinstance(n_fc, int) or min(n_tc, n_fc) <= 0:
        raise ValueError(f"{profile}/{anchor}: invalid class counts")
    return {
        "outer_fold_count": 5,
        "inner_fold_count": 4,
        "picked_layers_per_outer_fold": picked,
        "balanced_accuracy_mean": _require_number(
            row.get("held_out_bal_at_picked_mean"),
            f"{profile}/{anchor} balanced accuracy",
        ),
        "balanced_accuracy_fold_sd": _require_number(
            row.get("held_out_bal_at_picked_std"),
            f"{profile}/{anchor} balanced accuracy fold SD",
        ),
        "auroc_mean": _require_number(
            row.get("held_out_auc_at_picked_mean"),
            f"{profile}/{anchor} AUROC",
        ),
    }


def sanitize_model(
    profile: str,
    summary: dict[str, Any],
    metadata: dict[str, Any],
    summary_sha256: str,
    metadata_sha256: str,
) -> dict[str, Any]:
    expected = EXPECTED_MODELS[profile]
    if metadata.get("model_name") != expected["model_id"]:
        raise ValueError(f"{profile}: unexpected model id")
    loaded = metadata.get("loaded_model_config") or {}
    if loaded.get("n_layers") != expected["layers"]:
        raise ValueError(f"{profile}: unexpected layer count")
    if loaded.get("hidden_size") != expected["hidden_size"]:
        raise ValueError(f"{profile}: unexpected hidden size")

    source_anchors = summary.get("confirmatory_per_anchor")
    if not isinstance(source_anchors, dict) or set(source_anchors) != set(ANCHORS):
        raise ValueError(f"{profile}: expected exactly the five registered anchors")
    counts = {
        (row.get("n_tc"), row.get("n_fc")) for row in source_anchors.values()
    }
    if len(counts) != 1:
        raise ValueError(f"{profile}: anchor cohort counts disagree")
    n_tc, n_fc = counts.pop()

    prompt_hashes = metadata.get("prompt_hashes")
    if not isinstance(prompt_hashes, dict) or set(prompt_hashes) != {
        "proposer",
        "critic",
        "judge",
    }:
        raise ValueError(f"{profile}: incomplete prompt hashes")

    return {
        "profile": profile,
        "model_id": expected["model_id"],
        "cohort": {"n": n_tc + n_fc, "TC": n_tc, "FC": n_fc},
        "configuration": {
            "dtype": metadata.get("quantization"),
            "max_rounds": metadata.get("max_rounds"),
            "max_new_tokens": {
                "proposer": metadata.get("proposer_max_new"),
                "critic": metadata.get("critic_max_new"),
                "judge": metadata.get("judge_max_new"),
            },
            "max_time_seconds": {
                "proposer": metadata.get("proposer_max_time"),
                "critic": metadata.get("critic_max_time"),
                "judge": metadata.get("judge_max_time"),
            },
            "torch_version": metadata.get("torch_version"),
            "transformers_version": metadata.get("transformers_version"),
            "prompt_hashes": prompt_hashes,
            "loaded_model_config": {
                "n_layers": loaded["n_layers"],
                "hidden_size": loaded["hidden_size"],
                "model_type": loaded.get("model_type"),
            },
        },
        "anchors": {
            anchor: _sanitize_anchor(profile, anchor, source_anchors[anchor])
            for anchor in ANCHORS
        },
        "restricted_source_sha256": {
            "probe_summary": summary_sha256,
            "run_metadata": metadata_sha256,
        },
    }


def sanitize(
    summaries: dict[str, dict[str, Any]],
    metadata: dict[str, dict[str, Any]],
    source_hashes: dict[str, dict[str, str]],
) -> dict[str, Any]:
    expected = set(EXPECTED_MODELS)
    if set(summaries) != expected or set(metadata) != expected:
        raise ValueError("probe summaries and metadata must cover exactly three profiles")
    models = [
        sanitize_model(
            profile,
            summaries[profile],
            metadata[profile],
            source_hashes[profile]["summary"],
            source_hashes[profile]["metadata"],
        )
        for profile in EXPECTED_MODELS
    ]
    return {
        "schema_version": 1,
        "analysis": "cross_model_layer_nested_terminal_readouts",
        "analysis_status": "complete_aggregate_from_restricted_inputs",
        "selection_protocol": {
            "grouping": "recorded question identifier",
            "outer_folds": 5,
            "inner_folds": 4,
            "selection_scope": "layer selected inside each outer-training partition separately for each anchor",
            "selection_metric": "mean inner-fold balanced accuracy",
            "classifier": "class-balanced L2 logistic regression",
            "regularization_C": 0.01,
            "positive_class": "TC",
            "shared_cross_architecture_direction": False,
        },
        "paper_reported_anchors": list(PAPER_ANCHORS),
        "models": models,
        "interpretation": {
            "scope": "post-hoc cross-checkpoint extension with train-confined layer selection within anchor",
            "not_established": [
                "joint role-anchor-layer selection adjustment",
                "transfer of a Gemma probe direction",
                "cross-architecture representation equivalence",
            ],
        },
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
            "upstream_git_revisions_included": False,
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
    parser.add_argument("--probe", action="append", default=[], metavar="PROFILE=PATH")
    parser.add_argument("--metadata", action="append", default=[], metavar="PROFILE=PATH")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    probe_paths = _parse_mapping(args.probe, "--probe")
    metadata_paths = _parse_mapping(args.metadata, "--metadata")
    summaries = {
        profile: json.loads(path.read_text(encoding="utf-8"))
        for profile, path in probe_paths.items()
    }
    metadata = {
        profile: json.loads(path.read_text(encoding="utf-8"))
        for profile, path in metadata_paths.items()
    }
    hashes = {
        profile: {
            "summary": sha256_file(probe_paths[profile]),
            "metadata": sha256_file(metadata_paths[profile]),
        }
        for profile in probe_paths
    }
    atomic_write(args.output, sanitize(summaries, metadata, hashes))


if __name__ == "__main__":
    main()

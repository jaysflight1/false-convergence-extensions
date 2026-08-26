#!/usr/bin/env python3
"""Build a content-free registry from the IAB aggregate summaries."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def nested_claims(payload: dict[str, Any]) -> list[dict[str, Any]]:
    global_result = payload["analyses"]["global"]
    cohort = payload["cohort"]
    return [
        {
            "claim_id": "gemma_joint_nested_300_locations",
            "analysis": "fully nested role-anchor-layer selection",
            "cohort": {
                "n": cohort["common_cohort_count"],
                "TC": cohort["common_class_counts"]["TC"],
                "FC": cohort["common_class_counts"]["FC"],
            },
            "balanced_accuracy_mean": global_result["balanced_accuracy"]["mean"],
            "balanced_accuracy_fold_sd": global_result["balanced_accuracy"]["std"],
            "auroc_mean": global_result["auroc"]["mean"],
            "auroc_fold_sd": global_result["auroc"]["std"],
            "pooled_oof_auroc": global_result["pooled_oof"]["auroc"],
            "selected_locations": global_result[
                "selection_frequency_by_anchor_layer"
            ],
        }
    ]


def temporal_claims(payload: dict[str, Any]) -> list[dict[str, Any]]:
    results = payload["results"]
    cohort = payload["cohort"]
    return [
        {
            "claim_id": "gemma_nested_round0_vs_terminal",
            "analysis": "terminal-selected proposer layer within outer train",
            "cohort": {
                "n": cohort["eligible_count"],
                "TC": cohort["eligible_class_counts"]["TC"],
                "FC": cohort["eligible_class_counts"]["FC"],
            },
            "round0_auroc_mean": results["round0_macro_mean_fold_auroc"],
            "terminal_auroc_mean": results["terminal_macro_mean_fold_auroc"],
            "terminal_minus_round0": results["terminal_minus_round0"],
            "metadata_round0_auroc_mean": results[
                "metadata_plus_round0_macro_mean_fold_auroc"
            ],
            "metadata_round0_terminal_auroc_mean": results[
                "metadata_plus_round0_plus_terminal_macro_mean_fold_auroc"
            ],
            "terminal_increment_beyond_metadata_round0": results[
                "terminal_increment_beyond_metadata_and_round0"
            ],
            "selected_layers": [
                row["selected_layer"] for row in results["fold_metrics"]
            ],
        }
    ]


def assigned_replay_claims(payload: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "claim_id": "gemma_assigned_replay_projection_contrasts",
            "analysis": payload["analysis"],
            "cohort": {
                "n_sources": payload["audit"]["unique_source_count"],
                "condition_counts": payload["audit"]["condition_counts"],
                "valid_projection_counts": payload["audit"][
                    "valid_projection_counts"
                ],
            },
            "outcome_conditioning": payload["outcome_conditioning"],
            "contrasts": payload["contrasts"],
            "restricted_input_sha256": payload["restricted_input_sha256"],
        }
    ]


def grading_audit_claims(payload: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "claim_id": "gemma_grading_audit",
            "analysis": payload["analysis"],
            "scope": payload["scope"],
            "automatic_outcome_counts": payload["automatic_outcome_counts"],
            "final_outcome_counts": payload["final_outcome_counts"],
            "human_audit": payload["human_audit"],
            "evidence_boundary": payload["evidence_boundary"],
            "restricted_provenance": payload["restricted_provenance"],
        }
    ]


def crossmodel_probe_claims(payload: dict[str, Any]) -> list[dict[str, Any]]:
    anchors = payload["paper_reported_anchors"]
    return [
        {
            "claim_id": "crossmodel_terminal_readouts",
            "analysis": payload["analysis"],
            "selection_protocol": payload["selection_protocol"],
            "paper_reported_anchors": anchors,
            "models": [
                {
                    "profile": row["profile"],
                    "model_id": row["model_id"],
                    "cohort": row["cohort"],
                    "anchors": {anchor: row["anchors"][anchor] for anchor in anchors},
                }
                for row in payload["models"]
            ],
            "interpretation": payload["interpretation"],
        }
    ]


def crossmodel_replay_claims(payload: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "claim_id": "crossmodel_replay",
            "analysis": payload["analysis"],
            "conditions": payload["conditions"],
            "reopening_definition": payload["reopening_definition"],
            "bootstrap": payload["bootstrap"],
            "models": payload["models"],
            "restricted_input_sha256": payload["restricted_input_sha256"],
        }
    ]


def build(results_root: Path, repo_root: Path | None = None) -> dict[str, Any]:
    if repo_root is None:
        repo_root = results_root.parents[1]
    specifications = [
        (
            results_root / "cross_model" / "probes" / "summary.json",
            crossmodel_probe_claims,
            repo_root / "src" / "probing" / "probe_hle.py",
        ),
        (
            results_root / "cross_model" / "behavioral_replay" / "summary.json",
            crossmodel_replay_claims,
            repo_root / "src" / "replay" / "summarize_cross_model_behavior.py",
        ),
        (
            results_root / "gemma" / "grading_audit" / "summary.json",
            grading_audit_claims,
            repo_root / "src" / "grading" / "build_grading_audit_artifact.py",
        ),
        (
            results_root
            / "gemma"
            / "fully_nested_selection"
            / "summary.json",
            nested_claims,
            repo_root / "src" / "probing" / "fully_nested_probe_selection.py",
        ),
        (
            results_root
            / "gemma"
            / "fully_nested_round0_terminal"
            / "summary.json",
            temporal_claims,
            repo_root / "src" / "probing" / "fully_nested_round0_terminal.py",
        ),
        (
            results_root
            / "gemma"
            / "replay_assigned_projection_contrasts"
            / "summary.json",
            assigned_replay_claims,
            repo_root
            / "src"
            / "replay"
            / "paired_assigned_projection_contrasts.py",
        ),
    ]
    sources = []
    claims = []
    for path, extractor, code_path in specifications:
        if not path.exists():
            continue
        if not code_path.exists():
            raise ValueError(f"Missing analysis code for {path}: {code_path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        relative = path.relative_to(results_root).as_posix()
        digest = sha256_file(path)
        code_relative = code_path.relative_to(repo_root).as_posix()
        code_digest = sha256_file(code_path)
        sources.extend(
            [
                {"kind": "result", "path": relative, "sha256": digest},
                {"kind": "code", "path": code_relative, "sha256": code_digest},
            ]
        )
        for claim in extractor(payload):
            claims.append(
                {
                    **claim,
                    "result_path": relative,
                    "result_sha256": digest,
                    "code_path": code_relative,
                    "code_sha256": code_digest,
                }
            )
    if not claims:
        raise ValueError(f"No recognized aggregate summaries under {results_root}")
    return {
        "schema_version": 1,
        "privacy": "aggregate-only; no restricted HLE or row-level material",
        "sources": sources,
        "claims": claims,
    }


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
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    atomic_write(args.output, build(args.results_root, args.repo_root))


if __name__ == "__main__":
    main()

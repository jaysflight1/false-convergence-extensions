#!/usr/bin/env python3
"""Content-free audit of canonical baseline identity and grading coverage.

The script reads trusted restricted artifacts in place, but writes only
aggregate counts. It never writes questions, answers, rationales, run IDs,
question hashes, paths to individual records, or row-level labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import time
from collections import Counter, defaultdict
from pathlib import Path


CELLS = {
    "proposer_L32": ("proposer", 32),
    "CBL_L47": ("critic_blockers_label", 47),
}


def load_jsonl(path: Path):
    with path.open() as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def canonical_group(record: dict) -> tuple[str, str]:
    question = record.get("question") or {}
    if isinstance(question, dict):
        for key in ("id", "question_id", "qid"):
            if question.get(key):
                return str(question[key]), f"question.{key}"
    return str(record.get("run_id")), "run_id_fallback"


def question_digest(record: dict) -> str:
    question = record.get("question")
    if isinstance(question, str):
        normalized = question.strip()
    else:
        normalized = json.dumps(
            question, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        )
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def inspect_baseline(repo: Path) -> dict:
    runs_dir = repo / "data" / "baseline" / "runs"
    acts_dir = repo / "data" / "baseline" / "acts"
    files = sorted(runs_dir.glob("*.pkl"))
    outcome_counts = Counter()
    run_ids: set[str] = set()
    question_hashes: set[str] = set()
    duplicate_run_ids = 0
    duplicate_question_hashes = 0
    source_index_present = 0
    cell_rows = {name: [] for name in CELLS}
    load_errors = 0

    for path in files:
        try:
            with path.open("rb") as handle:
                record = pickle.load(handle)
        except Exception:
            load_errors += 1
            continue

        run_id = str(record.get("run_id"))
        if run_id in run_ids:
            duplicate_run_ids += 1
        run_ids.add(run_id)

        digest = question_digest(record)
        if digest in question_hashes:
            duplicate_question_hashes += 1
        question_hashes.add(digest)

        if record.get("source_index") is not None:
            source_index_present += 1
        outcome_counts[str(record.get("outcome"))] += 1

        if record.get("outcome") not in {"TC", "FC"}:
            continue
        final_round = len(record.get("rounds") or []) - 1
        if final_round < 0:
            continue
        for name, (anchor, _layer) in CELLS.items():
            activation = acts_dir / f"{run_id}_r{final_round}_{anchor}.npy"
            if activation.exists():
                group, source = canonical_group(record)
                cell_rows[name].append((run_id, digest, group, source))

    cells = {}
    for name, rows in cell_rows.items():
        cells[name] = {
            "eligible_rows": len(rows),
            "unique_run_ids": len({row[0] for row in rows}),
            "unique_question_content_hashes": len({row[1] for row in rows}),
            "unique_canonical_groups": len({row[2] for row in rows}),
            "canonical_group_source_counts": dict(
                Counter(row[3] for row in rows)
            ),
            "run_id_is_one_to_one_with_question_content": (
                len(rows)
                == len({row[0] for row in rows})
                == len({row[1] for row in rows})
            ),
        }

    return {
        "baseline_pickle_count": len(files),
        "loaded_pickle_count": len(files) - load_errors,
        "load_error_count": load_errors,
        "unique_run_id_count": len(run_ids),
        "duplicate_run_id_count": duplicate_run_ids,
        "unique_question_content_count": len(question_hashes),
        "duplicate_question_content_count": duplicate_question_hashes,
        "source_index_field_present_count": source_index_present,
        "outcome_counts": dict(outcome_counts),
        "cells": cells,
    }


def inspect_manifest_mappings(repo: Path) -> dict:
    paths = sorted((repo / "manifests").rglob("*.jsonl"))
    paths += sorted(
        (repo / "counterfactual" / "manifests").rglob("sources.jsonl")
    )
    run_to_source: dict[str, set[str]] = defaultdict(set)
    for path in paths:
        for row in load_jsonl(path):
            if row.get("run_id") is None or row.get("source_index") is None:
                continue
            run_to_source[str(row["run_id"])].add(str(row["source_index"]))

    source_to_runs: dict[str, set[str]] = defaultdict(set)
    for run_id, source_indices in run_to_source.items():
        for source_index in source_indices:
            source_to_runs[source_index].add(run_id)

    return {
        "manifest_files_scanned": len(paths),
        "mapped_run_id_count": len(run_to_source),
        "run_ids_with_consistent_mapping": sum(
            len(values) == 1 for values in run_to_source.values()
        ),
        "run_ids_with_conflicting_mapping": sum(
            len(values) > 1 for values in run_to_source.values()
        ),
        "mapped_source_index_count": len(source_to_runs),
        "source_indices_mapping_to_one_run": sum(
            len(values) == 1 for values in source_to_runs.values()
        ),
        "source_indices_mapping_to_multiple_runs": sum(
            len(values) > 1 for values in source_to_runs.values()
        ),
        "maximum_runs_per_source_index": max(
            (len(values) for values in source_to_runs.values()), default=0
        ),
    }


def inspect_grading(repo: Path, documented_fc_to_tc_count: int) -> dict:
    audit_path = repo / "analysis" / "grading" / "grading_audit.jsonl"
    rows = list(load_jsonl(audit_path))
    current_baseline_names = {
        path.name for path in (repo / "data" / "baseline" / "runs").glob("*.pkl")
    }
    covered_current = set()
    datasets = Counter()
    for row in rows:
        datasets[str(row.get("dataset"))] += 1
        raw_path = row.get("pkl_path")
        if raw_path and Path(str(raw_path)).name in current_baseline_names:
            covered_current.add(Path(str(raw_path)).name)

    return {
        "available_audit_rows": len(rows),
        "unique_current_baseline_files_covered": len(covered_current),
        "audit_dataset_breakdown": dict(datasets),
        "full_submitted_baseline_coverage_in_artifact": (
            len(covered_current) == len(current_baseline_names)
        ),
        "documented_fc_to_tc_correction_count": documented_fc_to_tc_count,
        "documented_correction_count_source": (
            "Author-specified count, cross-referenced to "
            "analysis/grading/manual_regrade_changelog.md; the Markdown is "
            "not a machine-readable submitted-pool label mapping."
        ),
        "independent_second_annotator_fields_present": False,
        "artifact_limit": (
            "The checked-in audit artifact does not contain a full submitted-"
            "pool automatic-to-final label mapping. A claimed full human audit "
            "therefore remains author-reported unless that separate record is "
            "provided."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--documented-fc-to-tc", type=int, default=3)
    args = parser.parse_args()
    started = time.time()

    baseline = inspect_baseline(args.repo)
    mappings = inspect_manifest_mappings(args.repo)
    grading = inspect_grading(args.repo, args.documented_fc_to_tc)
    cells_one_to_one = all(
        cell["run_id_is_one_to_one_with_question_content"]
        for cell in baseline["cells"].values()
    )
    output = {
        "analysis": "restricted_artifact_identity_and_grading_coverage_audit",
        "analysis_timing": "post_submission_post_hoc_robustness",
        "created_at_utc": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
        ),
        "baseline": baseline,
        "manifest_mappings": mappings,
        "grading": grading,
        "grouping_conclusion": {
            "run_id_fallback_used": True,
            "all_probe_rows_have_unique_question_content": cells_one_to_one,
            "question_level_equivalence": (
                "For the submitted TC/FC probe pools, every eligible run has "
                "unique question content and every question occurs once. "
                "Consequently, grouping by run_id is exactly equivalent to "
                "grouping by question for these analyses; it is not repeated-"
                "question trajectory leakage."
                if cells_one_to_one
                else "One-to-one equivalence was not established."
            ),
        },
        "privacy": {
            "restricted_content_fields_written": False,
            "row_level_identifiers_written": False,
            "question_hashes_written": False,
        },
        "elapsed_seconds": time.time() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

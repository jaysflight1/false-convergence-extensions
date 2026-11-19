"""Aggregate-only checks of prepared, replayed, and original records.

This checks record consistency, not answer correctness or rewrite quality.
Inputs are restricted; no research text or row identifiers enter the output.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def jsonl(path):
    # JSONL records are separated by LF; Unicode separators can occur inside strings.
    return [json.loads(line) for line in Path(path).read_text().split("\n") if line.strip()]


def index_unique(rows, fields):
    indexed = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        if key in indexed:
            raise ValueError("Duplicate source or manifest key")
        indexed[key] = row
    return indexed


def summarize(sources, manifests, runtime_inputs, replay_records):
    source_by = index_unique(sources, ("run_id",))
    manifest_by = index_unique(manifests, ("run_id", "condition"))
    if not sources or not manifests:
        raise ValueError("Source and manifest inputs must be nonempty")
    conditions = {}
    for condition in sorted({row["condition"] for row in manifests}):
        rows = [row for row in manifests if row["condition"] == condition]
        counts = dict(n=len(rows), original_hash_matches=0, replacement_hash_matches=0)
        for row in rows:
            key = (row["run_id"],)
            if key not in source_by:
                raise ValueError("Manifest references an unavailable source")
            counts["original_hash_matches"] += sha(source_by[key]["original_proposer_input"]) == row["original_proposer_input_sha256"]
            counts["replacement_hash_matches"] += sha(row["counterfactual_proposer_input"]) == row["counterfactual_proposer_input_sha256"]
        conditions[condition] = counts
    runtime_by = defaultdict(list)
    for row in runtime_inputs:
        runtime_by[row["source_run_id"], row["condition"]].append(row)
    matches = conflicts = unmatched = 0
    for key, rows in runtime_by.items():
        if key not in manifest_by:
            unmatched += 1
            continue
        expected = manifest_by[key]["counterfactual_proposer_input"]
        if all(row["counterfactual_proposer_input"] == expected for row in rows):
            matches += 1
        else:
            conflicts += 1
    result_keys = {(row["source_run_id"], row["condition"]) for row in replay_records}
    return {
        "source_count": len(sources), "manifest_rows": len(manifests),
        "conditions": conditions,
        "runtime_input_coverage": {
            "saved_rows": len(runtime_inputs), "unique_condition_keys": len(runtime_by),
            "duplicate_rows": len(runtime_inputs) - len(runtime_by),
            "exact_manifest_matches": matches, "conflicting_condition_keys": conflicts,
            "keys_not_in_manifests": unmatched,
        },
        "replay_result_coverage": {
            "unique_condition_keys": len(result_keys),
            "keys_present_in_manifests": len(result_keys & set(manifest_by)),
            "results_missing_manifest": len(result_keys - set(manifest_by)),
            "manifest_keys_missing_results": len(set(manifest_by) - result_keys),
        },
    }


def source_record_summary(sources, original_records):
    records = index_unique(original_records, ("run_id",))
    counts = dict(sources=len(sources), outcome_FC=0,
                  terminal_proposer_text_matches=0, intervention_round_matches=0)
    for source in sources:
        key = (source["run_id"],)
        if key not in records:
            raise ValueError("Original record is missing")
        record = records[key]
        rounds = record["rounds"]
        counts["outcome_FC"] += record.get("outcome") == "FC"
        counts["terminal_proposer_text_matches"] += rounds[-1]["proposer"] == source["original_proposer_input"]
        counts["intervention_round_matches"] += len(rounds) - 1 == source["intervention_round"]
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-dir", type=Path, required=True)
    parser.add_argument("--replay-records", type=Path, required=True)
    parser.add_argument("--runs-dir", type=Path)
    parser.add_argument("--trust-study-pickles", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.runs_dir and not args.trust_study_pickles:
        parser.error("Original run pickles require explicit trust; use verified study records only")
    sources, manifests, inputs = [], [], []
    source_files = sorted(args.private_dir.glob("manifests*__sources.jsonl"))
    manifest_files = sorted(args.private_dir.glob("manifests*with_wrong_changed_pending.jsonl"))
    input_files = sorted(args.private_dir.glob("fc_to_tc*_inputs.jsonl"))
    for path in source_files: sources.extend(jsonl(path))
    for path in manifest_files: manifests.extend(jsonl(path))
    for path in input_files: inputs.extend(jsonl(path))
    output = {
        "schema_version": 1,
        "scope": "Record consistency only; not independent semantic grading or a test of rewrite quality.",
        "preparation_manifest_files": len(manifest_files),
        "record_integrity": summarize(sources, manifests, inputs, jsonl(args.replay_records)),
    }
    if args.runs_dir:
        from src.iclr_cpu.recover import plain_load
        original_records = [plain_load(path) for path in sorted(args.runs_dir.glob("*.pkl"))]
        output["source_record_consistency"] = source_record_summary(sources, original_records)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as handle:
        json.dump(output, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps({"status": "complete", "source_count": len(sources), "manifest_rows": len(manifests)}))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build a reviewer-safe aggregate from the restricted Gemma grading audit.

The restricted bundle contains HLE content, run identifiers, row-level grades,
and the named auditor attestation. None of those fields are copied to the
public output. The exporter verifies the private hashes and census arithmetic,
then writes only aggregate counts and content hashes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


ALLOWED_OUTCOMES = {"TC", "FC", "TN", "FN"}
ALLOWED_DECISIONS = {"agree", "correct"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected an object at {path}:{line_number}")
            yield value


def require_equal(actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        raise ValueError(f"{label}: expected {expected!r}, found {actual!r}")


def build(restricted_root: Path) -> dict[str, Any]:
    ledger_path = restricted_root / "correction_ledger.json"
    bundle_root = restricted_root / "full_bundle"
    manifest_path = bundle_root / "manifest.json"
    records_path = bundle_root / "graded_records.jsonl"
    changed_path = bundle_root / "changed_cases.jsonl"
    attestation_path = bundle_root / "AUDITOR_ATTESTATION.md"

    for path in (
        ledger_path,
        manifest_path,
        records_path,
        changed_path,
        attestation_path,
    ):
        if not path.is_file():
            raise ValueError(f"Missing restricted grading-audit input: {path}")

    manifest = read_json(manifest_path)
    ledger = read_json(ledger_path)
    require_equal(
        sha256_file(ledger_path),
        manifest["correction_ledger_sha256"],
        "correction ledger SHA-256",
    )
    artifact_hashes = manifest["artifact_hashes"]
    for filename, path in (
        ("graded_records.jsonl", records_path),
        ("changed_cases.jsonl", changed_path),
        ("AUDITOR_ATTESTATION.md", attestation_path),
    ):
        require_equal(
            sha256_file(path), artifact_hashes[filename], f"{filename} SHA-256"
        )

    corrections = ledger["corrections"]
    if not isinstance(corrections, list):
        raise ValueError("corrections must be a list")
    require_equal(len(corrections), manifest["correction_count"], "correction count")
    correction_ids = {str(row["run_id"]) for row in corrections}
    require_equal(len(correction_ids), len(corrections), "unique correction IDs")

    automatic_outcomes: Counter[str] = Counter()
    final_outcomes: Counter[str] = Counter()
    decisions: Counter[str] = Counter()
    transitions: Counter[str] = Counter()
    label_provenance: Counter[str] = Counter()
    row_attestation_status: Counter[str] = Counter()
    corrected_record_ids: set[str] = set()
    n_records = 0

    for row in read_jsonl(records_path):
        n_records += 1
        automatic = row["automatic_grading"]
        human = row["human_audit"]
        automatic_outcome = str(automatic["outcome"])
        final_outcome = str(human["final_outcome"])
        decision = str(human["decision"])
        if automatic_outcome not in ALLOWED_OUTCOMES:
            raise ValueError(f"Unexpected automatic outcome: {automatic_outcome}")
        if final_outcome not in ALLOWED_OUTCOMES:
            raise ValueError(f"Unexpected final outcome: {final_outcome}")
        if decision not in ALLOWED_DECISIONS:
            raise ValueError(f"Unexpected human decision: {decision}")
        automatic_outcomes[automatic_outcome] += 1
        final_outcomes[final_outcome] += 1
        decisions[decision] += 1
        transition = human.get("transition")
        if transition:
            transitions[str(transition)] += 1
        label_provenance[str(automatic["label_provenance"])] += 1
        row_attestation_status[str(human.get("attestation_status"))] += 1
        if decision == "correct":
            corrected_record_ids.add(str(row["run_id"]))

    changed_record_ids = {str(row["run_id"]) for row in read_jsonl(changed_path)}
    require_equal(n_records, manifest["graded_records"], "graded record count")
    require_equal(corrected_record_ids, correction_ids, "corrected record set")
    require_equal(changed_record_ids, correction_ids, "changed-case record set")
    require_equal(sum(automatic_outcomes.values()), n_records, "automatic census total")
    require_equal(sum(final_outcomes.values()), n_records, "final census total")
    require_equal(decisions["correct"], len(corrections), "corrected decision count")
    require_equal(decisions["agree"] + decisions["correct"], n_records, "decision total")
    require_equal(
        row_attestation_status,
        Counter({"pending": n_records}),
        "row-export attestation status",
    )
    require_equal(
        manifest["source_records"],
        manifest["graded_records"] + manifest["incomplete_or_ungraded_records"],
        "source-record partition",
    )
    require_equal(int(ledger["unresolved_count"]), 0, "unresolved audit cases")

    ledger_transitions = Counter(
        f"{row['from']}_to_{row['to']}" for row in corrections
    )
    require_equal(transitions, ledger_transitions, "transition census")
    error_types = Counter(str(row["error_type"]) for row in corrections)
    subtypes = Counter(str(row["subtype"]) for row in corrections)

    return {
        "schema_version": 1,
        "analysis": "gemma_human_grading_audit_census",
        "evidence_status": "aggregate_verified_from_restricted_bundle",
        "scope": {
            "collected_trajectories": int(manifest["source_records"]),
            "graded_trajectories": int(manifest["graded_records"]),
            "incomplete_or_ungraded_trajectories": int(
                manifest["incomplete_or_ungraded_records"]
            ),
            "human_auditor_count": int(ledger["auditor_count"]),
            "cases_reviewed": n_records,
            "materials_available_to_auditor": list(ledger["auditor_access"]),
            "second_human_agreement_measured": False,
            "unresolved_cases": int(ledger["unresolved_count"]),
        },
        "automatic_outcome_counts": dict(sorted(automatic_outcomes.items())),
        "final_outcome_counts": dict(sorted(final_outcomes.items())),
        "human_audit": {
            "automatic_labels_retained": int(decisions["agree"]),
            "automatic_label_retention_rate": decisions["agree"] / n_records,
            "labels_corrected": int(decisions["correct"]),
            "overall_correction_rate": decisions["correct"] / n_records,
            "automatic_fc_correction_rate": (
                transitions["FC_to_TC"] / automatic_outcomes["FC"]
            ),
            "correction_transition_counts": dict(sorted(transitions.items())),
            "correction_error_type_counts": dict(sorted(error_types.items())),
            "correction_subtype_counts": dict(sorted(subtypes.items())),
            "attestation_status": str(manifest["attestation_status"]),
            "row_export_preceded_final_attestation": True,
            "automatic_label_provenance_counts": dict(
                sorted(label_provenance.items())
            ),
        },
        "evidence_boundary": {
            "pre_correction_records_preserved": bool(
                ledger["pre_correction_records_preserved"]
            ),
            "pre_correction_mapping_provenance": str(
                ledger["pre_correction_mapping_provenance"]
            ),
            "unchanged_case_decisions": (
                "Reconstructed from the approved full-census attestation and the "
                "complete six-correction ledger; individual audit clicks were not "
                "preserved."
            ),
            "interpretation": (
                "This is one-human-versus-automatic review coverage, not "
                "human-human inter-annotator agreement."
            ),
            "scope_limitation": (
                "The audit assessed answer equivalence to supplied HLE references; "
                "it was not an independent expert re-solution of every question or "
                "validation of every reference answer."
            ),
        },
        "restricted_provenance": {
            "correction_ledger_sha256": sha256_file(ledger_path),
            "graded_records_sha256": sha256_file(records_path),
            "changed_cases_sha256": sha256_file(changed_path),
            "auditor_attestation_sha256": sha256_file(attestation_path),
            "restricted_manifest_sha256": sha256_file(manifest_path),
        },
        "privacy": {
            "aggregate_only": True,
            "contains_questions_or_answers": False,
            "contains_transcripts_or_rationales": False,
            "contains_run_identifiers": False,
            "contains_row_level_grades": False,
            "contains_auditor_identity": False,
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
    parser.add_argument("--restricted-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    atomic_write(args.output, build(args.restricted_root))


if __name__ == "__main__":
    main()

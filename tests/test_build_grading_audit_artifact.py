import hashlib
import json
from pathlib import Path

import pytest

from grading.build_grading_audit_artifact import build


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


def make_row(run_id: str, automatic: str, final: str, decision: str) -> dict:
    corrected = decision == "correct"
    return {
        "run_id": run_id,
        "automatic_grading": {
            "outcome": automatic,
            "label_provenance": (
                "reconstructed_by_reversing_documented_FC_to_TC_correction"
                if corrected
                else "preserved_in_current_source_pickle"
            ),
        },
        "human_audit": {
            "final_outcome": final,
            "decision": decision,
            "transition": "FC_to_TC" if corrected else None,
            "attestation_status": "pending",
        },
    }


def make_bundle(root: Path) -> Path:
    restricted = root / "restricted"
    bundle = restricted / "full_bundle"
    ledger = {
        "audit_scope": "All four graded trajectories",
        "auditor_count": 1,
        "auditor_access": [
            "question",
            "HLE reference answer",
            "terminal proposer response",
            "GPT-4o verdict and rationale",
        ],
        "unresolved_count": 0,
        "pre_correction_records_preserved": False,
        "pre_correction_mapping_provenance": "Reconstructed from correction ledger.",
        "corrections": [
            {
                "run_id": "private-2",
                "from": "FC",
                "to": "TC",
                "error_type": "answer_equivalence",
                "subtype": "units",
                "rationale": "PRIVATE_RATIONALE_SENTINEL",
            }
        ],
    }
    ledger_path = restricted / "correction_ledger.json"
    write_json(ledger_path, ledger)
    rows = [
        make_row("private-1", "TC", "TC", "agree"),
        make_row("private-2", "FC", "TC", "correct"),
        make_row("private-3", "FC", "FC", "agree"),
        make_row("private-4", "TN", "TN", "agree"),
    ]
    records_path = bundle / "graded_records.jsonl"
    changed_path = bundle / "changed_cases.jsonl"
    attestation_path = bundle / "AUDITOR_ATTESTATION.md"
    write_jsonl(records_path, rows)
    write_jsonl(changed_path, [rows[1]])
    attestation_path.write_text(
        "Status: APPROVED\nAuditor: Private Person\n", encoding="utf-8"
    )
    write_json(
        bundle / "manifest.json",
        {
            "source_records": 5,
            "graded_records": 4,
            "incomplete_or_ungraded_records": 1,
            "correction_count": 1,
            "attestation_status": "approved",
            "correction_ledger_sha256": digest(ledger_path),
            "artifact_hashes": {
                "graded_records.jsonl": digest(records_path),
                "changed_cases.jsonl": digest(changed_path),
                "AUDITOR_ATTESTATION.md": digest(attestation_path),
            },
        },
    )
    return restricted


def test_builds_aggregate_without_private_rows(tmp_path: Path) -> None:
    payload = build(make_bundle(tmp_path))
    assert payload["scope"]["graded_trajectories"] == 4
    assert payload["automatic_outcome_counts"] == {"FC": 2, "TC": 1, "TN": 1}
    assert payload["final_outcome_counts"] == {"FC": 1, "TC": 2, "TN": 1}
    assert payload["human_audit"]["automatic_labels_retained"] == 3
    assert payload["human_audit"]["automatic_label_retention_rate"] == 0.75
    assert payload["human_audit"]["overall_correction_rate"] == 0.25
    assert payload["human_audit"]["automatic_fc_correction_rate"] == 0.5
    assert payload["human_audit"]["correction_transition_counts"] == {
        "FC_to_TC": 1
    }
    rendered = json.dumps(payload)
    assert "private-" not in rendered
    assert "Private Person" not in rendered
    assert "PRIVATE_RATIONALE_SENTINEL" not in rendered


def test_rejects_hash_mismatch(tmp_path: Path) -> None:
    restricted = make_bundle(tmp_path)
    (restricted / "correction_ledger.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        build(restricted)

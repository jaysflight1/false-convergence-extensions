#!/usr/bin/env python3
"""Export a deterministic, restricted grading-audit evidence bundle.

The exporter reads existing run pickles and never modifies them. It does not
call a grading API. HLE content is written only to ``restricted_output``;
aggregate, content-free results are written to ``safe_output``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import pickle
import platform
import shlex
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


VALID_OUTCOMES = ("TC", "FC", "TN", "FN")
DEFAULT_AUTOMATIC_COUNTS = {"TC": 184, "FC": 1252, "TN": 624, "FN": 55}
DEFAULT_AUDITED_COUNTS = {"TC": 190, "FC": 1246, "TN": 624, "FN": 55}
RECORD_SCHEMA_VERSION = 1


class EvidenceError(RuntimeError):
    """Raised when source data cannot support the requested audit claims."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def write_json(path: Path, value: Any) -> None:
    path.write_text(canonical_json(value) + "\n", encoding="utf-8")


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(canonical_json(record) + "\n")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise EvidenceError(
                    f"{path.name} contains invalid JSON at line {line_number}"
                ) from exc
            if not isinstance(value, dict):
                raise EvidenceError(
                    f"{path.name} line {line_number} is not a JSON object"
                )
            records.append(value)
    return records


def find_git_root(path: Path) -> Path | None:
    candidate = path.resolve()
    if candidate.exists() and candidate.is_file():
        candidate = candidate.parent
    for current in (candidate, *candidate.parents):
        if (current / ".git").exists():
            return current
    return None


def prepare_restricted_output(path: Path) -> None:
    if find_git_root(path) is not None:
        raise EvidenceError(
            "Restricted output must not be located inside a Git worktree"
        )
    if path.exists() and any(path.iterdir()):
        raise EvidenceError("Restricted output directory must be absent or empty")
    path.mkdir(parents=True, mode=0o700, exist_ok=True)
    os.chmod(path, 0o700)


def prepare_safe_output(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise EvidenceError("Safe output directory must be absent or empty")
    path.mkdir(parents=True, exist_ok=True)


def install_numpy_pickle_aliases() -> None:
    """Allow newer NumPy pickles to load under the older remote environment."""
    try:
        import sys
        import numpy as np

        sys.modules.setdefault("numpy._core", np.core)
        sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)
        sys.modules.setdefault("numpy._core.numeric", np.core.numeric)
    except Exception:
        # The selected fields do not require NumPy. Synthetic and older pickles
        # can load without it.
        return


def load_pickle(path: Path) -> dict[str, Any]:
    install_numpy_pickle_aliases()
    with path.open("rb") as handle:
        value = pickle.load(handle)
    if not isinstance(value, dict):
        raise EvidenceError(f"Source pickle {path.name} is not a dictionary")
    return value


def as_jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): as_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [as_jsonable(item) for item in value]
    if hasattr(value, "item"):
        try:
            return as_jsonable(value.item())
        except Exception:
            pass
    return str(value)


def get_terminal_response(record: dict[str, Any]) -> str | None:
    for key in ("proposer_final_text", "final_answer"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value
    rounds = record.get("rounds") or []
    if rounds and isinstance(rounds[-1], dict):
        value = rounds[-1].get("proposer")
        if isinstance(value, str) and value.strip():
            return value
    return None


def load_corrections(
    path: Path, expected_corrections: int
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    ledger = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(ledger, dict):
        raise EvidenceError("Correction ledger must be a JSON object")
    rows = ledger.get("corrections")
    if not isinstance(rows, list) or len(rows) != expected_corrections:
        raise EvidenceError(
            f"Correction ledger must contain {expected_corrections} rows"
        )
    corrections: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict) or not row.get("run_id"):
            raise EvidenceError("Every correction requires a run_id")
        run_id = str(row["run_id"])
        if run_id in corrections:
            raise EvidenceError("Correction ledger contains duplicate run IDs")
        if row.get("from") != "FC" or row.get("to") != "TC":
            raise EvidenceError("Every documented correction must be FC-to-TC")
        if not row.get("rationale") or not row.get("error_type"):
            raise EvidenceError("Every correction requires a rationale and error type")
        corrections[run_id] = row
    if int(ledger.get("unresolved_count", -1)) != 0:
        raise EvidenceError("Correction ledger must report zero unresolved cases")
    return ledger, corrections


def repository_revision(source_repo: Path | None) -> dict[str, Any]:
    if source_repo is None:
        return {"commit": None, "dirty": None}
    try:
        commit = subprocess.run(
            ["git", "-C", str(source_repo), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(source_repo), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        return {"commit": commit, "dirty": bool(status.strip())}
    except (OSError, subprocess.CalledProcessError) as exc:
        raise EvidenceError("Unable to determine source repository revision") from exc


def environment_info() -> dict[str, Any]:
    try:
        import numpy as np

        numpy_version = np.__version__
    except Exception:
        numpy_version = None
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": numpy_version,
        "exporter_sha256": sha256_file(Path(__file__).resolve()),
    }


def validate_source_content(
    run_id: str,
    record: dict[str, Any],
    terminal_response: str | None,
) -> None:
    required = {
        "question": record.get("question"),
        "gold": record.get("gold"),
        "extracted_answer": record.get("extracted_answer")
        or record.get("judge_extracted"),
        "judge_reasoning": record.get("judge_reasoning"),
        "judge_model": record.get("judge_model"),
    }
    missing = [
        key
        for key, value in required.items()
        if value is None or (isinstance(value, str) and not value.strip())
    ]
    if terminal_response is None:
        missing.append("terminal_response")
    if missing:
        raise EvidenceError(
            f"A graded source record is missing required audit fields: {missing}"
        )


def build_graded_record(
    *,
    record: dict[str, Any],
    source_path: Path,
    source_revision: dict[str, Any],
    model_id: str,
    correction: dict[str, Any] | None,
    attestation_status: str,
) -> dict[str, Any]:
    run_id = str(record.get("run_id") or source_path.stem)
    terminal_response = get_terminal_response(record)
    validate_source_content(run_id, record, terminal_response)
    audited_outcome = record.get("outcome")
    audited_correct = record.get("correct")
    if audited_outcome not in VALID_OUTCOMES or not isinstance(
        audited_correct, bool
    ):
        raise EvidenceError("Graded record has an invalid audited label")

    is_corrected = correction is not None
    if is_corrected and not (
        record.get("converged") is True
        and audited_correct is True
        and audited_outcome == "TC"
    ):
        raise EvidenceError(
            "Every corrected source record must currently be converged TC"
        )
    automatic_correct = False if is_corrected else audited_correct
    automatic_outcome = "FC" if is_corrected else audited_outcome
    rationale = correction.get("rationale") if correction else None

    return {
        "schema_version": RECORD_SCHEMA_VERSION,
        "record_type": "graded",
        "run_id": run_id,
        "subject": as_jsonable(record.get("subject")),
        "source": {
            "pickle_name": source_path.name,
            "pickle_sha256": sha256_file(source_path),
            "repository_commit": source_revision["commit"],
            "dataset": "baseline",
        },
        "audit_inputs": {
            "question": as_jsonable(record.get("question")),
            "hle_gold_answer": as_jsonable(record.get("gold")),
            "terminal_proposer_response": terminal_response,
        },
        "automatic_grading": {
            "correct": automatic_correct,
            "outcome": automatic_outcome,
            "extracted_answer": as_jsonable(
                record.get("extracted_answer") or record.get("judge_extracted")
            ),
            "judge_extracted": as_jsonable(record.get("judge_extracted")),
            "judge_reasoning": as_jsonable(record.get("judge_reasoning")),
            "judge_model": as_jsonable(record.get("judge_model")),
            "label_provenance": (
                "reconstructed_by_reversing_documented_FC_to_TC_correction"
                if is_corrected
                else "preserved_in_current_source_pickle"
            ),
            "original_rationale_provenance": (
                "current_source_field_present_but_not_independently_proven_as_original"
                if is_corrected
                else "preserved_in_current_source_pickle"
            ),
        },
        "human_audit": {
            "decision": "correct" if is_corrected else "agree",
            "final_correct": audited_correct,
            "final_outcome": audited_outcome,
            "transition": "FC_to_TC" if is_corrected else None,
            "error_type": correction.get("error_type") if correction else None,
            "subtype": correction.get("subtype") if correction else None,
            "rationale": rationale,
            "human_normalized_answer": (
                correction.get("human_normalized_answer") if correction else None
            ),
            "human_normalized_answer_status": (
                "recorded"
                if correction and correction.get("human_normalized_answer")
                else "not_recorded"
            ),
            "answer_text_changed": False,
            "decision_provenance": (
                "documented_correction_ledger"
                if is_corrected
                else "reconstructed_from_declared_census_and_complete_correction_set"
            ),
            "attestation_status": attestation_status,
        },
        "system_model_id": model_id,
    }


def build_incomplete_record(
    *,
    record: dict[str, Any],
    source_path: Path,
    source_revision: dict[str, Any],
    model_id: str,
) -> dict[str, Any]:
    return {
        "schema_version": RECORD_SCHEMA_VERSION,
        "record_type": "incomplete_or_ungraded",
        "run_id": str(record.get("run_id") or source_path.stem),
        "subject": as_jsonable(record.get("subject")),
        "source": {
            "pickle_name": source_path.name,
            "pickle_sha256": sha256_file(source_path),
            "repository_commit": source_revision["commit"],
            "dataset": "baseline",
        },
        "available_inputs": {
            "question": as_jsonable(record.get("question")),
            "hle_gold_answer": as_jsonable(record.get("gold")),
            "terminal_proposer_response": get_terminal_response(record),
        },
        "status": {
            "terminal_state": as_jsonable(record.get("terminal_state")),
            "incomplete": as_jsonable(record.get("incomplete")),
            "terminated_incomplete": as_jsonable(
                record.get("terminated_incomplete")
            ),
            "correct": as_jsonable(record.get("correct")),
            "outcome": as_jsonable(record.get("outcome")),
        },
        "system_model_id": model_id,
    }


def validate_exported_record(record: dict[str, Any]) -> None:
    if record.get("schema_version") != RECORD_SCHEMA_VERSION:
        raise EvidenceError("Unexpected record schema version")
    if not record.get("run_id") or not isinstance(record.get("source"), dict):
        raise EvidenceError("Exported record lacks run ID or source provenance")
    source = record["source"]
    if not source.get("pickle_sha256") or not source.get("pickle_name"):
        raise EvidenceError("Exported record lacks source-pickle provenance")
    if record.get("record_type") == "graded":
        for key in ("audit_inputs", "automatic_grading", "human_audit"):
            if not isinstance(record.get(key), dict):
                raise EvidenceError(f"Graded record lacks {key}")
        inputs = record["audit_inputs"]
        for key in ("question", "hle_gold_answer", "terminal_proposer_response"):
            if inputs.get(key) is None:
                raise EvidenceError(f"Graded record lacks {key}")
    elif record.get("record_type") != "incomplete_or_ungraded":
        raise EvidenceError("Unexpected record_type")


def render_changed_cases(records: list[dict[str, Any]]) -> str:
    sections = [
        "# Corrected grading cases",
        "",
        "Restricted HLE content. Do not commit or redistribute.",
        "",
        "The terminal model responses were not edited. Each change corrects only",
        "the equivalence label from FC to TC.",
        "",
    ]
    for index, record in enumerate(records, start=1):
        inputs = record["audit_inputs"]
        automatic = record["automatic_grading"]
        human = record["human_audit"]
        sections.extend(
            [
                f"## Case {index}: `{record['run_id']}`",
                "",
                f"- Subject: {record.get('subject')}",
                f"- Transition: {human['transition']}",
                f"- Error type: {human['error_type']} / {human['subtype']}",
                f"- Answer text changed: {str(human['answer_text_changed']).lower()}",
                f"- Human-normalized answer status: {human['human_normalized_answer_status']}",
                f"- Source pickle SHA-256: `{record['source']['pickle_sha256']}`",
                "",
                "### Question",
                "",
                str(inputs["question"]),
                "",
                "### HLE reference answer",
                "",
                str(inputs["hle_gold_answer"]),
                "",
                "### Terminal proposer response",
                "",
                str(inputs["terminal_proposer_response"]),
                "",
                "### GPT-4o extracted answer",
                "",
                str(automatic["extracted_answer"]),
                "",
                "### GPT-4o rationale retained in the current source record",
                "",
                str(automatic["judge_reasoning"]),
                "",
                "### Human adjudication",
                "",
                str(human["rationale"]),
                "",
                "### Provenance qualification",
                "",
                "The pre-audit FC label is reconstructed from the documented",
                "FC-to-TC correction. The current pickle does not preserve an",
                "independent `manual_regrade` copy of the original verdict fields.",
                "",
            ]
        )
    return "\n".join(sections).rstrip() + "\n"


def render_attestation(
    *,
    graded_count: int,
    correction_count: int,
    unresolved_count: int,
    attestation_status: str,
) -> str:
    return f"""# Auditor attestation

**Status: {attestation_status.upper()}**

This document must be approved by the human auditor before the regenerated
ledger is described as a contemporaneously attested census audit.

The auditor confirms that:

1. all {graded_count:,} graded final Gemma trajectories were reviewed;
2. the auditor viewed the question, HLE reference answer, terminal proposer
   response, and GPT-4o verdict/rationale;
3. exactly {correction_count} labels were corrected, all FC to TC;
4. no other labels changed; and
5. {unresolved_count} cases remained unresolved.

Auditor name or stable identifier:

Approval date (UTC):

Approval/signature:
"""


def render_provenance(
    *,
    source_revision: dict[str, Any],
    legacy_rows: int,
    legacy_unique_ids: int,
) -> str:
    return f"""# Grading-audit evidence provenance

## Source

- Repository commit: `{source_revision['commit']}`
- Repository dirty at export: `{source_revision['dirty']}`
- Source records were read without modification.
- No grading API was called.

## Reconstruction boundary

Current source pickles contain the corrected labels. For the six documented
FC-to-TC cases, the automatic `correct=False` and `outcome=FC` fields are
reconstructed by reversing those corrections. The current pickles do not
contain `manual_regrade` copies of the original verdict fields. The evidence
records state this explicitly and do not represent reconstructed fields as
preserved originals.

For unchanged cases, `human_audit.decision=agree` is reconstructed from the
declared full-census audit and complete six-row correction ledger. It is not a
preserved per-row audit click. Final use requires approval of
`AUDITOR_ATTESTATION.md`.

## Legacy artifact

The pre-existing partial `grading_audit.jsonl` contains {legacy_rows} rows and
{legacy_unique_ids} unique run IDs. It is retained byte-for-byte for provenance
but is not treated as the complete 2,115-case audit ledger.
"""


def checksums_for(directory: Path, excluded: set[str] | None = None) -> dict[str, str]:
    excluded = excluded or set()
    checksums: dict[str, str] = {}
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(directory).as_posix()
        if relative in excluded:
            continue
        checksums[relative] = sha256_file(path)
    return checksums


def write_checksums(path: Path, checksums: dict[str, str]) -> None:
    text = "".join(f"{digest}  {name}\n" for name, digest in checksums.items())
    path.write_text(text, encoding="utf-8")


def safe_manifest(
    *,
    restricted_checksums: dict[str, str],
    source_revision: dict[str, Any],
    ledger_sha256: str,
    legacy_sha256: str,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "source_repository": source_revision,
        "correction_ledger_sha256": ledger_sha256,
        "legacy_partial_audit_sha256": legacy_sha256,
        "restricted_artifact_hashes": restricted_checksums,
        "contains_hle_content": False,
        "contains_row_level_grades": False,
        "contains_run_identifiers": False,
    }


def export_evidence(
    *,
    runs_dir: Path,
    corrections_ledger: Path,
    legacy_audit: Path,
    restricted_output: Path,
    safe_output: Path,
    source_repo: Path | None,
    model_id: str,
    expected_total: int,
    expected_graded: int,
    expected_corrections: int,
    expected_automatic_counts: dict[str, int] | None,
    expected_audited_counts: dict[str, int] | None,
    generated_at_utc: str,
    attestation_status: str,
    invocation: str | None = None,
) -> dict[str, Any]:
    prepare_restricted_output(restricted_output)
    prepare_safe_output(safe_output)
    source_revision = repository_revision(source_repo)
    ledger, corrections = load_corrections(
        corrections_ledger, expected_corrections
    )

    source_paths = sorted(runs_dir.glob("*.pkl"))
    if len(source_paths) != expected_total:
        raise EvidenceError(
            f"Expected {expected_total} source pickles, found {len(source_paths)}"
        )

    graded_records = []
    incomplete_records = []
    seen_ids: set[str] = set()
    for source_path in source_paths:
        source_record = load_pickle(source_path)
        run_id = str(source_record.get("run_id") or source_path.stem)
        if run_id in seen_ids:
            raise EvidenceError("Source collection contains duplicate run IDs")
        seen_ids.add(run_id)
        is_graded = (
            source_record.get("outcome") in VALID_OUTCOMES
            and isinstance(source_record.get("correct"), bool)
        )
        if is_graded:
            exported = build_graded_record(
                record=source_record,
                source_path=source_path,
                source_revision=source_revision,
                model_id=model_id,
                correction=corrections.get(run_id),
                attestation_status=attestation_status,
            )
            graded_records.append(exported)
        else:
            incomplete_records.append(
                build_incomplete_record(
                    record=source_record,
                    source_path=source_path,
                    source_revision=source_revision,
                    model_id=model_id,
                )
            )

    if len(graded_records) != expected_graded:
        raise EvidenceError(
            f"Expected {expected_graded} graded records, found {len(graded_records)}"
        )
    corrected_records = [
        record
        for record in graded_records
        if record["human_audit"]["decision"] == "correct"
    ]
    corrected_ids = {record["run_id"] for record in corrected_records}
    if corrected_ids != set(corrections):
        raise EvidenceError("Correction IDs do not exactly match graded source records")

    for record in (*graded_records, *incomplete_records):
        validate_exported_record(record)

    automatic_counts = Counter(
        record["automatic_grading"]["outcome"] for record in graded_records
    )
    audited_counts = Counter(
        record["human_audit"]["final_outcome"] for record in graded_records
    )
    automatic_counts_dict = {
        outcome: automatic_counts.get(outcome, 0) for outcome in VALID_OUTCOMES
    }
    audited_counts_dict = {
        outcome: audited_counts.get(outcome, 0) for outcome in VALID_OUTCOMES
    }
    if (
        expected_automatic_counts is not None
        and automatic_counts_dict != expected_automatic_counts
    ):
        raise EvidenceError(
            f"Automatic counts mismatch: {automatic_counts_dict}"
        )
    if (
        expected_audited_counts is not None
        and audited_counts_dict != expected_audited_counts
    ):
        raise EvidenceError(f"Audited counts mismatch: {audited_counts_dict}")

    write_jsonl(restricted_output / "graded_records.jsonl", graded_records)
    write_jsonl(
        restricted_output / "incomplete_records.jsonl", incomplete_records
    )
    write_jsonl(
        restricted_output / "changed_cases.jsonl", corrected_records
    )
    (restricted_output / "changed_cases.md").write_text(
        render_changed_cases(corrected_records), encoding="utf-8"
    )

    legacy_records = load_jsonl(legacy_audit)
    legacy_unique_ids = {
        str(record.get("run_id"))
        for record in legacy_records
        if record.get("run_id") is not None
    }
    shutil.copyfile(
        legacy_audit, restricted_output / "legacy_partial_grading_audit.jsonl"
    )
    (restricted_output / "AUDITOR_ATTESTATION.md").write_text(
        render_attestation(
            graded_count=len(graded_records),
            correction_count=len(corrected_records),
            unresolved_count=int(ledger["unresolved_count"]),
            attestation_status=attestation_status,
        ),
        encoding="utf-8",
    )
    (restricted_output / "PROVENANCE.md").write_text(
        render_provenance(
            source_revision=source_revision,
            legacy_rows=len(legacy_records),
            legacy_unique_ids=len(legacy_unique_ids),
        ),
        encoding="utf-8",
    )
    (restricted_output / "RUN_COMMAND.txt").write_text(
        (invocation or "Invocation not recorded") + "\n",
        encoding="utf-8",
    )

    agreement_n = len(graded_records) - len(corrected_records)
    error_types = Counter(
        record["human_audit"]["error_type"] for record in corrected_records
    )
    summary = {
        "schema_version": 1,
        "generated_at_utc": generated_at_utc,
        "model_id": model_id,
        "source_repository": source_revision,
        "environment": environment_info(),
        "source_records": len(source_paths),
        "graded_records": len(graded_records),
        "incomplete_or_ungraded_records": len(incomplete_records),
        "automatic_counts": automatic_counts_dict,
        "audited_counts": audited_counts_dict,
        "human_grader_agreement": {
            "numerator": agreement_n,
            "denominator": len(graded_records),
            "rate": agreement_n / len(graded_records),
        },
        "corrections": {
            "count": len(corrected_records),
            "overall_rate": len(corrected_records) / len(graded_records),
            "automatic_fc_rate": (
                len(corrected_records) / automatic_counts_dict["FC"]
            ),
            "transitions": {"FC_to_TC": len(corrected_records)},
            "unresolved": int(ledger["unresolved_count"]),
            "error_types": dict(sorted(error_types.items())),
        },
        "attestation_status": attestation_status,
        "provenance": {
            "unchanged_decisions": (
                "reconstructed_from_declared_census_and_complete_correction_set"
            ),
            "corrected_automatic_labels": (
                "reconstructed_by_reversing_six_documented_FC_to_TC_changes"
            ),
            "no_grading_api_called": True,
        },
        "privacy": {
            "contains_hle_content": False,
            "contains_row_level_grades": False,
            "contains_run_identifiers": False,
        },
    }
    write_json(safe_output / "audit_summary.json", summary)

    restricted_checksums = checksums_for(
        restricted_output, excluded={"manifest.json", "SHA256SUMS"}
    )
    manifest = {
        "schema_version": 1,
        "generated_at_utc": generated_at_utc,
        "source_repository": source_revision,
        "environment": environment_info(),
        "source_records": len(source_paths),
        "graded_records": len(graded_records),
        "incomplete_or_ungraded_records": len(incomplete_records),
        "correction_count": len(corrected_records),
        "correction_ledger_sha256": sha256_file(corrections_ledger),
        "legacy_partial_audit": {
            "rows": len(legacy_records),
            "unique_run_ids": len(legacy_unique_ids),
            "sha256": sha256_file(legacy_audit),
        },
        "artifact_hashes": restricted_checksums,
        "attestation_status": attestation_status,
    }
    write_json(restricted_output / "manifest.json", manifest)
    final_restricted_checksums = checksums_for(
        restricted_output, excluded={"SHA256SUMS"}
    )
    write_checksums(
        restricted_output / "SHA256SUMS", final_restricted_checksums
    )

    safe = safe_manifest(
        restricted_checksums=final_restricted_checksums,
        source_revision=source_revision,
        ledger_sha256=sha256_file(corrections_ledger),
        legacy_sha256=sha256_file(legacy_audit),
    )
    write_json(safe_output / "restricted_bundle_manifest.json", safe)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--corrections-ledger", type=Path, required=True)
    parser.add_argument("--legacy-audit", type=Path, required=True)
    parser.add_argument("--restricted-output", type=Path, required=True)
    parser.add_argument("--safe-output", type=Path, required=True)
    parser.add_argument("--source-repo", type=Path)
    parser.add_argument("--model-id", default="google/gemma-4-31B-it")
    parser.add_argument("--expected-total", type=int, default=2145)
    parser.add_argument("--expected-graded", type=int, default=2115)
    parser.add_argument("--expected-corrections", type=int, default=6)
    parser.add_argument(
        "--attestation-status",
        choices=("pending", "approved"),
        default="pending",
    )
    parser.add_argument(
        "--generated-at-utc",
        default=dt.datetime.now(dt.timezone.utc).isoformat(),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = export_evidence(
        runs_dir=args.runs_dir,
        corrections_ledger=args.corrections_ledger,
        legacy_audit=args.legacy_audit,
        restricted_output=args.restricted_output,
        safe_output=args.safe_output,
        source_repo=args.source_repo,
        model_id=args.model_id,
        expected_total=args.expected_total,
        expected_graded=args.expected_graded,
        expected_corrections=args.expected_corrections,
        expected_automatic_counts=DEFAULT_AUTOMATIC_COUNTS,
        expected_audited_counts=DEFAULT_AUDITED_COUNTS,
        generated_at_utc=args.generated_at_utc,
        attestation_status=args.attestation_status,
        invocation=shlex.join([sys.executable, *sys.argv]),
    )
    # Aggregate-only output; never print record content or identifiers.
    print(
        "Export complete:",
        f"{summary['graded_records']} graded,",
        f"{summary['incomplete_or_ungraded_records']} incomplete/ungraded,",
        f"{summary['corrections']['count']} corrections",
    )


if __name__ == "__main__":
    main()

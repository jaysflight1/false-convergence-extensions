#!/usr/bin/env python3
"""Verify a restricted grading-audit bundle without printing HLE content."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


VALID_OUTCOMES = ("TC", "FC", "TN", "FN")
EXPECTED_AUTOMATIC = {"TC": 184, "FC": 1252, "TN": 624, "FN": 55}
EXPECTED_AUDITED = {"TC": 190, "FC": 1246, "TN": 624, "FN": 55}


class VerificationError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise VerificationError(
                    f"{path.name} has invalid JSON at line {line_number}"
                ) from exc
            if not isinstance(row, dict):
                raise VerificationError(
                    f"{path.name} line {line_number} is not an object"
                )
            rows.append(row)
    return rows


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "null":
        return value is None
    raise VerificationError(f"Unsupported schema type: {expected}")


def validate_against_schema(
    value: Any, schema: dict[str, Any], path: str = "$"
) -> None:
    """Validate the JSON-Schema subset used by audit_record.schema.json."""
    expected_type = schema.get("type")
    if expected_type is not None:
        allowed_types = (
            expected_type if isinstance(expected_type, list) else [expected_type]
        )
        if not any(_matches_type(value, item) for item in allowed_types):
            raise VerificationError(
                f"Schema validation failed at {path}: type mismatch"
            )
    if "const" in schema and value != schema["const"]:
        raise VerificationError(
            f"Schema validation failed at {path}: const mismatch"
        )
    if "enum" in schema and value not in schema["enum"]:
        raise VerificationError(
            f"Schema validation failed at {path}: value not in enum"
        )
    if isinstance(value, str):
        if len(value) < int(schema.get("minLength", 0)):
            raise VerificationError(
                f"Schema validation failed at {path}: string too short"
            )
        if schema.get("pattern") and not re.search(schema["pattern"], value):
            raise VerificationError(
                f"Schema validation failed at {path}: pattern mismatch"
            )
    if isinstance(value, dict):
        required = schema.get("required", [])
        missing = [key for key in required if key not in value]
        if missing:
            raise VerificationError(
                f"Schema validation failed at {path}: missing required keys"
            )
        properties = schema.get("properties", {})
        for key, item in value.items():
            if key in properties:
                validate_against_schema(item, properties[key], f"{path}.{key}")
            elif schema.get("additionalProperties") is False:
                raise VerificationError(
                    f"Schema validation failed at {path}: unexpected key"
                )
    for condition in schema.get("allOf", []):
        branch = condition
        if "if" in condition:
            try:
                validate_against_schema(value, condition["if"], path)
                branch = condition.get("then", {})
            except VerificationError:
                branch = condition.get("else", {})
        validate_against_schema(value, branch, path)


def verify_checksums(root: Path) -> None:
    checksum_file = root / "SHA256SUMS"
    expected = {}
    for line in checksum_file.read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        expected[relative] = digest
    for relative, digest in expected.items():
        path = root / relative
        if not path.is_file() or sha256_file(path) != digest:
            raise VerificationError(f"Checksum failure for {relative}")
    actual = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path.name != "SHA256SUMS"
    }
    if set(expected) != actual:
        raise VerificationError("Checksum inventory does not match bundle files")


def recursively_find_forbidden_keys(value: Any, forbidden: set[str]) -> set[str]:
    found: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key in forbidden:
                found.add(key)
            found.update(recursively_find_forbidden_keys(item, forbidden))
    elif isinstance(value, list):
        for item in value:
            found.update(recursively_find_forbidden_keys(item, forbidden))
    return found


def verify_bundle(
    restricted_dir: Path,
    safe_dir: Path,
    *,
    schema_path: Path | None = None,
    expected_total: int = 2145,
    expected_graded: int = 2115,
    expected_corrections: int = 6,
    expected_automatic: dict[str, int] | None = EXPECTED_AUTOMATIC,
    expected_audited: dict[str, int] | None = EXPECTED_AUDITED,
) -> dict[str, Any]:
    verify_checksums(restricted_dir)
    graded = load_jsonl(restricted_dir / "graded_records.jsonl")
    incomplete = load_jsonl(restricted_dir / "incomplete_records.jsonl")
    changed = load_jsonl(restricted_dir / "changed_cases.jsonl")
    if schema_path is None:
        schema_path = (
            Path(__file__).resolve().parents[1]
            / "schema"
            / "audit_record.schema.json"
        )
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    for row in (*graded, *incomplete):
        validate_against_schema(row, schema)
    if len(graded) != expected_graded:
        raise VerificationError("Unexpected graded-record count")
    if len(graded) + len(incomplete) != expected_total:
        raise VerificationError("Unexpected total-record count")
    if len(changed) != expected_corrections:
        raise VerificationError("Unexpected correction count")

    run_ids = [str(row.get("run_id")) for row in (*graded, *incomplete)]
    if len(run_ids) != len(set(run_ids)):
        raise VerificationError("Duplicate run IDs detected")
    changed_ids = {str(row.get("run_id")) for row in changed}
    corrected = {
        str(row.get("run_id"))
        for row in graded
        if row.get("human_audit", {}).get("decision") == "correct"
    }
    if changed_ids != corrected:
        raise VerificationError("Changed-case subset mismatch")

    automatic = Counter(
        row["automatic_grading"]["outcome"] for row in graded
    )
    audited = Counter(row["human_audit"]["final_outcome"] for row in graded)
    automatic_dict = {
        outcome: automatic.get(outcome, 0) for outcome in VALID_OUTCOMES
    }
    audited_dict = {
        outcome: audited.get(outcome, 0) for outcome in VALID_OUTCOMES
    }
    if expected_automatic is not None and automatic_dict != expected_automatic:
        raise VerificationError("Automatic outcome counts mismatch")
    if expected_audited is not None and audited_dict != expected_audited:
        raise VerificationError("Audited outcome counts mismatch")
    for row in changed:
        human = row["human_audit"]
        if (
            human.get("transition") != "FC_to_TC"
            or human.get("answer_text_changed") is not False
            or row["automatic_grading"].get("outcome") != "FC"
            or human.get("final_outcome") != "TC"
        ):
            raise VerificationError("Invalid changed-case transition")
        inputs = row.get("audit_inputs", {})
        if any(
            inputs.get(key) is None
            for key in (
                "question",
                "hle_gold_answer",
                "terminal_proposer_response",
            )
        ):
            raise VerificationError("Changed case lacks required evidence")

    summary = json.loads(
        (safe_dir / "audit_summary.json").read_text(encoding="utf-8")
    )
    safe_manifest = json.loads(
        (safe_dir / "restricted_bundle_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    if summary.get("graded_records") != expected_graded:
        raise VerificationError("Safe summary count mismatch")
    if summary.get("automatic_counts") != automatic_dict:
        raise VerificationError("Safe automatic counts mismatch")
    if summary.get("audited_counts") != audited_dict:
        raise VerificationError("Safe audited counts mismatch")

    forbidden_keys = {
        "question",
        "hle_gold_answer",
        "terminal_proposer_response",
        "extracted_answer",
        "judge_extracted",
        "judge_reasoning",
        "run_id",
    }
    for name, value in (
        ("audit_summary.json", summary),
        ("restricted_bundle_manifest.json", safe_manifest),
    ):
        found = recursively_find_forbidden_keys(value, forbidden_keys)
        if found:
            raise VerificationError(
                f"Restricted keys leaked into {name}: {sorted(found)}"
            )

    safe_text = "\n".join(
        path.read_text(encoding="utf-8", errors="ignore")
        for path in safe_dir.rglob("*")
        if path.is_file()
    )
    if any(run_id in safe_text for run_id in changed_ids):
        raise VerificationError("Correction run identifier leaked into safe output")

    return {
        "source_records": len(graded) + len(incomplete),
        "graded_records": len(graded),
        "incomplete_or_ungraded_records": len(incomplete),
        "corrections": len(changed),
        "automatic_counts": automatic_dict,
        "audited_counts": audited_dict,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--restricted-dir", type=Path, required=True)
    parser.add_argument("--safe-dir", type=Path, required=True)
    parser.add_argument("--schema", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = verify_bundle(
        args.restricted_dir, args.safe_dir, schema_path=args.schema
    )
    print(
        "Verification passed:",
        f"{result['source_records']} source records,",
        f"{result['graded_records']} graded,",
        f"{result['corrections']} corrections",
    )


if __name__ == "__main__":
    main()

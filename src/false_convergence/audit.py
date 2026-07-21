"""Shard auditing and collision-safe merged views."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
from collections import Counter
from pathlib import Path
from typing import Any

from .artifacts import atomic_write_json, sha256_file
from .chat import normalize_generated_output, validate_role_output


class AuditError(ValueError):
    pass


def run_ids_sha256(run_ids: list[str]) -> str:
    """Hash an ordered pilot selection without exposing question content."""
    payload = json.dumps(run_ids, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _normalization_errors(run_path: Path, record: dict[str, Any]) -> list[dict[str, Any]]:
    """Verify schema-v3 raw/normalized role pairs without exposing their text."""
    if int(record.get("record_schema_version", 0)) < 3:
        return []
    errors = []
    for round_index, round_record in enumerate(record.get("rounds", [])):
        for role in ("proposer", "critic", "judge"):
            normalized_text = round_record.get(role)
            if normalized_text is None:
                continue
            raw_text = round_record.get(f"{role}_raw")
            metadata = round_record.get(f"{role}_normalization")
            reason = None
            if not isinstance(raw_text, str):
                reason = "raw output missing"
            elif not isinstance(metadata, dict):
                reason = "normalization metadata missing"
            else:
                expected = normalize_generated_output(raw_text)
                if normalized_text != expected.text:
                    reason = "normalized text mismatch"
                elif metadata != expected.audit_metadata():
                    reason = "normalization metadata mismatch"
            if reason:
                errors.append(
                    {
                        "path": str(run_path),
                        "run_id": record.get("run_id"),
                        "round": round_index,
                        "role": role,
                        "reason": reason,
                    }
                )
    return errors


def expected_activation_names(record: dict[str, Any]) -> list[str]:
    names = []
    run_id = record["run_id"]
    for round_index, round_record in enumerate(record.get("rounds", [])):
        available = round_record.get("anchor_available", {})
        if available:
            anchors = [anchor for anchor, is_available in available.items() if is_available]
        else:
            anchors = []
            if round_record.get("proposer") is not None:
                anchors.append("proposer")
            if round_record.get("critic") is not None:
                anchors.extend(("critic", "critic_prompt_end"))
            if round_record.get("judge") is not None:
                anchors.extend(("judge", "judge_prompt_end"))
        for anchor in anchors:
            candidate = f"{run_id}_r{round_index}_{anchor}.npy"
            if candidate not in names:
                names.append(candidate)
    return names


def audit_collection(
    experiment_root: Path,
    expected_run_ids: list[str],
    *,
    expected_layers: int = 64,
    expected_width: int = 5120,
    require_activations: bool = True,
    report_filename: str = "audit.json",
) -> dict[str, Any]:
    found: dict[str, tuple[Path, dict[str, Any]]] = {}
    duplicates = []
    corrupt_runs = []
    missing_activations = []
    bad_shapes = []
    format_failures = []
    normalization_errors = []

    for run_path in sorted((experiment_root / "shards").glob("shard-*/runs/run_*.pkl")):
        try:
            with run_path.open("rb") as handle:
                record = pickle.load(handle)
        except Exception as exc:
            corrupt_runs.append({"path": str(run_path), "error": type(exc).__name__})
            continue
        run_id = record.get("run_id")
        if run_id in found:
            duplicates.append(run_id)
            continue
        found[run_id] = (run_path, record)
        normalization_errors.extend(_normalization_errors(run_path, record))
        if record.get("terminal_state") == "MODEL_FORMAT_FAILED":
            format_failures.append(run_id)
        if require_activations:
            acts_dir = run_path.parent.parent / "acts"
            for name in expected_activation_names(record):
                act_path = acts_dir / name
                if not act_path.exists():
                    missing_activations.append(str(act_path))
                    continue
                try:
                    import numpy as np

                    array = np.load(act_path, mmap_mode="r", allow_pickle=False)
                    if tuple(array.shape) != (expected_layers, expected_width):
                        bad_shapes.append(
                            {"path": str(act_path), "shape": list(array.shape)}
                        )
                except Exception as exc:
                    bad_shapes.append(
                        {"path": str(act_path), "error": type(exc).__name__}
                    )

    expected = set(expected_run_ids)
    actual = set(found)
    report = {
        "audit_schema_version": 2,
        "expected_runs": len(expected),
        "found_runs": len(actual),
        "missing_run_ids": sorted(expected - actual),
        "unexpected_run_ids": sorted(actual - expected),
        "duplicate_run_ids": sorted(set(duplicates)),
        "corrupt_runs": corrupt_runs,
        "missing_activations": missing_activations,
        "bad_activation_shapes": bad_shapes,
        "model_format_failures": format_failures,
        "normalization_errors": normalization_errors,
    }
    report["complete"] = not any(
        report[key]
        for key in (
            "missing_run_ids",
            "unexpected_run_ids",
            "duplicate_run_ids",
            "corrupt_runs",
            "missing_activations",
            "bad_activation_shapes",
            "normalization_errors",
        )
    )
    atomic_write_json(experiment_root / report_filename, report)
    return report


def audit_pilot(
    experiment_root: Path,
    expected_run_ids: list[str],
    *,
    minimum_format_compliance: float = 0.98,
    expected_layers: int = 64,
    expected_width: int = 5120,
    config_sha256: str | None = None,
    manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Build a content-free readiness report for an exact pilot subset."""
    detail = audit_collection(
        experiment_root,
        expected_run_ids,
        expected_layers=expected_layers,
        expected_width=expected_width,
        report_filename="pilot_audit_detail.json",
    )
    expected = set(expected_run_ids)
    terminal_states = Counter()
    roles = {
        role: {"outputs": 0, "valid": 0, "thinking_tags": 0}
        for role in ("proposer", "critic", "judge")
    }
    for run_path in sorted((experiment_root / "shards").glob("shard-*/runs/run_*.pkl")):
        if run_path.stem not in expected:
            continue
        with run_path.open("rb") as handle:
            record = pickle.load(handle)
        terminal_states[record.get("terminal_state", "unknown")] += 1
        for round_record in record.get("rounds", []):
            for role, totals in roles.items():
                text = round_record.get(role)
                if text is None:
                    continue
                validation = validate_role_output(role, text)
                totals["outputs"] += 1
                totals["valid"] += int(validation.valid)
                totals["thinking_tags"] += int(validation.thinking_tag_detected)

    for totals in roles.values():
        totals["compliance"] = (
            totals["valid"] / totals["outputs"] if totals["outputs"] else 0.0
        )
    disallowed_terminal_states = {
        state: count
        for state, count in terminal_states.items()
        if state in {"INCOMPLETE", "JUDGE_PARSE_FAILED", "MODEL_FORMAT_FAILED"}
    }
    role_checks_pass = all(
        totals["outputs"] >= len(expected_run_ids)
        and totals["compliance"] >= minimum_format_compliance
        and totals["thinking_tags"] == 0
        for totals in roles.values()
    )
    report = {
        "pilot_report_schema_version": 1,
        "expected_runs": len(expected_run_ids),
        "run_ids_sha256": run_ids_sha256(expected_run_ids),
        "config_sha256": config_sha256,
        "manifest_sha256": manifest_sha256,
        "minimum_format_compliance": minimum_format_compliance,
        "collection_audit": detail,
        "terminal_states": dict(sorted(terminal_states.items())),
        "disallowed_terminal_states": disallowed_terminal_states,
        "roles": roles,
        "passed": bool(
            detail["complete"]
            and not detail["model_format_failures"]
            and not disallowed_terminal_states
            and role_checks_pass
        ),
    }
    atomic_write_json(experiment_root / "pilot_report.json", report)
    return report


def _link_verified(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if sha256_file(source) != sha256_file(destination):
            raise AuditError(f"merge collision at {destination}")
        return
    try:
        os.link(source, destination)
    except OSError:
        destination.symlink_to(source.resolve())


def merge_collection(experiment_root: Path, expected_run_ids: list[str]) -> dict[str, Any]:
    merged = experiment_root / "merged"
    index = []
    seen = set()
    for run_path in sorted((experiment_root / "shards").glob("shard-*/runs/run_*.pkl")):
        run_id = run_path.stem
        if run_id in seen:
            raise AuditError(f"duplicate run during merge: {run_id}")
        seen.add(run_id)
        _link_verified(run_path, merged / "runs" / run_path.name)
        acts_dir = run_path.parent.parent / "acts"
        act_names = []
        for act_path in sorted(acts_dir.glob(f"{run_id}_*.npy")):
            _link_verified(act_path, merged / "acts" / act_path.name)
            act_names.append(act_path.name)
        index.append({"run_id": run_id, "run_file": run_path.name, "acts": act_names})
    if seen != set(expected_run_ids):
        raise AuditError("cannot merge: collected run IDs do not match the manifest")
    payload = {"merge_schema_version": 1, "runs": index}
    atomic_write_json(merged / "index.json", payload)
    return payload

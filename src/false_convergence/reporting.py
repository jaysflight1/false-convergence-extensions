"""Redacted experiment summary generation."""

from __future__ import annotations

import json
import pickle
from collections import Counter
from pathlib import Path
from typing import Any

from .artifacts import atomic_write_json, atomic_write_text
from .chat import OUTPUT_NORMALIZATION_METHOD


def build_report(experiment_root: Path) -> dict[str, Any]:
    audit_path = experiment_root / "audit.json"
    audit = json.loads(audit_path.read_text()) if audit_path.exists() else None
    outcomes = Counter()
    terminal_states = Counter()
    parse_failures = 0
    thinking_failures = 0
    normalization_by_role = {
        role: {"outputs": 0, "changed_outputs": 0, "affected_lines": 0, "removed_characters": 0}
        for role in ("proposer", "critic", "judge")
    }
    graded_dir = experiment_root / "grading" / "graded_runs"
    for path in sorted(graded_dir.glob("run_*.pkl")):
        with path.open("rb") as handle:
            record = pickle.load(handle)
        if record.get("outcome"):
            outcomes[record["outcome"]] += 1
        terminal_states[record.get("terminal_state", "unknown")] += 1
        if record.get("terminal_state") == "JUDGE_PARSE_FAILED":
            parse_failures += 1
        if record.get("terminal_state") == "MODEL_FORMAT_FAILED":
            thinking_failures += 1
        for round_record in record.get("rounds", []):
            for role, totals in normalization_by_role.items():
                metadata = round_record.get(f"{role}_normalization")
                if not isinstance(metadata, dict):
                    continue
                totals["outputs"] += 1
                totals["changed_outputs"] += int(bool(metadata.get("changed")))
                totals["affected_lines"] += int(metadata.get("affected_lines", 0))
                totals["removed_characters"] += int(metadata.get("removed_characters", 0))

    normalization_totals = {
        key: sum(role_totals[key] for role_totals in normalization_by_role.values())
        for key in ("outputs", "changed_outputs", "affected_lines", "removed_characters")
    }

    probe_path = experiment_root / "probing" / "probe_tc_vs_fc_summary.json"
    probe = json.loads(probe_path.read_text()) if probe_path.exists() else None
    payload = {
        "report_schema_version": 2,
        "audit": audit,
        "outcomes": dict(sorted(outcomes.items())),
        "terminal_states": dict(sorted(terminal_states.items())),
        "judge_parse_failures": parse_failures,
        "thinking_mode_failures": thinking_failures,
        "output_normalization": {
            "method": OUTPUT_NORMALIZATION_METHOD,
            "totals": normalization_totals,
            "by_role": normalization_by_role,
        },
        "probe_summary_available": probe is not None,
        "probe_summary": probe,
    }
    reports = experiment_root / "reports"
    atomic_write_json(reports / "experiment_report.json", payload)
    lines = [
        "# Qwen3-32B HLE replication report",
        "",
        f"- Collection audit complete: `{bool(audit and audit.get('complete'))}`",
        f"- Graded outcomes: `{dict(sorted(outcomes.items()))}`",
        f"- Judge parse failures: `{parse_failures}`",
        f"- Thinking-mode failures: `{thinking_failures}`",
        f"- Normalized role outputs: `{normalization_totals['changed_outputs']}/{normalization_totals['outputs']}`",
        f"- Trailing ASCII whitespace removed: `{normalization_totals['removed_characters']} characters across {normalization_totals['affected_lines']} lines`",
        f"- Probe summary available: `{probe is not None}`",
        "",
        "This report contains aggregates only; HLE questions, answers, transcripts,",
        "grades, and activations remain in the restricted artifact root.",
        "",
    ]
    atomic_write_text(reports / "experiment_report.md", "\n".join(lines))
    return payload

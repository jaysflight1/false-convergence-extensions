from __future__ import annotations

import importlib.util
import json
from pathlib import Path


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "replay"
    / "summarize_cross_model_behavior.py"
)
SPEC = importlib.util.spec_from_file_location(
    "summarize_cross_model_behavior", MODULE_PATH
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)

REPO_ROOT = Path(__file__).resolve().parents[1]
CHECKED_IN_SUMMARY = (
    REPO_ROOT
    / "results"
    / "iab_2026"
    / "cross_model"
    / "behavioral_replay"
    / "summary.json"
)


def rows():
    output = []
    for profile in MODULE.PROFILES:
        for source, flags in {
            "source-a": {"style_only": False, "wrong_changed_matched": False, "answer_changed": True},
            "source-b": {"style_only": False, "wrong_changed_matched": True, "answer_changed": True},
        }.items():
            for condition, reopened in flags.items():
                output.append(
                    {
                        "profile": profile,
                        "source_run_id": source,
                        "source_outcome": "FC",
                        "condition": condition,
                        "reopened_loop": reopened,
                    }
                )
    return output


def test_builds_aggregate_without_row_identifiers():
    payload = MODULE.summarize(rows(), "a" * 64, n_boot=100, seed=13)
    assert len(payload["models"]) == 3
    first = payload["models"][0]
    assert first["source_count"] == 2
    assert first["conditions"]["corrected"]["reopened_percent"] == 100.0
    assert first["conditions"]["style_only"]["reopened_percent"] == 0.0
    rendered = str(payload)
    assert "source-a" not in rendered
    assert "source_run_id" not in rendered


def test_rejects_duplicate_rows():
    duplicated = rows()
    duplicated.append(dict(duplicated[0]))
    try:
        MODULE.summarize(duplicated, "a" * 64, n_boot=100)
    except ValueError as error:
        assert "duplicate" in str(error)
    else:
        raise AssertionError("expected a duplicate to fail")


def test_rejects_incomplete_condition_triples():
    incomplete = rows()[:-1]
    try:
        MODULE.summarize(incomplete, "a" * 64, n_boot=100)
    except ValueError as error:
        assert "incomplete condition triple" in str(error)
    else:
        raise AssertionError("expected an incomplete source to fail")


def test_checked_in_replay_summary_matches_paper_values_and_privacy_boundary():
    payload = json.loads(CHECKED_IN_SUMMARY.read_text(encoding="utf-8"))
    models = {row["profile"]: row for row in payload["models"]}
    expected = {
        "glm4_32b_0414": (1904, 65, 379, 1007, 0.4947478991596639),
        "llama3_3_70b_instruct": (1951, 59, 727, 1327, 0.6499231163505894),
        "mistral_small_3_2_24b_instruct_2506": (
            1918,
            102,
            451,
            1188,
            0.5662148070907195,
        ),
    }
    for profile, (n, style, wrong, corrected, corrected_style) in expected.items():
        row = models[profile]
        assert row["source_count"] == n
        assert row["conditions"]["style_only"]["reopened"] == style
        assert row["conditions"]["matched_wrong"]["reopened"] == wrong
        assert row["conditions"]["corrected"]["reopened"] == corrected
        contrasts = {item["contrast"]: item for item in row["paired_contrasts"]}
        assert contrasts["corrected_minus_style_only"]["difference"] == corrected_style

    rendered = CHECKED_IN_SUMMARY.read_text(encoding="utf-8")
    assert "source_run_id" not in rendered
    assert "/Users/" not in rendered
    assert payload["privacy"]["row_identifiers_included"] is False

from __future__ import annotations

import importlib.util
import json
from pathlib import Path


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "sanitize_cross_model_probes.py"
)
SPEC = importlib.util.spec_from_file_location("sanitize_cross_model_probes", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)

REPO_ROOT = Path(__file__).resolve().parents[1]
CHECKED_IN_SUMMARY = (
    REPO_ROOT / "results" / "iab_2026" / "cross_model" / "probes" / "summary.json"
)


def fixtures():
    summaries = {}
    metadata = {}
    hashes = {}
    for profile, expected in MODULE.EXPECTED_MODELS.items():
        summaries[profile] = {
            "confirmatory_per_anchor": {
                anchor: {
                    "n_tc": 10,
                    "n_fc": 90,
                    "picked_layers_per_fold": [1, 2, 3, 4, 5],
                    "held_out_bal_at_picked_mean": 0.63,
                    "held_out_bal_at_picked_std": 0.04,
                    "held_out_auc_at_picked_mean": 0.69,
                }
                for anchor in MODULE.ANCHORS
            }
        }
        metadata[profile] = {
            "model_name": expected["model_id"],
            "quantization": "bf16",
            "max_rounds": 5,
            "proposer_max_new": 3072,
            "critic_max_new": 1536,
            "judge_max_new": 384,
            "proposer_max_time": 420.0,
            "critic_max_time": 240.0,
            "judge_max_time": 120.0,
            "torch_version": "2.13.0+cu130",
            "transformers_version": "5.14.1",
            "prompt_hashes": {"proposer": "p", "critic": "c", "judge": "j"},
            "git_commit_sha": "identifying-value-must-be-dropped",
            "loaded_model_config": {
                "n_layers": expected["layers"],
                "hidden_size": expected["hidden_size"],
                "model_type": "test",
            },
        }
        hashes[profile] = {"summary": "a" * 64, "metadata": "b" * 64}
    return summaries, metadata, hashes


def test_sanitizes_all_models_and_drops_upstream_revision():
    payload = MODULE.sanitize(*fixtures())
    assert len(payload["models"]) == 3
    assert payload["models"][0]["cohort"] == {"n": 100, "TC": 10, "FC": 90}
    rendered = str(payload)
    assert "git_commit_sha" not in rendered
    assert "identifying-value" not in rendered
    assert payload["privacy"]["row_identifiers_included"] is False


def test_rejects_inconsistent_anchor_cohorts():
    summaries, metadata, hashes = fixtures()
    summaries["glm4_32b_0414"]["confirmatory_per_anchor"]["proposer"]["n_tc"] = 9
    try:
        MODULE.sanitize(summaries, metadata, hashes)
    except ValueError as error:
        assert "cohort counts disagree" in str(error)
    else:
        raise AssertionError("expected inconsistent counts to fail")


def test_checked_in_probe_summary_matches_paper_values_and_privacy_boundary():
    payload = json.loads(CHECKED_IN_SUMMARY.read_text(encoding="utf-8"))
    models = {row["profile"]: row for row in payload["models"]}

    expected = {
        "glm4_32b_0414": (2008, 0.6949948803517084, 0.6741759129185192),
        "llama3_3_70b_instruct": (2062, 0.672486849067319, 0.7006471846651332),
        "mistral_small_3_2_24b_instruct_2506": (
            2014,
            0.6749971988744061,
            0.6627337160255096,
        ),
    }
    for profile, (n, critic_auc, judge_auc) in expected.items():
        row = models[profile]
        assert row["cohort"]["n"] == n
        assert row["anchors"]["critic_blockers_label"]["auroc_mean"] == critic_auc
        assert row["anchors"]["judge_decision_label"]["auroc_mean"] == judge_auc
        assert len(
            row["anchors"]["critic_blockers_label"][
                "picked_layers_per_outer_fold"
            ]
        ) == 5

    rendered = CHECKED_IN_SUMMARY.read_text(encoding="utf-8")
    assert "git_commit_sha" not in rendered
    assert "/Users/" not in rendered
    assert payload["privacy"]["upstream_git_revisions_included"] is False

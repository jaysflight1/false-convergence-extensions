import importlib.util
import json
from pathlib import Path


MODULE_PATH = Path(__file__).parents[1] / "scripts" / "build_claim_registry.py"
SPEC = importlib.util.spec_from_file_location("build_claim_registry", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_builds_content_free_nested_registry(tmp_path):
    summary = {
        "cohort": {
            "common_cohort_count": 10,
            "common_class_counts": {"TC": 2, "FC": 8},
        },
        "analyses": {
            "global": {
                "balanced_accuracy": {"mean": 0.6, "std": 0.1},
                "auroc": {"mean": 0.7, "std": 0.05},
                "pooled_oof": {"auroc": 0.69},
                "selection_frequency_by_anchor_layer": {"proposer:L2": 1},
            }
        },
    }
    path = tmp_path / "gemma" / "fully_nested_selection" / "summary.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(summary), encoding="utf-8")
    code = tmp_path / "src" / "probing" / "fully_nested_probe_selection.py"
    code.parent.mkdir(parents=True)
    code.write_text("# analysis", encoding="utf-8")

    registry = MODULE.build(tmp_path, repo_root=tmp_path)

    assert registry["claims"][0]["claim_id"] == "gemma_joint_nested_300_locations"
    assert registry["claims"][0]["cohort"] == {"n": 10, "TC": 2, "FC": 8}
    serialized = json.dumps(registry)
    assert "question" not in serialized.lower()
    assert "/Users/" not in serialized


def test_fails_when_no_recognized_summary_exists(tmp_path):
    try:
        MODULE.build(tmp_path, repo_root=tmp_path)
    except ValueError as error:
        assert "No recognized aggregate summaries" in str(error)
    else:
        raise AssertionError("Expected a missing-summary failure")


def test_adds_grading_audit_claim(tmp_path):
    summary = {
        "analysis": "gemma_human_grading_audit_census",
        "scope": {"graded_trajectories": 2115, "human_auditor_count": 1},
        "automatic_outcome_counts": {"TC": 184, "FC": 1252},
        "final_outcome_counts": {"TC": 190, "FC": 1246},
        "human_audit": {
            "automatic_labels_retained": 2109,
            "labels_corrected": 6,
            "correction_transition_counts": {"FC_to_TC": 6},
        },
        "evidence_boundary": {
            "interpretation": "not human-human agreement",
        },
        "restricted_provenance": {"correction_ledger_sha256": "a" * 64},
    }
    path = tmp_path / "gemma" / "grading_audit" / "summary.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(summary), encoding="utf-8")
    code = tmp_path / "src" / "grading" / "build_grading_audit_artifact.py"
    code.parent.mkdir(parents=True)
    code.write_text("# analysis", encoding="utf-8")

    registry = MODULE.build(tmp_path, repo_root=tmp_path)

    assert registry["claims"][0]["claim_id"] == "gemma_grading_audit"
    assert registry["claims"][0]["human_audit"]["labels_corrected"] == 6

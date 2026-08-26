from __future__ import annotations

import importlib.util
from pathlib import Path


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "sanitize_nested_summary.py"
)
SPEC = importlib.util.spec_from_file_location("sanitize_nested_summary", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_sanitizer_drops_private_paths_and_selection_details():
    fold = {
        "outer_fold": 0,
        "selected_anchor": "proposer",
        "selected_layer": 3,
    }
    analysis = {
        "folds": [fold],
        "balanced_accuracy": {"mean": 0.6},
        "auroc": {"mean": 0.7},
        "pooled_oof": {"auroc": 0.7},
        "selection_frequency_by_anchor_layer": {"proposer:L3": 1},
        "selection_frequency_by_anchor": {"proposer": 1},
        "selection_details": [{"private": "value"}],
    }
    source = {
        "analysis_status": "complete_real_labels",
        "configuration": {"positive_class": "TC"},
        "cohort": {
            "runs_dir": "/Users/private/data",
            "acts_dir": "/Users/private/acts",
            "run_record_count": 10,
            "outcome_counts_all_records": {"TC": 2, "FC": 8},
            "tc_fc_record_count": 10,
            "common_cohort_count": 10,
            "common_cohort_fraction_of_tc_fc": 1.0,
            "common_class_counts": {"TC": 2, "FC": 8},
            "common_cohort_sha256": "abc",
            "activation_shape_counts_checked": {"(2, 3)": 10},
            "activation_dtype_counts_checked": {"float16": 10},
            "checked_activation_file_count": 10,
            "checked_activation_bytes": 100,
        },
        "analyses": {name: analysis for name in MODULE.ANALYSIS_KEYS},
        "runtime": {"elapsed_seconds": 1.0},
    }
    clean = MODULE.sanitize(source)
    rendered = str(clean)
    assert "/Users/" not in rendered
    assert "selection_details" not in rendered
    assert "source_commit" not in rendered
    assert clean["privacy"]["row_level_grades_included"] is False

import sys
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).parents[1] / "src" / "replay"))
from paired_assigned_projection_contrasts import (  # noqa: E402
    analyze,
    pair_rows,
)


def test_pairs_by_source_and_omits_missing_projections():
    rows = [
        ("a", "answer_changed", 0.3),
        ("a", "style_only", 0.1),
        ("a", "wrong_changed_matched", 0.0),
        ("b", "answer_changed", 0.4),
        ("b", "style_only", None),
        ("b", "wrong_changed_matched", 0.1),
    ]
    paired, audit = pair_rows(rows)
    result = analyze(paired, n_boot=200, seed=3)
    assert audit["all_sources_have_three_expected_conditions"]
    style = result["answer_changed_minus_style_only"]
    wrong = result["answer_changed_minus_wrong_changed_matched"]
    assert style["n_valid_source_pairs"] == 1
    assert np.isclose(style["estimate_mean_difference"], 0.2)
    assert wrong["n_valid_source_pairs"] == 2
    assert np.isclose(wrong["estimate_mean_difference"], 0.3)


def test_duplicate_source_condition_fails():
    rows = [("a", "answer_changed", 0.1), ("a", "answer_changed", 0.2)]
    try:
        pair_rows(rows)
    except ValueError as error:
        assert "duplicate" in str(error)
    else:
        raise AssertionError("Expected duplicate source-condition failure")

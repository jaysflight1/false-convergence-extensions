#!/usr/bin/env python3
"""Create a reviewer-safe aggregate from the private nested-probe summary."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


ANALYSIS_KEYS = (
    "global",
    "proposer_final_token",
    "critic_blockers_label",
)


def sanitize_analysis(value: dict) -> dict:
    return {
        "folds": value["folds"],
        "balanced_accuracy": value["balanced_accuracy"],
        "auroc": value["auroc"],
        "pooled_oof": value["pooled_oof"],
        "selection_frequency_by_anchor_layer": value[
            "selection_frequency_by_anchor_layer"
        ],
        "selection_frequency_by_anchor": value.get(
            "selection_frequency_by_anchor", {}
        ),
    }


def sanitize(source: dict, source_commit: str) -> dict:
    cohort = source["cohort"]
    return {
        "schema_version": 1,
        "analysis_status": source["analysis_status"],
        "source_commit": source_commit,
        "configuration": source["configuration"],
        "cohort": {
            "run_record_count": cohort["run_record_count"],
            "outcome_counts_all_records": cohort["outcome_counts_all_records"],
            "tc_fc_record_count": cohort["tc_fc_record_count"],
            "common_cohort_count": cohort["common_cohort_count"],
            "common_cohort_fraction_of_tc_fc": cohort[
                "common_cohort_fraction_of_tc_fc"
            ],
            "common_class_counts": cohort["common_class_counts"],
            "common_cohort_sha256": cohort["common_cohort_sha256"],
            "activation_shape_counts_checked": cohort[
                "activation_shape_counts_checked"
            ],
            "activation_dtype_counts_checked": cohort[
                "activation_dtype_counts_checked"
            ],
            "checked_activation_file_count": cohort[
                "checked_activation_file_count"
            ],
            "checked_activation_bytes": cohort["checked_activation_bytes"],
        },
        "analyses": {
            name: sanitize_analysis(source["analyses"][name])
            for name in ANALYSIS_KEYS
        },
        "runtime": source["runtime"],
        "privacy": {
            "question_text_included": False,
            "gold_answers_included": False,
            "transcripts_included": False,
            "row_level_grades_included": False,
            "activation_values_included": False,
            "row_identifiers_included": False,
            "absolute_paths_included": False,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    args = parser.parse_args()
    source = json.loads(args.source.read_text(encoding="utf-8"))
    payload = sanitize(source, args.source_commit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

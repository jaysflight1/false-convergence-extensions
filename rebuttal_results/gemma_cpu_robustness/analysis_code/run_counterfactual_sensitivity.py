#!/usr/bin/env python3
"""Source-paired counterfactual sensitivity with family-level omissions.

Outputs are aggregate-only. Source IDs and row-level counterfactual records
are used internally for pairing and are never written.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


CONTRASTS = {
    "answer_changed_TC_minus_style_only_FC": ("style_only", "FC"),
    "answer_changed_TC_minus_wrong_changed_matched_FC": (
        "wrong_changed_matched",
        "FC",
    ),
}


def load_rows(path: Path) -> list[dict]:
    rows = []
    with path.open() as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def finite(value) -> bool:
    try:
        return value is not None and np.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def batch_family(batch: str) -> str:
    if batch.startswith("fc_to_tc_additional_671"):
        return "fc_to_tc_additional_671"
    if batch.startswith("fc_to_tc_additional_68"):
        return "fc_to_tc_additional_68"
    return batch


def build_sources(rows: list[dict]) -> tuple[dict[str, dict[str, dict]], dict]:
    by_source: dict[str, dict[str, dict]] = defaultdict(dict)
    source_batches: dict[str, set[str]] = defaultdict(set)
    source_families: dict[str, set[str]] = defaultdict(set)
    duplicate_source_conditions = 0
    for row in rows:
        source = str(row["source_run_id"])
        condition = str(row["assigned_condition"])
        if condition in by_source[source]:
            duplicate_source_conditions += 1
        by_source[source][condition] = row
        source_batches[source].add(str(row["batch"]))
        source_families[source].add(batch_family(str(row["batch"])))

    condition_sets = Counter(
        tuple(sorted(conditions)) for conditions in by_source.values()
    )
    validation = {
        "unique_source_count": len(by_source),
        "duplicate_source_condition_count": duplicate_source_conditions,
        "sources_with_multiple_raw_batches": sum(
            len(values) > 1 for values in source_batches.values()
        ),
        "sources_with_multiple_batch_families": sum(
            len(values) > 1 for values in source_families.values()
        ),
        "source_condition_set_counts": {
            "|".join(key): value for key, value in condition_sets.items()
        },
        "all_sources_have_three_expected_conditions": all(
            set(conditions)
            == {"answer_changed", "style_only", "wrong_changed_matched"}
            for conditions in by_source.values()
        ),
    }
    if duplicate_source_conditions:
        raise ValueError("Duplicate source-condition records found")
    if validation["sources_with_multiple_batch_families"]:
        raise ValueError("A source spans more than one batch family")
    return by_source, validation


def source_family(conditions: dict[str, dict]) -> str:
    families = {
        batch_family(str(row["batch"])) for row in conditions.values()
    }
    if len(families) != 1:
        raise ValueError("Inconsistent batch-family provenance within source")
    return next(iter(families))


def strict_outcome_pairs(
    by_source: dict[str, dict[str, dict]],
    control_condition: str,
    control_outcome: str,
) -> list[dict]:
    pairs = []
    for conditions in by_source.values():
        answer = conditions.get("answer_changed")
        control = conditions.get(control_condition)
        if not answer or not control:
            continue
        if answer.get("terminal_outcome") != "TC":
            continue
        if control.get("terminal_outcome") != control_outcome:
            continue
        pairs.append(
            {
                "answer": answer,
                "control": control,
                "family": source_family(conditions),
            }
        )
    return pairs


def metric_differences(
    pairs: list[dict], metric: str
) -> tuple[np.ndarray, np.ndarray]:
    values = []
    families = []
    for pair in pairs:
        left = pair["answer"].get(metric)
        right = pair["control"].get(metric)
        if not finite(left) or not finite(right):
            continue
        values.append(float(left) - float(right))
        families.append(pair["family"])
    return np.asarray(values, dtype=float), np.asarray(families, dtype=object)


def bootstrap_mean(values: np.ndarray, n_boot: int, seed: int) -> dict:
    if len(values) == 0:
        return {
            "n_pairs": 0,
            "estimate": None,
            "ci_low": None,
            "ci_high": None,
            "n_boot": n_boot,
        }
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(
        axis=1
    )
    return {
        "n_pairs": int(len(values)),
        "estimate": float(values.mean()),
        "ci_low": float(np.percentile(draws, 2.5)),
        "ci_high": float(np.percentile(draws, 97.5)),
        "bootstrap_fraction_le_zero": float(np.mean(draws <= 0)),
        "n_boot": int(n_boot),
    }


def standardized_difference(left: np.ndarray, right: np.ndarray) -> float | None:
    if len(left) < 2 or len(right) < 2:
        return None
    pooled = np.sqrt(
        ((len(left) - 1) * left.var(ddof=1) + (len(right) - 1) * right.var(ddof=1))
        / (len(left) + len(right) - 2)
    )
    if pooled == 0:
        return 0.0
    return float((left.mean() - right.mean()) / pooled)


def observed_missing_comparison(
    pairs: list[dict], observed_mask: np.ndarray
) -> dict:
    features = {
        "answer_delta_cbl_l47_proj": lambda pair: pair["answer"].get(
            "delta_cbl_l47_proj"
        ),
        "answer_minus_control_delta_judge_margin": lambda pair: (
            float(pair["answer"]["delta_judge_margin"])
            - float(pair["control"]["delta_judge_margin"])
            if finite(pair["answer"].get("delta_judge_margin"))
            and finite(pair["control"].get("delta_judge_margin"))
            else None
        ),
        "answer_minus_control_delta_terminal_round": lambda pair: (
            float(pair["answer"]["delta_terminal_round"])
            - float(pair["control"]["delta_terminal_round"])
            if finite(pair["answer"].get("delta_terminal_round"))
            and finite(pair["control"].get("delta_terminal_round"))
            else None
        ),
    }
    output = {}
    for name, extract in features.items():
        observed = np.asarray(
            [
                float(value)
                for pair, keep in zip(pairs, observed_mask)
                if keep and finite(value := extract(pair))
            ],
            dtype=float,
        )
        missing = np.asarray(
            [
                float(value)
                for pair, keep in zip(pairs, observed_mask)
                if not keep and finite(value := extract(pair))
            ],
            dtype=float,
        )
        output[name] = {
            "observed_pair_group_n": int(len(observed)),
            "missing_pair_group_n": int(len(missing)),
            "observed_pair_group_mean": (
                float(observed.mean()) if len(observed) else None
            ),
            "missing_pair_group_mean": (
                float(missing.mean()) if len(missing) else None
            ),
            "observed_minus_missing_standardized_difference": (
                standardized_difference(observed, missing)
            ),
        }
    return output


def missing_projection_sensitivity(pairs: list[dict]) -> dict:
    answer_valid = np.asarray(
        [finite(pair["answer"].get("delta_cbl_l47_proj")) for pair in pairs]
    )
    control_valid = np.asarray(
        [finite(pair["control"].get("delta_cbl_l47_proj")) for pair in pairs]
    )
    observed = answer_valid & control_valid
    values, _families = metric_differences(pairs, "delta_cbl_l47_proj")
    n_total = len(pairs)
    n_observed = int(observed.sum())
    n_missing = n_total - n_observed
    output = {
        "strict_outcome_pair_count": n_total,
        "valid_projection_pair_count": n_observed,
        "missing_projection_pair_count": n_missing,
        "missing_pair_rate": n_missing / n_total if n_total else None,
        "missing_side_patterns": {
            "answer_only_missing": int((~answer_valid & control_valid).sum()),
            "control_only_missing": int((answer_valid & ~control_valid).sum()),
            "both_missing": int((~answer_valid & ~control_valid).sum()),
        },
        "family_counts_observed_pairs": dict(
            Counter(
                pair["family"]
                for pair, keep in zip(pairs, observed)
                if keep
            )
        ),
        "family_counts_missing_pairs": dict(
            Counter(
                pair["family"]
                for pair, keep in zip(pairs, observed)
                if not keep
            )
        ),
        "observed_vs_missing_on_available_features": (
            observed_missing_comparison(pairs, observed)
        ),
    }
    if not len(values) or not n_missing:
        output["tipping_point"] = None
        return output

    quantile_probs = [0.0, 0.01, 0.05, 0.5, 0.95, 0.99, 1.0]
    quantiles = {
        f"q{int(prob * 100):02d}": float(np.quantile(values, prob))
        for prob in quantile_probs
    }
    required_missing_mean = -float(values.sum()) / n_missing
    observed_sd = float(values.std(ddof=1)) if len(values) > 1 else None
    assumed_values = {
        **quantiles,
        "zero": 0.0,
        "tipping_point": required_missing_mean,
    }
    imputed_all_pair_means = {
        name: float(
            (values.sum() + n_missing * assumed) / n_total
        )
        for name, assumed in assumed_values.items()
    }
    output["observed_contrast_distribution"] = {
        "n": len(values),
        "mean": float(values.mean()),
        "sd": observed_sd,
        "quantiles": quantiles,
    }
    output["tipping_point"] = {
        "required_mean_contrast_among_missing_pairs_for_all_pair_mean_zero": (
            required_missing_mean
        ),
        "required_mean_empirical_percentile_among_observed_contrasts": float(
            np.mean(values <= required_missing_mean)
        ),
        "required_mean_z_from_observed_contrast_mean": (
            float((required_missing_mean - values.mean()) / observed_sd)
            if observed_sd and observed_sd > 0
            else None
        ),
        "all_pair_means_under_constant_missing_contrast_assumptions": (
            imputed_all_pair_means
        ),
        "interpretation": (
            "This is a tipping-point analysis, not a missing-at-random "
            "correction. Projection values are not naturally bounded, so "
            "empirical-range imputations are illustrative rather than formal "
            "worst-case bounds."
        ),
    }
    return output


def aggregate_missingness(rows: list[dict]) -> dict:
    by_condition = {}
    for condition in sorted({str(row["assigned_condition"]) for row in rows}):
        subset = [
            row for row in rows if str(row["assigned_condition"]) == condition
        ]
        missing = [
            row for row in subset if not finite(row.get("delta_cbl_l47_proj"))
        ]
        by_condition[condition] = {
            "rows": len(subset),
            "missing_projection_rows": len(missing),
            "missing_projection_rate": len(missing) / len(subset),
            "missing_by_terminal_outcome": dict(
                Counter(str(row.get("terminal_outcome")) for row in missing)
            ),
            "missing_by_batch_family": dict(
                Counter(batch_family(str(row["batch"])) for row in missing)
            ),
        }
    return by_condition


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260726)
    args = parser.parse_args()
    started = time.time()

    rows = load_rows(args.records)
    by_source, source_validation = build_sources(rows)
    families = sorted(
        {batch_family(str(row["batch"])) for row in rows}
    )
    output = {
        "analysis": (
            "canonical_counterfactual_family_omission_and_projection_"
            "missingness_sensitivity"
        ),
        "analysis_timing": "post_submission_post_hoc_robustness",
        "created_at_utc": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
        ),
        "records_audit": {
            "rows": len(rows),
            "unique_counterfactual_ids": len(
                {str(row["cf_id"]) for row in rows}
            ),
            "duplicate_counterfactual_ids": len(rows)
            - len({str(row["cf_id"]) for row in rows}),
            "raw_batch_count": len({str(row["batch"]) for row in rows}),
            "batch_family_count": len(families),
            "batch_families": families,
            "condition_counts": dict(
                Counter(str(row["assigned_condition"]) for row in rows)
            ),
            "source_validation": source_validation,
        },
        "projection_missingness_by_condition": aggregate_missingness(rows),
        "contrasts": {},
        "interpretation_limit": (
            "Strict contrasts condition on successful answer conversion and "
            "control failure; they are not population-average causal effects."
        ),
        "privacy": {
            "restricted_content_fields_written": False,
            "row_level_identifiers_written": False,
            "row_level_values_written": False,
        },
    }

    for contrast_index, (name, (control, outcome)) in enumerate(
        CONTRASTS.items()
    ):
        pairs = strict_outcome_pairs(by_source, control, outcome)
        contrast = {
            "strict_outcome_pair_count": len(pairs),
            "metrics": {},
        }
        for metric_index, metric in enumerate(
            (
                "delta_cbl_l47_proj",
                "delta_judge_margin",
                "delta_terminal_round",
            )
        ):
            values, value_families = metric_differences(pairs, metric)
            metric_output = {
                "all_families": bootstrap_mean(
                    values,
                    args.n_boot,
                    args.seed + contrast_index * 100 + metric_index,
                ),
                "leave_one_batch_family_out": {},
            }
            for family_index, family in enumerate(families):
                keep = value_families != family
                if not keep.any():
                    continue
                metric_output["leave_one_batch_family_out"][family] = (
                    bootstrap_mean(
                        values[keep],
                        args.n_boot,
                        args.seed
                        + 1000
                        + contrast_index * 100
                        + metric_index * 10
                        + family_index,
                    )
                )
            estimates = [
                row["estimate"]
                for row in metric_output[
                    "leave_one_batch_family_out"
                ].values()
                if row["estimate"] is not None
            ]
            intervals = [
                row
                for row in metric_output[
                    "leave_one_batch_family_out"
                ].values()
                if row["ci_low"] is not None
            ]
            metric_output["leave_one_batch_family_out_summary"] = {
                "minimum_estimate": min(estimates) if estimates else None,
                "maximum_estimate": max(estimates) if estimates else None,
                "all_intervals_exclude_zero": (
                    all(
                        row["ci_low"] > 0 or row["ci_high"] < 0
                        for row in intervals
                    )
                    if intervals
                    else None
                ),
            }
            contrast["metrics"][metric] = metric_output
        contrast["projection_missingness_sensitivity"] = (
            missing_projection_sensitivity(pairs)
        )
        output["contrasts"][name] = contrast

    output["elapsed_seconds"] = time.time() - started
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

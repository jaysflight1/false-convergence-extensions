# Correctness readouts in non-converged runs

This exploratory follow-up asks whether terminal proposer activations distinguish
correct from incorrect answers among runs that did not end in accepted consensus.
It uses the complete audited non-converged cohort: 679 runs, 55 correct and 624
incorrect. The primary location is the proposer final token. Four inner folds
select among 60 layers independently inside each of five outer training folds.
The selection rule and classifier match the terminal-proposer analysis; the
iteration ceiling is 10,000 and convergence warnings abort evaluation.

The cohort includes 396 `MAX_ROUNDS` and 283 `JUDGE_PARSE_FAILED` terminal states.
It is therefore not a cohort consisting exclusively of valid judge decisions
requesting revision through the fifth round. This composition was discovered
before fitting and is documented in `PRE_FIT_TERMINATION_AMENDMENT.json`.
Subgroup results evaluate the same held-out predictions without refitting.

`aggregate_results.json` contains the resulting AUROCs, balanced accuracies,
selected layers, fold counts and percentile bootstrap intervals. The accepted
comparator reuses previously collected terminal-proposer held-out predictions on
1,436 accepted runs. It is descriptive: the groups differ in questions, training
sample sizes, stopping behavior and prevalence. Neither the difference between
cohorts nor above-chance prediction establishes convergence-specific information.

## Files

- `PROTOCOL.json`: protocol frozen before inspecting non-converged fitted results.
- `PRE_FIT_TERMINATION_AMENDMENT.json`: metadata-based subgroup amendment before fits.
- `INPUT_VALIDATION.json`: content-free input census and integrity receipts.
- `analyze.py`: standalone evaluator; no remote requests or model generation.
- `test_analyze.py`: grouped partition, selection, and resampling checks.
- `aggregate_results.json`: content-free numerical results.
- `VERIFICATION.json`: execution and independent numerical checks.

## Reproduction with authorized inputs

Provide a private directory containing:

1. `activations.npy`: float16 array of shape `(679, 60, 5376)` in the frozen cohort order.
2. `labels_groups.npz`: `y` (binary terminal correctness) and `groups` (opaque exact-question identifiers).
3. `termination_metadata.npz`: `terminal_states`, with values `MAX_ROUNDS` or `JUDGE_PARSE_FAILED` in the same order.

Copy the protocol and amendment into the output directory, then run:

```sh
python analyze.py --input-dir /path/to/private/inputs \
  --private-output /path/to/private/evaluation \
  --output /path/to/public/results
python -m unittest discover -s . -p test_analyze.py
```

Optionally supply `--accepted-oof /path/to/private/accepted_predictions.npz` with
arrays `y`, `fold_ids`, `terminal`, and `groups` to reproduce the descriptive
accepted comparator. The script checks its 1,436-case, 190-correct census and
requires no overlapping exact-question groups with the non-converged cohort.

The recorded run used Python 3.13.1, NumPy 1.26.4, scikit-learn 1.8.0 and
threadpoolctl. The evaluator uses standard NumPy/scikit-learn APIs. Public
artifacts exclude HLE text, original identifiers, per-case scores, raw activations,
and mappings to benchmark items. Those inputs must be obtained through an
appropriately authorized channel; the integrity receipts are not access links.

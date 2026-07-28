# Gemma grading-audit sensitivity

This directory reports the grading audit and label-sensitivity analysis for
`google/gemma-4-31B-it`. It contains aggregate results and analysis code only.
It does not contain HLE questions, reference answers, model responses,
row-level predictions, or run identifiers.

## Main findings

- One human audited all 2,115 graded final trajectories.
- Agreement with the automatic GPT-4o equivalence grader was 2,109/2,115
  (99.72%).
- Six labels changed, all from false convergence (FC) to true convergence
  (TC): 0.28% of all graded trajectories and 0.48% of automatic FC cases.
- The corrected composition is 190 TC / 1,246 FC / 624 TN / 55 FN.
- On the submitted fixed probe cells, reversing or excluding the six
  corrections changes balanced accuracy by at most 0.010 and AUROC by at most
  0.016; neither treatment reverses the result.

## Contents

- `results/REBUTTAL_RESPONSE_COMPACT.md`: space-efficient reviewer response.
- `results/REBUTTAL_RESPONSE.md`: complete reviewer response with all requested
  audit quantities and fixed-split sensitivity results.
- `results/METHODS_AND_RESULTS.md`: concise methods and both fixed and nested
  sensitivity results.
- `results/fixed_label_sensitivity.csv`: fixed-split aggregate metrics.
- `results/nested_label_sensitivity.csv`: nested-selection aggregate metrics.
- `results/grading_audit_sensitivity.json`: machine-readable aggregate record.
- `results/RUN_MANIFEST.json`: protocol, source revision, environment, privacy
  declaration, and output hashes.
- `analysis_code/run_grading_audit_sensitivity.py`: standalone analysis.
- `tests/test_grading_audit_sensitivity.py`: synthetic-data tests for label
  views, frozen grouped splits, metrics, and response coverage.
- `SHA256SUMS`: checksums for every file other than this README.

## Protocol

The three label views are constructed in memory without modifying trajectories
or activations:

1. `automatic`: reverse the six documented FC-to-TC corrections;
2. `audited`: use the corrected labels used in the paper analysis; and
3. `exclude_disputed`: remove the six corrected cases.

The fixed analysis uses the submitted protocol: seed 42, one frozen 70/30
grouped split, class-balanced logistic regression, and `C=0.01`. Split
membership, activation eligibility, layers, and hyperparameters are held fixed
across label views. The supporting nested analysis uses five frozen outer
grouped folds and four frozen inner grouped folds.

The pre-correction mapping is reconstructed by reversing exactly the six
documented changes because the current trajectory files preserve the corrected
labels rather than the original FC verdict fields. The restricted correction
ledger is intentionally excluded from this directory.

## Reproduction

Run against the source repository revision recorded in
`results/RUN_MANIFEST.json`, providing the restricted correction ledger
separately:

```bash
python analysis_code/run_grading_audit_sensitivity.py \
  --repo /path/to/hle-mech-interp \
  --ledger /restricted/path/correction_ledger.json \
  --output-dir /path/to/output \
  --n-jobs 8
```

Tests:

```bash
python -m unittest discover -s tests -v
```

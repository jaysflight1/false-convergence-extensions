# IAB 2026 reproducibility guide

This document covers the reviewer-safe analysis artifact for *False
Convergence: Representation-Level Signals of Incorrect Consensus in
Multi-Agent LLM Systems*.

## Public and restricted material

The public artifact contains analysis code, unit tests, configurations,
fold-level metrics, selected locations, cohort counts, content-free hashes,
and aggregate claim inputs. It does not contain HLE questions, reference
answers, transcripts, row-level grades or predictions, activations, run
identifiers, credentials, or local absolute paths.

The restricted data layout expected by the Gemma scripts is:

```text
<private-root>/data/baseline/runs/*.pkl
<private-root>/data/baseline/acts/*.npy
```

Only trusted project-generated pickle files should be loaded. Python pickle is
not safe for untrusted input.

## Environment and tests

The IAB analyses were checked under Python 3.13.1. Create an isolated
environment and install the pinned analysis dependencies:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/iab-analysis.txt
pytest -q tests/test_fully_nested_probe_selection.py \
  tests/test_build_grading_audit_artifact.py \
  tests/test_fully_nested_round0_terminal.py \
  tests/test_paired_assigned_projection_contrasts.py \
  tests/test_sanitize_nested_summary.py \
  tests/test_build_claim_registry.py
```

If private run records contain torch-backed values, also recreate the trusted
model-run environment's matching torch installation before loading them.

## Human grading-audit census

The public grading-audit artifact is generated from a restricted bundle that
contains the named auditor attestation, 2,115 reconstructed census rows, and
the six documented correction records. The exporter verifies the private file
hashes, correction-set alignment, transition counts, and census arithmetic.
It emits only aggregate automatic/final outcome counts, correction categories,
the approved-attestation status, and content hashes.

```bash
python src/grading/build_grading_audit_artifact.py \
  --restricted-root <private-root>/grading_audit/restricted \
  --output results/iab_2026/gemma/grading_audit/summary.json
```

The six corrected labels are reconstructed by reversing documented FC-to-TC
changes because the source pickles do not preserve their original automatic
verdict fields. Decisions for the 2,109 unchanged cases are reconstructed from
the approved full-census attestation rather than preserved per-case audit
clicks. The artifact therefore documents one-human-versus-automatic review
coverage; it does not report human-human inter-annotator agreement.

## Fully nested 300-location search

The analysis performs five grouped outer folds and four grouped inner folds.
Within every outer-training partition it selects among five anchors and 60
layers by mean inner balanced accuracy, then mean inner AUROC, fixed anchor
order, and lower layer number. It refits once on outer-train and evaluates once
on untouched outer-test data. Residual vectors are not standardized. TC is the
positive class.

```bash
python src/probing/fully_nested_probe_selection.py \
  --runs-dir <private-root>/data/baseline/runs \
  --acts-dir <private-root>/data/baseline/acts \
  --output-dir <private-output>/fully_nested_selection
```

The reviewer-safe aggregate at
`results/iab_2026/gemma/fully_nested_selection/summary.json` was generated from
the restricted output with:

```bash
python scripts/sanitize_nested_summary.py \
  --source <private-output>/fully_nested_summary.json \
  --output results/iab_2026/gemma/fully_nested_selection/summary.json \
  --source-commit a3ee8bc4fae581bf335750397968c33035f5d6dd
```

## Selection-aware round-0 versus terminal comparison

This analysis selects a proposer layer using only terminal activations in each
outer-training partition. At that selected layer, separate round-0 and
terminal probes are evaluated on the same untouched outer-test rows. A second
outer-fold comparison adds terminal probe scores to measured metadata and
inner-OOF round-0 scores. Metadata preprocessing and all stacking are
train-confined. The script writes aggregates by default; row-level OOF output
is restricted and opt-in.

```bash
python src/probing/fully_nested_round0_terminal.py \
  --repo <private-root> \
  --output results/iab_2026/gemma/fully_nested_round0_terminal/summary.json \
  --n-boot 2000 \
  --seed 20260824 \
  --n-jobs 5
```

## Assigned replay projection contrasts

The primary replay comparison is paired within source trajectory and does not
condition on the replay outcome. It compares replay-terminal minus
source-terminal projection movement for the corrected rewrite against the
style-only and matched-wrong controls. The input record file is restricted;
only the aggregate summary belongs in the anonymous artifact.

```bash
python src/replay/paired_assigned_projection_contrasts.py \
  --records <private-root>/results/counterfactual_records.jsonl \
  --output results/iab_2026/gemma/replay_assigned_projection_contrasts/summary.json
```

The result reports complete-case coverage for each paired contrast. It does
not establish causal mediation or a uniform per-trajectory effect.

## Claim registry

Regenerate the content-free registry and file hashes after updating any safe
aggregate:

```bash
python scripts/build_claim_registry.py \
  --results-root results/iab_2026 \
  --repo-root . \
  --output results/iab_2026/claim_registry.json
```

The registry records the source summary, analysis code, and SHA-256 digest for
each included claim. It is deliberately separate from private row-level audit
outputs.

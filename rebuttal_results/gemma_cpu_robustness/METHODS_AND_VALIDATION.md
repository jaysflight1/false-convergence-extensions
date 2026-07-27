# Methods and validation

## Scope

These are post-submission, post-hoc robustness analyses of the submitted Gemma
false-convergence experiment. They use the fixed source snapshot
`671228862ca6e31690232045353dd0cf3237c218`. No model inference was rerun, no
experimental cell was changed, and no test result was used to retrain a probe.

The primary cells are:

- proposer layer 32;
- critic BLOCKERS-label layer 47 (CBL L47).

Unless stated otherwise, probes are class-balanced L2 logistic regressions
with `C=0.01`. The eligible proposer pool contains 1,436 trajectories (190 TC,
1,246 FC); CBL contains 1,435 (190 TC, 1,245 FC).

## Analyses

### Record identity and grading-artifact coverage

The audit loaded all 2,145 baseline records and hashed each serialized
question object in memory. It found 2,145 unique run IDs and 2,145 unique
question-content hashes. Every eligible example in each probe pool also had
unique question content. Consequently, grouping by recorded run ID is
equivalent to grouping by question for these analyses.

The grading artifact present in the source snapshot contains 480 rows covering
446 current baseline files. It is not a complete automatic-to-final label
mapping for the submitted pool and contains no independent second-annotator
labels. This release therefore makes no full-pool agreement or
inter-annotator-agreement claim.

### Selection-aware evaluation

The selection summary consolidates existing artifacts from the fixed source
snapshot:

- five-fold nested layer selection performed separately within each anchor;
- archived seed-42 70/30 group holdouts for proposer L32 and CBL L47;
- held-out shuffle and random-direction controls;
- neighboring-layer results.

Layer selection was nested within anchor, not jointly over every evaluated
anchor-layer cell. The archived holdouts were evaluated once. The consolidated
aggregate is `summaries/probe_selection_validity.json`.

### Direction stability

For each locked cell, the canonical probe was fit on the archived 70% training
partition. The training groups were then resampled with replacement 1,000
times. A class-balanced probe was refit for each resample, oriented so the
training TC-minus-FC projection was positive, and compared with the canonical
unit coefficient vector by cosine similarity. All bootstrap models were
evaluated on the same untouched 30% partition.

The cosine distribution measures stability of the fitted direction under
training-set perturbation. It is not an independent performance interval,
because every bootstrap fit shares the same held-out partition.

`analysis_code/run_direction_stability.py` is a release-focused extraction of
the direction-bootstrap routine from the executed analysis script. The
released CSV is the archived aggregate output of that run; the extracted
implementation preserves the locked split, probe, grouping, orientation,
seeds, and summary statistics while omitting unrelated analyses.

### Nested offline utility

All reported utility predictions are outer-fold held out. Five outer grouped
folds were used. Within each outer training fold, four-fold inner
cross-fitting produced scores for Platt calibration and for selecting
thresholds targeting 1%, 5%, or 10% false-positive rates. Calibration used
natural-prevalence labels and no class weighting. The outer test fold was
applied once.

Reported metrics include AUROC, average precision, Brier score, ten-bin
expected calibration error, and observed operating-point performance.

### Round-0 versus terminal representations

Round-0 and terminal proposer scores were computed on identical trajectories
and outer folds. Score normalization parameters were learned from outer
training data only. Primary effects are means of within-fold AUROC
differences:

- terminal minus round 0;
- metadata plus round 0 plus terminal minus metadata plus round 0.

The second contrast tests incremental predictive information beyond measured
metadata and the pre-interaction representation. Neither contrast establishes
that the model uses the decoded direction.

### Pair-aware metadata matching

Each TC trajectory was matched without replacement to one FC trajectory
within exact `(subject, terminal_round)` strata. Distance used standardized
proposer, critic, and judge sequence lengths, judge margin, critic-issue
count, and answer length. All 190 TC trajectories were retained. Matched pair
IDs stayed together in cross-validation and bootstrap resampling.

This is a conditional balance diagnostic on the matched population, not an
estimate of population-wide monitoring performance.

### Subject holdouts

Each subject family was held out in turn. Only held-out subjects with at least
20 TC and 20 FC examples were treated as powered for interpretation. This
criterion was met by Biology/Medicine and Math. Intervals resample held-out
predictions.

### Counterfactual robustness

The canonical counterfactual aggregate contains 3,705 records from 1,235
sources and seven collection families. Strict source-paired contrasts compare:

- corrected-TC with style-preserving FC;
- corrected-TC with matched-wrong FC.

Each collection family was omitted in turn. Source pairs were the bootstrap
unit. For the matched-wrong contrast, 39 of 204 strict outcome pairs lack the
control projection, all in one family. The release reports a tipping-point
calculation for these missing values. Because projection values are
unbounded, this is not a finite worst-case bound.

These contrasts condition on successful answer conversion and control
failure. They are not intention-to-treat or population-average causal effects.

### Permutation p-values

Saved 50-permutation exceedance counts were converted from `b/B` to the
finite-sample form `(b+1)/(B+1)`. The minimum resolvable p-value is therefore
`1/51 = 0.0196`. These cellwise values do not constitute a joint max-statistic
correction over all evaluated cells.

## Uncertainty and interpretation

Except for direction stability, intervals resample held-out or out-of-fold
predictions, with matched pairs resampled as units where applicable. The
complete training pipeline is not refit within every interval bootstrap draw.
The intervals therefore measure sampling variability conditional on the
fitted predictions, not full model-fitting uncertainty.

The results support partial linear decodability in this Gemma/BLOCKERS/HLE
setting and show that terminal interaction state adds information beyond
round 0 and measured metadata. They do not establish a complete causal
mechanism, model use of the direction, broad cross-domain generality, or
deployment-ready monitoring.

## Reproduction

The commands below require the trusted restricted source snapshot. Do not use
the scripts with untrusted pickle files.

```bash
python analysis_code/run_artifact_audit.py \
  --repo "$SOURCE_REPO" \
  --output summaries/artifact_identity_and_grading_audit.json \
  --documented-fc-to-tc 3

python analysis_code/run_direction_stability.py \
  --repo "$SOURCE_REPO" \
  --output tables/direction_stability.csv \
  --n-fits 1000 \
  --n-jobs 24 \
  --seed 20260723

python analysis_code/run_counterfactual_sensitivity.py \
  --records "$SOURCE_REPO/results/counterfactual/aggregate/terminal_graded_cbl_l47_analysis/counterfactual_records.jsonl" \
  --output summaries/counterfactual_family_and_missingness_sensitivity.json \
  --n-boot 2000 \
  --seed 20260726

python analysis_code/run_probe_rigor_followup.py \
  --repo "$SOURCE_REPO" \
  --output summaries/probe_rigor_followup_final.json \
  --n-boot 2000 \
  --seed 20260726
```

Validation:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
  -s tests -p 'test_*.py' -v

shasum -a 256 -c SHA256SUMS
```

The pinned software environment, seeds, and source revision are recorded in
`RUN_MANIFEST.json`.

## Data boundary

This release contains only aggregate counts, metrics, intervals, feature and
subject-family names, analysis code, and documentation. It contains no HLE
questions, gold answers, transcripts, row-level labels or predictions, row
identifiers, activation values, model weights, credentials, or runtime
environments.

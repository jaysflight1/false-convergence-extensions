# Gemma false-convergence robustness results

This directory contains aggregate robustness analyses for the Gemma
false-convergence experiment. The analyses use source snapshot
`671228862ca6e31690232045353dd0cf3237c218`, proposer layer 32, and critic
BLOCKERS-label layer 47 (CBL L47). They do not rerun model inference or alter
the submitted experimental cells.

All analyses are post-submission, post-hoc robustness checks. The release
contains final aggregate results, analysis code, validation tests, and
reproducibility metadata.

## Primary findings

### Selection-aware evaluation

Five-fold layer selection nested separately within each anchor produced mean
held-out AUROC `0.708` for proposer and `0.653` for CBL. Archived 70/30 locked
holdouts produced:

| Cell | Test N | AUROC |
|---|---:|---:|
| Proposer L32 | 431 | `0.736 [0.663, 0.804]` |
| CBL L47 | 430 | `0.604 [0.527, 0.678]` |

Selection was nested within anchor, not jointly across every evaluated
anchor-layer cell. The locked cells were evaluated once.

### Direction stability

Across 1,000 grouped training-set bootstrap fits per cell:

| Cell | Median cosine to canonical direction | 5th–95th percentiles | Positive cosine |
|---|---:|---:|---:|
| Proposer L32 | `0.783` | `0.741–0.824` | `100%` |
| CBL L47 | `0.804` | `0.761–0.838` | `100%` |

The decoded directions retain consistent orientation under training-set
perturbation, with nontrivial coefficient variability.

### Terminal state versus round 0

On the same 1,436 trajectories and outer folds:

- terminal minus round-0 ΔAUROC: `0.068 [0.022, 0.115]`;
- terminal increment beyond metadata plus round 0:
  `0.051 [0.021, 0.080]`.

Terminal proposer state therefore adds predictive information beyond the
pre-interaction state and measured metadata. This does not show that the model
uses the decoded direction.

### Pair-aware metadata matching

Each TC example was matched without replacement to one FC example within
exact `(subject, terminal_round)` strata. Matching used proposer, critic, and
judge sequence lengths, judge margin, critic-issue count, and answer length.
All 190 TC examples were retained; maximum absolute standardized mean
difference was `0.036`.

| Cell | Matched pairs | AUROC |
|---|---:|---:|
| Proposer L32 | 190 | `0.659 [0.606, 0.711]` |
| CBL L47 | 190 | `0.638 [0.584, 0.690]` |

This is a conditional matched-sample diagnostic, not population monitoring
performance.

### Counterfactual robustness

The canonical aggregate contains 3,705 counterfactual records from 1,235
sources and seven collection families.

| Strict source-paired contrast | Valid projection pairs | Mean projection difference | 95% interval | Whole-family omission range |
|---|---:|---:|---:|---:|
| Corrected-TC minus style-FC | 230 | `0.209` | `[0.145, 0.276]` | `0.193–0.226` |
| Corrected-TC minus matched-wrong-FC | 165 | `0.159` | `[0.079, 0.243]` | `0.151–0.180` |

Every whole-family omission interval excludes zero. The matched-wrong
contrast has 39 additional strict outcome pairs with a missing control
projection, all from one family. Their mean contrast would need to be
`-0.672` to reduce the 204-pair mean to zero. Because projections are
unbounded, this is a tipping-point calculation rather than a finite worst-case
bound.

These contrasts condition on successful answer conversion and control
failure; they are not population-average causal effects.

## Additional findings and limitations

### Offline utility

Five-fold outer cross-fitting was used throughout. Calibration and operating
thresholds were learned entirely within each outer training fold using
four-fold inner cross-fitting.

| Representation | AUROC | Average precision | Brier score | ECE |
|---|---:|---:|---:|---:|
| Proposer L32 | `0.716 [0.674, 0.756]` | `0.329 [0.266, 0.395]` | `0.105 [0.093, 0.117]` | `0.018 [0.011, 0.036]` |
| CBL L47 | `0.658 [0.613, 0.699]` | `0.243 [0.196, 0.301]` | `0.110 [0.098, 0.123]` | `0.010 [0.007, 0.031]` |

At the 1% training-FPR target, observed test FPR/recall was `0.002/0.079`
for proposer and `0.006/0.047` for CBL. The representations provide modest
offline ranking but poor low-FPR sensitivity; these results do not support
deployment readiness.

### Subject holdouts

Only Biology/Medicine and Math met the stated minimum of 20 TC and 20 FC test
examples. Proposer AUROC was `0.719 [0.606, 0.818]` for Biology/Medicine and
`0.631 [0.572, 0.688]` for Math. CBL AUROC was
`0.635 [0.521, 0.746]` and `0.627 [0.567, 0.684]`, respectively. These
results support limited subject transfer, not broad domain generality.

### Record identity and grading coverage

All 2,145 baseline records loaded successfully and contained 2,145 unique run
IDs and 2,145 unique hashes of the serialized question objects. Every eligible
example in both probe pools has unique recorded question content, so run-ID
grouping is equivalent to question grouping in these analyses.

The grading artifact present in the source snapshot contains 480 rows covering
446 current baseline files. It is not a complete automatic-to-final label
mapping for the submitted pool and contains no independent second-annotator
labels. This release does not claim otherwise.

### Permutation resolution

Saved 50-permutation results were converted to the finite-sample form
`(b+1)/(B+1)`. The minimum resolvable p-value is `0.0196`. At CBL, the
canonical `C=0.01` margin-increment p-value is `0.0392`; the `C=0.001` value
is `0.0588`. These are cellwise, coarse-resolution values, not a joint
correction over all evaluated cells.

## Contents

`gemma_cpu_robustness/` contains:

- `METHODS_AND_VALIDATION.md`: analysis definitions, uncertainty, caveats, and
  reproduction commands;
- `RUN_MANIFEST.json`: source revision, environment, seeds, resampling counts,
  commands, and validation record;
- `summaries/`: complete aggregate JSON outputs;
- `tables/`: compact aggregate CSV outputs;
- `analysis_code/`: analysis implementations;
- `tests/`: synthetic-design tests;
- `SHA256SUMS`: per-file integrity hashes.

The compact cross-analysis table is
[`headline_results.csv`](./gemma_cpu_robustness/tables/headline_results.csv).
Detailed methods are in
[`METHODS_AND_VALIDATION.md`](./gemma_cpu_robustness/METHODS_AND_VALIDATION.md).

## Verification and data boundary

From `rebuttal_results/`:

```bash
shasum -a 256 -c SHA256SUMS

cd gemma_cpu_robustness
shasum -a 256 -c SHA256SUMS
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
  -s tests -p 'test_*.py' -v
```

The scripts load trusted restricted pickle artifacts and must not be used with
untrusted pickle files.

This release contains no HLE questions, gold answers, transcripts, row-level
labels or predictions, row identifiers, activation values, model weights,
credentials, or runtime environments. Released material is limited to
aggregate counts, metrics, intervals, feature and subject-family names,
analysis code, integrity metadata, and essential documentation.

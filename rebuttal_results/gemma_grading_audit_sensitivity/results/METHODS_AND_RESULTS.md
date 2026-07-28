# Gemma grading-audit sensitivity: methods and results

## Audit

- Scope: all 2,115 graded final Gemma trajectories.
- One human auditor; human-human inter-annotator agreement is unavailable.
- Agreement: 2,109/2,115 (99.72%).
- Corrections: six FC-to-TC, 0.28% overall and 0.48% of automatic FC.
- No unresolved cases and no other transition types.
- Error categories: four answer-equivalence cases and two intended-precision rounding cases.
- Provenance: the automatic-label view is reconstructed by reversing the six documented changes; original FC verdict fields are not preserved in the current pickles.

## Fixed split

Seed 42; 70/30 grouped split; class-balanced L2 logistic regression; C=0.01. The split is constructed once and reused across conditions.

| Readout | Condition | Train TC/FC | Test TC/FC | Bal. acc. | AUROC | Cosine to audited |
|---|---|---:|---:|---:|---:|---:|
| Proposer L32 | automatic | 132/873 | 52/379 | 0.613330 | 0.740410 | 0.990121 |
| Proposer L32 | audited | 134/871 | 56/375 | 0.618976 | 0.736381 | 1.000000 |
| Proposer L32 | exclude_disputed | 132/871 | 52/375 | 0.614128 | 0.742051 | 0.991884 |
| CBL/L47 | automatic | 126/879 | 58/372 | 0.556034 | 0.619855 | 0.977638 |
| CBL/L47 | audited | 129/876 | 61/369 | 0.565218 | 0.604158 | 1.000000 |
| CBL/L47 | exclude_disputed | 126/876 | 58/369 | 0.555018 | 0.619241 | 0.979514 |

## Nested selection

Five outer grouped folds and four inner grouped folds. Fold memberships are frozen before relabeling or exclusion; selection uses only each outer-training partition.

| Anchor | Condition | Selected layers | Bal. acc. | AUROC |
|---|---|---|---:|---:|
| Proposer | automatic | 7, 33, 35, 32, 32 | 0.614966 | 0.693880 |
| Proposer | audited | 31, 33, 35, 33, 32 | 0.615212 | 0.707937 |
| Proposer | exclude_disputed | 7, 33, 35, 32, 32 | 0.617690 | 0.694134 |
| CBL | automatic | 38, 49, 35, 49, 48 | 0.633354 | 0.696527 |
| CBL | audited | 37, 11, 33, 34, 49 | 0.604415 | 0.653384 |
| CBL | exclude_disputed | 37, 45, 35, 49, 48 | 0.633646 | 0.692914 |

## Interpretation rule

All conditions and metrics were specified before observing sensitivity results. No layer, seed, regularization value, or subset was selected based on favorability.

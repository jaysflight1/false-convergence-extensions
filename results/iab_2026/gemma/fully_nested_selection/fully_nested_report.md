# Fully nested TC/FC probe-selection analysis

## Method

The analysis used 5 outer GroupKFold splits and 4 inner GroupKFold splits, grouping by question ID. Because these records contain raw question text rather than explicit IDs, the group ID is a SHA-256 hash of the exact text.
The common cohort contains 1432 trajectories (189 TC and 1243 FC) with all five anchor families available.
Within each outer-training partition, all configured anchor-layer candidates were compared by mean four-fold inner balanced accuracy. Ties were resolved by higher mean inner balanced accuracy; then higher mean inner AUROC; then earlier fixed anchor order; then lower layer number. The selected probe was refit on the full outer-training partition and evaluated once on the untouched outer-test partition.
The probe was class-balanced L2 logistic regression with C=0.01, max_iter=2000, no feature scaling, TC-positive orientation, and the default zero decision threshold.

## Data-leakage safeguards

- Outer-test rows and question groups are excluded from every inner fit and selection score.
- The global anchor and layer are selected only after inner scores are complete.
- Proposer and critic-BLOCKERS family layers use the same inner-only rule.
- The TC-positive orientation, C, threshold, anchor order, and tie-break rule were fixed before evaluation.
- Every recorded outer and inner question-group overlap count is zero.

## Per-fold results

| Analysis | Fold | Selected location | Inner bal-acc | Inner AUROC | Outer bal-acc | Outer AUROC |
|---|---:|---|---:|---:|---:|---:|
| Global 300-location search | 0 | judge_decision_label L32 | 0.661 | 0.706 | 0.606 | 0.697 |
| Global 300-location search | 1 | proposer L34 | 0.640 | 0.735 | 0.681 | 0.741 |
| Global 300-location search | 2 | critic_blockers_label L45 | 0.676 | 0.707 | 0.628 | 0.644 |
| Global 300-location search | 3 | judge_decision_label L32 | 0.639 | 0.703 | 0.689 | 0.751 |
| Global 300-location search | 4 | judge_decision_label L31 | 0.657 | 0.699 | 0.641 | 0.680 |
| Proposer final-token family | 0 | proposer L28 | 0.652 | 0.686 | 0.609 | 0.697 |
| Proposer final-token family | 1 | proposer L34 | 0.640 | 0.735 | 0.681 | 0.741 |
| Proposer final-token family | 2 | proposer L28 | 0.674 | 0.726 | 0.564 | 0.614 |
| Proposer final-token family | 3 | proposer L34 | 0.630 | 0.711 | 0.673 | 0.755 |
| Proposer final-token family | 4 | proposer L33 | 0.641 | 0.714 | 0.626 | 0.751 |
| Critic BLOCKERS-label family | 0 | critic_blockers_label L49 | 0.658 | 0.694 | 0.622 | 0.622 |
| Critic BLOCKERS-label family | 1 | critic_blockers_label L47 | 0.638 | 0.686 | 0.679 | 0.726 |
| Critic BLOCKERS-label family | 2 | critic_blockers_label L45 | 0.676 | 0.707 | 0.628 | 0.644 |
| Critic BLOCKERS-label family | 3 | critic_blockers_label L34 | 0.634 | 0.683 | 0.626 | 0.681 |
| Critic BLOCKERS-label family | 4 | critic_blockers_label L32 | 0.626 | 0.677 | 0.596 | 0.661 |

## Aggregate results

| Analysis | Mean outer bal-acc ± SD | Mean outer AUROC ± SD | Pooled OOF bal-acc | Pooled OOF AUROC |
|---|---:|---:|---:|---:|
| Global 300-location search | 0.649 ± 0.031 | 0.702 ± 0.039 | 0.646 | 0.700 |
| Proposer final-token family | 0.631 ± 0.043 | 0.711 ± 0.053 | 0.630 | 0.714 |
| Critic BLOCKERS-label family | 0.630 ± 0.027 | 0.667 ± 0.035 | 0.631 | 0.668 |

## Selection stability

### Global 300-location search

| Selected location | Outer-fold count |
|---|---:|
| judge_decision_label:L32 | 2 |
| critic_blockers_label:L45 | 1 |
| judge_decision_label:L31 | 1 |
| proposer:L34 | 1 |

### Proposer final-token family

| Selected location | Outer-fold count |
|---|---:|
| proposer:L28 | 2 |
| proposer:L34 | 2 |
| proposer:L33 | 1 |

### Critic BLOCKERS-label family

| Selected location | Outer-fold count |
|---|---:|
| critic_blockers_label:L32 | 1 |
| critic_blockers_label:L34 | 1 |
| critic_blockers_label:L45 | 1 |
| critic_blockers_label:L47 | 1 |
| critic_blockers_label:L49 | 1 |

## Interpretation

The global analysis tests whether the complete 300-location selection procedure identifies linearly decodable TC/FC information that generalizes to unseen question groups. A claim that this exceeds selection-aware chance requires the separate full-procedure shuffled-label null.
The two role-specific analyses validate the predefined proposer final-token and critic BLOCKERS-label anchor families while selecting layers inside the nested procedure. They do not validate exact fixed layers L32 or L47.
This analysis does not establish that L32 or L47 is uniquely privileged, that an exact CBL/L47 direction is selection-independent, that any probe direction is causal, or that the model uses the decoded direction when deciding to converge.

## Reviewer-ready paragraph

We repeated probe selection in a fully nested, question-grouped procedure. In each of five outer folds, only the outer-training partition was used for four-fold inner comparison of every one of the 300 anchor-layer locations; ties were resolved by a prespecified balanced-accuracy/AUROC/anchor/layer rule. The selected cell was then refit on the complete outer-training partition and evaluated once on the untouched outer-test partition. We separately applied the same layer-selection procedure to the predefined proposer final-token and critic BLOCKERS-label families. Thus the global result evaluates the complete search procedure, whereas the role-specific results validate anchor families rather than exact layers L32 or L47. We did not run a full-procedure permutation null, so this is a selection-aware held-out estimate rather than a permutation-derived significance test.

## Runtime and compute

- Wall time: 13.70 minutes.
- Peak RSS: 2.24 GiB.
- Mean process CPU: 369.7%.
- Worker threads: 5; BLAS threads per fit: 1.

The real-label metrics above are newly computed by this script. The earlier repository summary was consulted only for audit context and was not used to choose any candidate here.

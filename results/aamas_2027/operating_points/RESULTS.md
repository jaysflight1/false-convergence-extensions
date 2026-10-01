# Saved-prediction operating-point evaluation

**Status:** completed and independently verified. No new inference or model fitting.

## Scope and evaluation policy

This is a descriptive follow-up on previously inspected data and saved predictions, not an independent replication or an originally confirmatory endpoint. The follow-up protocol was fixed before calculating these new AP and operating-point results, after the original verifier AUROCs were known.

All systems use the same 1,436 unique questions (190 TC, 1,246 FC) and five historical outer folds. The previously verified outer-fold predictions and their individual fold receipts were checked against the original cohort, opaque-ID mapping, collected verifier probabilities, and train/test partitions. No question text or individual prediction is included here.

Discrimination metrics are equal-weight means of within-fold metrics. AP is noninterpolated average precision, computed separately with TC positive and FC positive. This is not trapezoidal PR area. Overall TC and FC prevalences are 0.132312 and 0.867688; prevalence is the random-ranking reference, not an exact finite-sample expectation for AP. Per-fold prevalences and results are in aggregate_results.json.

Operating points independently rank each outer fold and select ceil(budget × fold size). Nominal 10%, 25%, and 50% budgets therefore select 145, 360, and 720 cases (10.10%, 25.07%, and 50.14%). Retention selects highest TC scores; flagging selects lowest TC scores. Counts are aggregated only after separate within-fold selections, avoiding comparisons of score scales from different fitted models. Equal-score ties use a fixed label-blind hash of the opaque identifier. This is a retrospective fixed-budget ranking policy, not a validated fixed score threshold for deployment.

Intervals are percentile intervals from 2,000 paired question-bootstrap draws within the fixed folds. Every draw resamples and reranks cases for all systems and budgets. Class counts are not fixed: unconditional resampling allows prevalence variation to affect AP and policy yields. All 2,000 draws were valid. The intervals condition on fitted predictors, selected layers, collected verifier outputs, and the historical cohort; they exclude retraining, model-selection, grading and verifier-response uncertainty. They are descriptive and unadjusted for multiple comparisons.

The matched verifier-only logistic score and raw verifier score have exactly the same within-fold order and all reported ranking metrics, including tied-score AP and every bootstrap result. Tables collapse these identical rows; aggregate_results.json retains both. Class-balanced decision scores are not interpreted as calibrated correctness probabilities, and no calibration was fitted.

## Discrimination

| Predictor | Mean fold AUROC [95% interval] | TC AP [95% interval] | FC AP [95% interval] |
|---|---:|---:|---:|
| Terminal activation | 0.748 [0.707, 0.785] | 0.356 [0.307, 0.438] | 0.940 [0.923, 0.956] |
| Reasoning verifier | 0.767 [0.734, 0.798] | 0.300 [0.261, 0.357] | 0.951 [0.940, 0.962] |
| Verifier + activation | 0.825 [0.794, 0.853] | 0.415 [0.364, 0.486] | 0.966 [0.956, 0.975] |

## Retention: keep the highest TC scores

| Budget | Predictor | Retained TC / FC | Correctness %, interval | TC recall %, interval |
|---|---|---:|---:|---:|
| 10% | Terminal activation | 55 / 90 | 37.9 [29.0, 45.5] | 28.9 [23.0, 34.3] |
| 10% | Reasoning verifier | 44 / 101 | 30.3 [23.4, 37.9] | 23.2 [18.1, 28.9] |
| 10% | Verifier + activation | 66 / 79 | 45.5 [37.2, 53.8] | 34.7 [29.2, 40.8] |
| 25% | Terminal activation | 107 / 253 | 29.7 [24.4, 34.2] | 56.3 [48.6, 62.6] |
| 25% | Reasoning verifier | 111 / 249 | 30.8 [26.4, 36.1] | 58.4 [52.5, 65.1] |
| 25% | Verifier + activation | 126 / 234 | 35.0 [29.4, 39.5] | 66.3 [59.0, 72.3] |
| 50% | Terminal activation | 152 / 568 | 21.1 [18.2, 24.2] | 80.0 [74.0, 85.4] |
| 50% | Reasoning verifier | 161 / 559 | 22.4 [18.9, 25.4] | 84.7 [78.6, 89.0] |
| 50% | Verifier + activation | 172 / 548 | 23.9 [20.7, 27.2] | 90.5 [86.4, 94.8] |

Retained-error fraction is 100% minus correctness. Discarded TC and FC counts, count intervals, and actual budget fractions are included in aggregate_results.json.

## Flagging: send the lowest TC scores for review

| Budget | Predictor | Flagged FC / TC | FC precision %, interval | FC recall %, interval | Unflagged correctness %, interval |
|---|---|---:|---:|---:|---:|
| 10% | Terminal activation | 141 / 4 | 97.2 [93.8, 99.3] | 11.3 [10.9, 11.6] | 14.4 [12.5, 16.3] |
| 10% | Reasoning verifier | 143 / 2 | 98.6 [95.9, 100.0] | 11.5 [11.1, 11.8] | 14.6 [12.6, 16.5] |
| 10% | Verifier + activation | 144 / 1 | 99.3 [97.2, 100.0] | 11.6 [11.2, 11.8] | 14.6 [12.8, 16.6] |
| 25% | Terminal activation | 346 / 14 | 96.1 [93.6, 97.8] | 27.8 [27.0, 28.4] | 16.4 [14.0, 18.6] |
| 25% | Reasoning verifier | 353 / 7 | 98.1 [96.1, 99.2] | 28.3 [27.6, 28.9] | 17.0 [14.7, 19.2] |
| 25% | Verifier + activation | 355 / 5 | 98.6 [96.9, 99.4] | 28.5 [27.9, 29.1] | 17.2 [15.0, 19.5] |
| 50% | Terminal activation | 681 / 39 | 94.6 [92.9, 96.2] | 54.7 [53.6, 55.8] | 21.1 [18.3, 24.3] |
| 50% | Reasoning verifier | 691 / 29 | 96.0 [94.0, 97.1] | 55.5 [54.2, 56.4] | 22.5 [19.0, 25.4] |
| 50% | Verifier + activation | 702 / 18 | 97.5 [96.2, 98.6] | 56.3 [55.2, 57.5] | 24.0 [20.8, 27.4] |

Flagged TC cases are correct answers sent for review unnecessarily. High FC precision should be read against the 86.8% FC prevalence. Flagging 10% cannot recover most errors in a cohort where 86.8% of answers are incorrect.

## Paired comparisons

All entries below are differences with paired 95% intervals; operating-point differences are percentage points. Full count, recall, error and remaining-set contrasts are in aggregate_results.json.

| Contrast | TC AP | FC AP | Retain 10% correctness (pp) | Retain 25% correctness (pp) | Retain 50% correctness (pp) |
|---|---:|---:|---:|---:|---:|
| Combined − verifier | 0.1145 [0.0796, 0.1596] | 0.0147 [0.0075, 0.0224] | 15.17 [7.59, 22.78] | 4.17 [0.00, 6.95] | 1.53 [0.69, 3.06] |
| Combined − terminal | 0.0593 [-0.0001, 0.1077] | 0.0262 [0.0140, 0.0380] | 7.59 [0.69, 15.86] | 5.28 [1.39, 9.17] | 2.78 [1.25, 4.58] |
| Terminal − verifier | 0.0552 [-0.0069, 0.1329] | -0.0115 [-0.0273, 0.0052] | 7.59 [-2.07, 16.55] | -1.11 [-6.67, 3.06] | -1.25 [-3.19, 0.97] |
| Matched verifier − raw verifier | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |

| Contrast | Flag 10% FC precision (pp) | Flag 25% FC precision (pp) | Flag 50% FC precision (pp) |
|---|---:|---:|---:|
| Combined − verifier | 0.69 [-2.07, 2.76] | 0.56 [-1.11, 2.50] | 1.53 [0.69, 3.06] |
| Combined − terminal | 2.07 [-0.69, 5.52] | 2.50 [0.83, 4.44] | 2.92 [1.25, 4.58] |
| Terminal − verifier | -1.38 [-4.83, 1.40] | -1.94 [-4.44, 0.83] | -1.39 [-3.06, 0.97] |
| Matched verifier − raw verifier | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |

## Interpretation and limits

- The combined predictor improves TC AP over the verifier by 0.1145 [0.0796, 0.1596]. At 10% retention it keeps 66 correct answers, versus 44 for the verifier, a correctness gain of 15.17 percentage points [7.59, 22.78].
- The combined predictor has the best point estimate at every examined retention budget. Its paired correctness interval relative to the verifier includes zero at 25% retention and excludes zero at 10% and 50%.
- Relative to the terminal probe, the combined predictor improves correctness at all three examined retention budgets; its TC-AP interval narrowly includes zero (difference 0.0593 [−0.0001, 0.1077]).
- Flagging 10% or 25% of cases yields only small incremental FC-precision/recall gains over the verifier, with paired intervals spanning zero. The 50% flagging comparison is positive. This is not a uniform improvement at every operating point.
- Even at 10% retention, the combined method is correct on only 45.5% of retained answers. The results support prioritization/enrichment on this historical cohort, not reliable automatic acceptance, calibrated certainty, or deployment performance.
- No costs, utilities, or thresholds were optimized, and no additional operating budgets were selected after seeing results.

## Verification

All point metrics, 20 bootstrap draws and all intervals were independently checked. See VERIFICATION_SUMMARY.json.

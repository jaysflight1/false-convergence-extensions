# Alternative-anchor replay diagnostic

This post-collection robustness diagnostic is reported in Supplement Section F.3, "Alternative critic-token readout." Both assigned contrasts and the exact-original-baseline sensitivity are retained here.

This analysis changes the readout anchor from the critic's BLOCKERS label to its final response token, while retaining stored layer 47. The coordinate and procedure were fixed before calculating the new replay projections. There is no layer search or selection using replay effects.

A class-balanced logistic regression (`C=0.01`) is fitted once on the original accepted baseline trajectories. Its coefficient is oriented toward true convergence and unit-normalized. Every eligible assigned replay is evaluated at its eventual terminal state, including replays that continue for further rounds. The two comparisons are corrected minus style-only and corrected minus matched-wrong within source. Missing activations exclude only incomplete pairs. Confidence intervals use 5,000 paired source bootstrap resamples and condition on the fitted direction.

The original CBL baseline cohort excludes one FC case that has a critic-final activation. A sensitivity analysis repeats the fit using the exact original baseline cohort; this check was specified from inventory alone before calculating replay projections.

This diagnostic tests dependence on the within-critic token anchor. It does not establish a causal internal mechanism, an independent model replication, or invariance across arbitrary anchors or layers. Baseline fitting includes the original source trajectories; that matches the original frozen-direction analysis.

## Results

All raw array identities and audited original labels were verified before analysis. The 1,235 assigned source trajectories produced 1,234 complete corrected/style pairs and 1,103 complete corrected/matched-wrong pairs. The alternative anchor's availability mask exactly matches the original CBL mask.

| Source-paired contrast | Mean raw projection difference | 95% bootstrap interval | Pairs |
|---|---:|---:|---:|
| Corrected minus style-only | 0.1016 | [0.0615, 0.1418] | 1,234 |
| Corrected minus matched-wrong | 0.0354 | [-0.0069, 0.0767] | 1,103 |

The correction-versus-style contrast is positive at this alternative critic anchor. The matched-wrong contrast remains uncertain because its interval includes zero; the analysis therefore does not establish robustness of both control comparisons across anchors. Fitting on the exact original 1,435-row baseline cohort gives essentially unchanged results (0.1014 [0.0613, 0.1413] and 0.0353 [-0.0068, 0.0764], respectively). These raw projection units should not be interpreted as behavioral accuracy changes or compared as effect magnitudes across different readout coordinates.

## Running

Use Python with NumPy, SciPy, scikit-learn, and threadpoolctl. The executed versions are recorded in `VERIFICATION.json`.

```
python analyze.py --inputs PRIVATE_INPUTS.npz --output aggregate_results.json
python -m unittest discover -s . -p 'test_*.py' -v
```

The private NPZ has these fields:

| Field | Shape | Meaning |
|---|---|---|
| `baseline_x` | baseline rows × hidden dimension | FP32 vectors extracted at the fixed terminal coordinate |
| `baseline_y` | baseline rows | 1 for TC, 0 for FC, using audited original labels |
| `replay_x` | assigned replays × hidden dimension | Fixed-coordinate eventual-terminal vectors; NaN for unavailable rows |
| `source_index` | assigned replays | Index of the original source row in `baseline_x` |
| `source_key` | assigned replays | Opaque source grouping keys used only for pairing |
| `condition` | assigned replays | `answer_changed`, `style_only`, or `wrong_changed_matched` |
| `original_valid` | assigned replays | Original CBL projection-valid mask, for the stated sensitivity check |
| `original_baseline_eligible` | baseline rows | Optional Boolean mask identifying the exact original CBL training cohort |

Every source must be FC, and duplicate source-condition rows are rejected. Baseline arrays must be complete and finite. `analyze.py` writes only aggregates; optional `--private-output` retains the fitted direction and per-replay projections for verification and must remain private. No benchmark text, answer reference, trajectory text, source identifier, or activation is distributed in this directory.

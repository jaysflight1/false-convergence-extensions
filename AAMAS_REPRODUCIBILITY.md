# AAMAS follow-up analyses

The `results/aamas_2027` directory extends the original artifact with analyses of
saved records and activations. It distinguishes manuscript evidence from additional
diagnostics; inclusion in this artifact does not imply a claim in the manuscript.
The original IAB and ICLR result files retain their original hashes.

## Included analyses

| Directory | Question | Scope |
|---|---|---|
| `operating_points` | Do the saved verifier and activation scores enrich retained answers or identify errors at fixed budgets? | Descriptive fixed-prediction analysis; all four systems, both orientations, three budgets and paired contrasts are reported. |
| `unchanged_answer` | Does the temporal increment persist when the extracted answer value is unchanged? | Post-hoc subgroup; reasoning and context are not held fixed. |
| `nonconverged` | Is correctness decodable in trajectories without an accepted verdict? | Separate nested evaluation, with round-limit and judge-parsing-failure strata; not a causal comparison with accepted trajectories. |
| `replay_anchors` | Does the assigned replay contrast persist at the critic's final token? | Fixed layer and alternative anchor; observational readout sensitivity, not an activation intervention. |
| `provenance` | What do retained records establish about rewrites and outcome counts? | Content-free reconstruction and coverage checks; missing authorship logs are not inferred. |

## Manuscript coverage

The operating-point and unchanged-answer analyses are reported in the paper and
supplement. Supplement F.3 reports the alternative critic-token replay diagnostic,
including both assigned contrasts and the exact-original-baseline sensitivity.
Supplement A.4 reports the transition-count reproduction, and Supplement F.1 reports
the saved-manifest and retained runtime-input consistency checks. The non-converged
probe results and other provenance diagnostics remain artifact-only. The
`results/aamas_2027/claim_registry.json` file records this distinction for each analysis.

`RELEASE_MANIFEST.json` binds published files to their checksums.
`PUBLICATION_TRANSFORMATIONS.json` records publication adaptations of the first two
analyses. Historical receipts refer to historical hashes; the release manifest
identifies the publication copies. Numerical estimates and uncertainty are preserved.
Restricted case-level inputs are not distributed.

## Verification without restricted data

From the repository root:

```sh
python3 -B scripts/verify_aamas_release.py
PYTHONPATH=results/aamas_2027 python3 -B -m unittest operating_points.code.test_operating_points unchanged_answer.code.test_analyze -v
```

The synthetic tests require NumPy and scikit-learn. The public verifier checks
hashes, arithmetic and published schemas; it does not establish the correctness of
unreleased benchmark labels. Additional analysis-specific tests and reproduction
commands are documented within the corresponding directories.

## Reproducing operating points with authorized inputs

```sh
python3 -B results/aamas_2027/operating_points/code/operating_points.py --inputs /path/to/restricted-inputs --output /path/to/new-output
```

The input directory contains `temporal_rows.json`, `mapping.json`, and `verifier/`.
The latter retains the historical verifier layout: `analysis/private/` contains
OOF predictions, independent verification, split definitions and five per-fold
arrays/receipts; `analysis/` contains the aggregate and run identity; `collection/`
contains the collected verifier probabilities. The loader verifies historical
hashes, exact row order, labels, fold membership and raw verifier equality.
The output directory must not contain an existing aggregate. The script copies the
published protocol and saves aggregate results plus private bootstrap arrays.
Do not publish those arrays or the restricted input directory.

## Reproducing the unchanged-answer subgroup with authorized inputs

```sh
python3 -B results/aamas_2027/unchanged_answer/code/analyze.py --inputs /path/to/restricted-inputs --output /path/to/new-output
```

Inputs are `fair_temporal_oof.npz`, `temporal_rows.json`, `graded_records.jsonl`, and
`runs/<run_id>.pkl`. The OOF array contains `y`, `groups`, `fold_ids`, `initial`, and
`terminal`; all are aligned to the historical temporal rows. The source records
are checked against the audited ledger before evaluation. Load only these trusted,
hash-verified historical pickles. No network retrieval occurs.

Use `aggregate_results_single_line.json` as the authoritative result. The technical
amendment corrects an extractor that could cross a newline after an empty ANSWER
field. It reduced the subgroup from 413 to 412 cases, before calculating the amended
subgroup metrics. The original plan and correction chronology are retained.

## Data and interpretation boundaries

No questions, reference answers, model responses, source identifiers, case-level
labels/predictions, activation arrays, credential files or private author notes are
included. Generic input schemas do not supply permission to redistribute benchmark
content. The unchanged-answer and operating-point intervals condition on saved fits;
they do not incorporate retraining or layer-selection uncertainty. New diagnostics
report mixed or null outcomes as well as positive outcomes.

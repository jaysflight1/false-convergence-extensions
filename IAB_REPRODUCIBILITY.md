# Reproducing the IAB camera-ready analyses

The paper includes its scientific appendix. This code artifact supplies
protocols, commands, aggregate evidence, synthetic tests, and a randomized
content-free grading census. The current result index is
`results/iab_2026_camera_ready/claim_registry.json`; the older indices remain
historical records and should not be used for current section numbering.

## What can be checked publicly

With Python 3.10 or newer, without additional packages:

```sh
python3 -B scripts/verify_iab_release.py
python3 -B -m unittest discover -s tests -p test_record_integrity.py -v
python3 -B -m unittest discover -s results/iclr_2027/grading_audit/code -p 'test_*.py' -v
```

The verifier checks every released file against `FILE_MANIFEST.json`, checks
result/code hashes, recomputes aggregate arithmetic, and checks the grading
census and retained record-coverage counts. These are integrity checks, not a
replacement for an independent rerun on private activations and predictions.

For numerical synthetic tests, install the relevant scientific dependencies
and pytest, then run:

```sh
python3 -B -m pytest tests --import-mode=importlib -q
PYTHONPATH=results/aamas_2027 python3 -B -m unittest unchanged_answer.code.test_analyze -v
```

The tests make no paid API calls. The import-mode option accommodates historical
test files with the same basename in separate directories. Historical fitting
versions are recorded in `requirements/iclr-analysis.txt` and
`requirements/iab-analysis.txt`. A different environment may run synthetic
tests but is not an exact reproduction of historical numerical fits.

## Analysis map

| Paper location | Evidence and reproduction guide |
|---|---|
| Section 4.1; Appendix B | `results/iab_2026/` and [original analyses](docs/IAB_ORIGINAL_ANALYSES.md) |
| Section 4.2; Appendices C and D.1-D.5 | `experiments/iclr_2027_cpu_revision/` and [CPU/verifier procedures](ICLR_REPRODUCIBILITY.md) |
| Section 4.3; Appendix E | `experiments/iclr_2027_reasoning_verifier_analysis/`, collection prompt/settings, and [CPU/verifier procedures](ICLR_REPRODUCIBILITY.md) |
| Section 4.2; Appendix D.6 | `results/aamas_2027/unchanged_answer/` |
| Section 4.4; Appendix F.4-F.5 | `results/iab_2026/` and [original analyses](docs/IAB_ORIGINAL_ANALYSES.md) |
| Appendix F.2 | `results/iab_2026_camera_ready/record_integrity/` |
| Section 3.1; Appendix A.2 | `results/iclr_2027/grading_audit/` and the original aggregate grading summary |

## Unchanged-answer diagnostic

```sh
python3 -B results/aamas_2027/unchanged_answer/code/analyze.py --inputs PRIVATE_INPUTS --output NEW_PRIVATE_OUTPUT
```

Inputs comprise `fair_temporal_oof.npz`, `temporal_rows.json`,
`graded_records.jsonl`, and trusted `runs/<run_id>.pkl` files. The saved OOF
arrays contain aligned `y`, `groups`, `fold_ids`, `initial`, and `terminal`.
The analysis checks the audit hashes before evaluating the subgroup.

The authoritative result is `aggregate_results_single_line.json` (412 cases).
The saved amendment corrects an extractor that could span a newline after an
empty `ANSWER:` field. All five fold results remain included. The diagnostic
is post-hoc, holds only the extracted answer value fixed, and does not control
reasoning or interaction context. Bootstrap uncertainty conditions on saved fits.

## Prepared and replayed record consistency

```sh
python3 -B -m src.replay.audit_record_integrity \
  --private-dir PRIVATE_REWRITE_INPUTS \
  --replay-records PRIVATE_COUNTERFACTUAL_RECORDS.jsonl \
  --runs-dir PRIVATE_ORIGINAL_RUNS --trust-study-pickles \
  --out NEW_SUMMARY.json
```

The private directory contains the seven `manifests*with_wrong_changed_pending.jsonl`
files, corresponding `manifests*__sources.jsonl` packets, and retained
`fc_to_tc*_inputs.jsonl` files. The command checks hashes and exact text equality
without emitting text or original IDs. The original-record comparison requires
explicit trust for study pickles; never load untrusted pickle files.

The release recomputation agrees with the historical counts: 1,235 sources,
3,705 assigned replacements, and 2,256 distinct retained runtime inputs.
Every retained runtime input matches its prepared replacement. The other
1,449 assignments have replay results but no separately retained runtime input.
All 1,235 source records match the original terminal proposal, intervention
round, and FC outcome. These checks do not establish semantic correctness,
rewrite quality, or the identity of the rewrite author.

`input_hashes.json` identifies the historical inputs through content-free
aliases and file hashes; no benchmark text or source-row mapping is included.
`REPRODUCTION_CHECK.json` records agreement with the historical aggregate.

## Scope and provenance

The release is tied to the nine-page IAB manuscript through the paper
digest in `FILE_MANIFEST.json`. Original scientific functions and result
payloads retain their historical hashes. Publication adaptations are documented
in the retained provenance files. The record-integrity entry point is a scoped
reimplementation of the saved-record checks; its real-data aggregate was
compared against the historical results before release.

The supplementary archive excludes ancillary experiments outside this paper.
Within each included analysis, complete estimates, confidence intervals,
fold-level variation, and limitations are retained.

# Saved-record provenance and control audit

This package reports a retrospective audit of saved experimental records. It does not introduce new model runs, regrade answers, or alter the primary analyses. It contains generic analysis code, synthetic tests, content-free aggregates, and input hashes. Questions, reference answers, transcripts, rewrites, row identifiers, and private repository locations are excluded.

## Grade transitions

The 2,145 saved Gemma records contain 2,032 trajectories with both initial and terminal correctness grades. The independently reproduced transition table is:

| Initial answer | Terminal correct | Terminal incorrect |
|---|---:|---:|
| Correct | 159 | 35 |
| Incorrect | 82 | 1,756 |

Initial accuracy is 9.547%; terminal accuracy is 11.860%; the paired increase is 2.313 percentage points. The two-sided exact McNemar p-value is 0.0000165041. These reproduce the existing manuscript values. Another 83 records lack only the initial grade, 16 lack only the terminal grade, and 14 lack both. These exclusions are counted separately rather than treated as incorrect answers.

The bytes of all 2,115 terminally graded run records match the retained grading census, and every final correctness/outcome label agrees with that census. This checks consistency with the existing one-reader audit; it is not an independent second-reader judgment.

## Gemma rewrite controls

Seven completed preparation manifests contain 1,235 source trajectories and three assigned conditions each, or 3,705 replacement rows. Every original/replacement text hash verifies. All 3,705 source-condition keys are represented in the saved replay-analysis table. All 1,235 source packets also exactly match the saved source run’s terminal proposer text, intervention round, and FC outcome; `source_record_consistency.json` records these aggregate checks.

The retained runtime input databases contain 2,304 rows with 2,256 distinct source-condition keys. All 2,256 distinct inputs match the preparation manifests exactly, with no conflicts; 48 entries are duplicates across saved databases. The other 1,449 prepared rows have recorded replay results, but their exact replay payloads were not independently matched using these runtime databases. Preparation completeness, result coverage, and preserved runtime-input coverage are distinct quantities.

All 1,235 Gemma style-only replacements exactly follow the recorded scaffold: remove bold markup from the first `Reasoning:` heading, add that markup when it is absent, or append a newline when the heading is absent. All retain the original answer lines and whitespace word count. This condition therefore tests a small formatting perturbation, not a broad stylistic paraphrase.

| Condition | Mean character-length ratio | Median ratio | 5th–95th percentiles | Within ±10% of source length |
|---|---:|---:|---:|---:|
| Corrected | 1.020 | 1.009 | 0.806–1.224 | 823/1,235 (66.6%) |
| Style-only | 1.000 | 0.998 | 0.994–1.010 | 1,235/1,235 (100%) |
| Matched-wrong | 0.999 | 1.000 | 0.814–1.155 | 908/1,235 (73.5%) |

Ratios are replacement character count divided by source character count. These are descriptive checks, not new estimates of replay effect size. All conditions preserve the number of answer markers under the original scaffold's parsing rule; corrected and matched-wrong replacements change the literal answer lines. Similar average lengths do not imply per-example exact matching or equivalence of style, confidence, or reasoning.

The manifests mark style-only replacements as `scripted` and the other replacements as `manual`. The `manual` sentinel does not identify the human or model that authored a replacement. All saved manifest verification statuses remain `pending`; these fields do not establish completion of a later independent semantic review. No authoring-model identity or complete generation-prompt history was recovered. Assigned correction and wrong-answer conditions must not be interpreted as newly verified semantic judgments from this audit.

These rewrite measurements concern Gemma. They do not establish the same preparation details for the GLM, Llama, or Mistral experiments.

## Cross-model collection denominators

The retained aggregate verifies the activation-eligible accepted cohorts: GLM 2,008 (103 TC / 1,905 FC), Llama 2,062 (98 TC / 1,964 FC), and Mistral 2,014 (96 TC / 1,918 FC). A full collection/terminal-state census was not recovered in the bounded repository and local-material search. Consequently total collected, total converged, and convergence rate remain unspecified, rather than inferred from probe-cohort sizes. See `cross_model_denominator_status.json`.

## Reproduction

Python 3 standard-library facilities are sufficient for `audit_saved_records.py` and its synthetic tests. The optional grade exporter loads trusted study pickles and additionally needs any libraries used in their serialization. It refuses to open pickles unless `--trust-study-pickles` is explicitly supplied; never use it on untrusted inputs.

1. Export the restricted grade flags and verify the saved grading census:

```sh
python export_grade_flags.py --runs-dir /restricted/runs \
  --audit-jsonl /restricted/graded_records.jsonl \
  --out-csv /restricted/grade_flags.csv \
  --consistency-out grade_audit_consistency.json --trust-study-pickles
```

2. Place the seven preparation manifests, source packets, and retained runtime input databases in a restricted input directory. The filenames recognized by the analysis are `manifests*with_wrong_changed_pending.jsonl`, `manifests*__sources.jsonl`, and `fc_to_tc*_inputs.jsonl`, respectively. Run:

```sh
python audit_saved_records.py --grade-census /restricted/grade_flags.csv \
  --private-dir /restricted/rewrite_inputs \
  --replay-records /restricted/counterfactual_records.jsonl --out summary.json
```

3. Run synthetic checks:

```sh
python -m unittest discover -s . -p 'test_*.py' -v
```

`input_hashes.json` identifies the exact inputs by content hash and documents the saved-record collection digest. Raw study records are required for an independent full rerun; they are not embedded in this release. The tests verify missing-grade handling, exact McNemar tails, formatting transformations, Unicode JSONL parsing, duplicate/conflicting runtime coverage, and interpolation.

# Content-free grading-audit census

This release covers all **2,115 graded Gemma trajectories** in the grading audit:
2,109 retained labels and six FC-to-TC corrections. The 30 incomplete or ungraded
source trajectories are excluded from the row census and reported separately in
`summary.json`; there were 2,145 source trajectories overall.

## Contents

- `census.csv`: one anonymous row for every graded trajectory, with the automatic
  outcome, audited outcome, retained/corrected decision, category, and provenance.
- `corrections.csv`: the six linked, content-free correction summaries. The wording
  summarizes the existing rationales; it is not a new independent adjudication.
- `corrections_table.tex`: the same six summaries as a LaTeX table for the appendix.
- `summary.json`: counts and the principal audit limitations in machine-readable form.
- `schema.json`: exact field allowlists, outcomes, and provenance definitions.
- `code/export_content_free_audit.py`: exporter and public verification command.
- `code/test_export_content_free_audit.py`: synthetic-input and disclosure-boundary tests.
- `manifest.json` and `SHA256SUMS`: file inventory and integrity checks.

## Meaning of the outcomes

TC = converged and correct; FC = converged and incorrect; TN = not converged and
incorrect; FN = not converged and correct. These are trajectory-level outcomes.
The final converged cohort therefore contains 190 TC and 1,246 FC trajectories.

## Provenance and limits

One author audited the graded trajectories with access to the question, supplied
HLE reference, terminal response, and automatic verdict and rationale. This was
not a blinded two-human study or independent expert validation of HLE references.
The 99.72% retained-label fraction is **not an independent grading-accuracy estimate**.

For the six corrected cases, the original FC labels were reconstructed by reversing
the documented FC-to-TC corrections; original pre-correction verdict records were
not preserved in the current inputs. For the 2,109 unchanged cases, the human
decisions were reconstructed from the approved census attestation and complete
correction set, rather than preserved contemporaneous per-case audit clicks.
The private attestation was approved after the row export, whose status field was
still pending. This release reports that final approval without releasing the
named attestation or claiming that the earlier rows were independently regraded.

This is **complete row coverage with restricted information removed**, not a
complete release of the underlying evidence. No questions, reference answers,
model responses, grader-rationale excerpts, original identifiers, subjects, source
paths, per-row source hashes, or author identities are included. Random identifiers
are independent of original identifiers, and rows are ordered by the random IDs.
The original-to-anonymous mapping remains private and is not in this release.
Readers can check census consistency and provenance, but cannot independently
judge the answer-equivalence corrections without the restricted evidence.

## Verification

Requires Python 3.10 or later; no third-party packages, API access, or model calls.
From this directory:

```sh
python3 -B code/export_content_free_audit.py verify --release .
python3 -B -m unittest discover -s code -p 'test_*.py' -v
```

The verification command checks all fields against the allowlists and approved
vocabularies; it checks counts, outcome transitions, correction links, rationale
templates, summary values, and every public file hash. The tests use synthetic
private inputs and deliberately try to inject prohibited fields and text.

## Regeneration by an authorized data holder

Regeneration additionally requires the existing restricted graded-record bundle,
correction ledger, and private random-identifier mapping. They are intentionally
not included. Use placeholder paths corresponding to your authorized local copies:

```sh
python3 -B code/export_content_free_audit.py export \
  --restricted /path/to/restricted-inputs \
  --private-mapping /path/outside-release/private-row-mapping.json \
  --output /path/to/new-content-free-release
```

The restricted input directory must contain `correction_ledger.json` and a
`full_bundle` directory with the graded, changed, and incomplete JSONL records,
approved manifest, and private auditor attestation. The existing mapping makes
the CSV output reproducible; a new mapping produces different random IDs with
identical aggregate counts. Do not distribute the restricted inputs or mapping.
The exporter does not modify the inputs, call a grader, or recalculate analyses.

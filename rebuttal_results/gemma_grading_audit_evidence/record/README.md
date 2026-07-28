# Gemma grading-audit record

This directory documents the human audit of the terminal correctness labels
used for the Gemma analysis. It records the procedure and aggregate results in
human- and machine-readable forms.

The audit covered all 2,115 graded final trajectories for
`google/gemma-4-31B-it`. One human reviewed the question, HLE reference answer,
terminal proposer response, and GPT-4o verdict and rationale. Six labels were
corrected, all from false convergence (FC) to true convergence (TC); no cases
remained unresolved.

The human audit was performed on 2026-05-05. The regenerated census record was
later approved by the human auditor on 2026-07-28 with the aim of producing
more substantial documentation for the grading audit. The
evidence-regeneration and approval dates are provenance dates, not the date on
which the human audit was performed.

## Files

- `AUDITOR_RECORD.md`: procedure, coverage, aggregate outcome, limitations,
  provenance, and recorded auditor approval.
- `AUDIT_SUMMARY.md`: aggregate grading and sensitivity tables.
- `audit_record.json`: machine-readable version of the audit record.

The complete row-level ledger is restricted and is not stored in Git. It
contains HLE questions, reference answers, terminal responses, grader
rationales, row-level labels, and the six correction records. Its filenames and
SHA-256 hashes are recorded in
[`../results/restricted_bundle_manifest.json`](../results/restricted_bundle_manifest.json).

No grading API was called during evidence regeneration, and no model response
or answer text was modified.

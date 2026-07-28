# Gemma grading-audit evidence

This add-only package contains code and aggregate metadata for regenerating the
complete Gemma grading-audit evidence ledger. It contains no HLE questions,
gold answers, model responses, grader rationales, correction identifiers, or
row-level grades.

The complete ledger is deliberately stored outside Git because HLE content and
row-level grading artifacts are restricted.

## Outputs

The exporter produces two outputs:

- a restricted bundle containing the complete 2,115-row audit ledger, the 30
  incomplete/ungraded records, the six detailed correction cases, provenance,
  attestation, and checksums;
- a push-safe directory containing aggregate audit statistics and hashes of
  the restricted artifacts.

The checked-in `results/source_integrity.json` records the separate raw-blob
comparison against the source commit. This is necessary because the source
repository's LFS attributes classify some raw pickle blobs as modified even
when their no-filter Git object hashes exactly match the commit tree.

No grading API is called. The source pickles are read without modification.
For the six corrections, the original FC labels are explicitly reconstructed
by reversing the documented FC-to-TC changes.

## Command

```bash
python analysis_code/export_grading_audit_evidence.py \
  --runs-dir /path/to/hle-mech-interp/data/baseline/runs \
  --corrections-ledger /restricted/path/correction_ledger.json \
  --legacy-audit /path/to/hle-mech-interp/analysis/grading/grading_audit.jsonl \
  --restricted-output /restricted/artifact/root/gemma_grading_audit \
  --safe-output /temporary/safe-output \
  --source-repo /path/to/hle-mech-interp
```

Verification:

```bash
python analysis_code/verify_grading_audit_evidence.py \
  --restricted-dir /restricted/artifact/root/gemma_grading_audit \
  --safe-dir /temporary/safe-output
```

Tests:

```bash
python -m unittest discover -s tests -v
```

The generated `AUDITOR_ATTESTATION.md` begins in `PENDING` state. The bundle
must not be described as fully attested until the human auditor approves it.

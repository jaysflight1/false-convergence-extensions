# Gemma grading-audit summary

## Audit results

| Label view | TC | FC | TN | FN | Total |
|---|---:|---:|---:|---:|---:|
| Automatic, reconstructed | 184 | 1,252 | 624 | 55 | 2,115 |
| Human-audited, used in the paper | 190 | 1,246 | 624 | 55 | 2,115 |

| Automatic stratum | Audited | Agreed | Corrected | Agreement | Correction rate |
|---|---:|---:|---:|---:|---:|
| TC | 184 | 184 | 0 | 100% | 0% |
| FC | 1,252 | 1,246 | 6 | 99.52% | 0.48% |
| TN | 624 | 624 | 0 | 100% | 0% |
| FN | 55 | 55 | 0 | 100% | 0% |
| **Overall** | **2,115** | **2,109** | **6** | **99.72%** | **0.28%** |

All six corrections were FC→TC. Four concerned answer-equivalence forms and
two concerned intended-precision rounding. No case remained unresolved.

## Probe sensitivity

The submitted fixed evaluation was rerun under three label views: reconstructed
automatic labels, audited labels, and exclusion of the six corrected cases.
The seed, grouped split, activation eligibility, probe locations,
regularization, and classifier were held fixed.

| Readout | Label view | Test TC/FC | Balanced accuracy | AUROC |
|---|---|---:|---:|---:|
| Proposer L32 | Automatic | 52/379 | 0.613 | 0.740 |
| Proposer L32 | Audited | 56/375 | 0.619 | 0.736 |
| Proposer L32 | Exclude six | 52/375 | 0.614 | 0.742 |
| CBL/L47 | Automatic | 58/372 | 0.556 | 0.620 |
| CBL/L47 | Audited | 61/369 | 0.565 | 0.604 |
| CBL/L47 | Exclude six | 58/369 | 0.555 | 0.619 |

Relative to the audited labels, the maximum absolute fixed-split metric change
was 0.006 for Proposer L32 and 0.016 for CBL/L47. Neither reversing nor
excluding the six corrections reverses the fixed-cell result.

Full aggregate methods and nested-selection results are in
[`../../gemma_grading_audit_sensitivity/results/METHODS_AND_RESULTS.md`](../../gemma_grading_audit_sensitivity/results/METHODS_AND_RESULTS.md).

## Release boundary

The row-level ledger and detailed correction records are restricted because
they contain HLE questions, reference answers, model responses, grader
rationales, and grades. The public package records their cryptographic hashes
but does not contain or identify individual HLE cases.

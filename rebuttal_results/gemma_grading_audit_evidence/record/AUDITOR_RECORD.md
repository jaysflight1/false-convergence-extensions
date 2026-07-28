# Auditor record: Gemma terminal-label audit

## Status

**Approved**

The quantitative record below has been checked against the regenerated
evidence bundle and approved by the human auditor. The original audit was
performed on 2026-05-05, and the regenerated census record was subsequently
created on 2026-07-28.

## Audit scope and procedure

| Field | Record |
|---|---|
| Model | `google/gemma-4-31B-it` |
| Audited unit | Final terminal trajectory with a four-way outcome label |
| Coverage | 2,115/2,115 graded final trajectories (census) |
| Outside the graded census | 30 incomplete or ungraded records |
| Human auditors | One |
| Materials viewed | Question, HLE reference answer, terminal proposer response, and GPT-4o verdict/rationale |
| Human decision | Agree with the automatic grade, or correct the final correctness label |
| Unresolved cases | 0 |
| Human-human agreement | Unavailable because there was one human auditor |
| Original audit date | 2026-05-05 |
| Evidence regeneration | 2026-07-28 |
| Auditor approval | Jaylan Roy; 2026-07-28 12:34 UTC |

## Recorded outcome

| Quantity | Result |
|---|---:|
| Human–grader agreement | 2,109/2,115 (99.72%) |
| Corrections | 6/2,115 (0.28%) |
| Transition direction | 6 FC→TC; no other transition |
| Correction rate among automatic FC | 6/1,252 (0.48%) |
| Automatic composition | 184 TC / 1,252 FC / 624 TN / 55 FN |
| Audited composition | 190 TC / 1,246 FC / 624 TN / 55 FN |
| Correction categories | Four answer-equivalence; two intended-precision rounding |

The human audit checked whether terminal answers should be treated as
equivalent to the supplied HLE reference answer. It was not an independent
expert re-solution of all HLE questions or a validation of every HLE reference
answer.

## Provenance

The paper analyses use the audited labels. The current trajectory files
preserve those final labels but not the original FC verdict fields for the six
corrections. The automatic-label composition was therefore reconstructed by
reversing the six documented FC→TC changes.

The regenerated 2,115-row ledger combines the current trajectory records, the
complete documented correction set, and the asserted census outcome. For the
2,109 unchanged cases, the row-level human decision is reconstructed from the
census statement that all graded cases were reviewed and only the documented
six changed; it is not a preserved sequence of contemporaneous audit clicks.

The restricted ledger is stored outside Git. The public repository contains
only aggregate results, regeneration code, verification code, and hashes of
the restricted files.

## Auditor attestation

Jaylan Roy confirmed that:

1. I reviewed all 2,115 graded final Gemma trajectories using the materials
   listed above.
2. Exactly six labels were corrected, all from FC to TC.
3. No other labels changed and no cases remained unresolved.

The approval was recorded as “Approved” at 2026-07-28 12:34 UTC.

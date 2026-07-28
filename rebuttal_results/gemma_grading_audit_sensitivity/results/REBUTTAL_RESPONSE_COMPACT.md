# Compact rebuttal response: grading audit

We used the GPT-4o equivalence grader disclosed in the paper, following the
original HLE evaluation setup. One human then audited every graded Gemma
terminal trajectory; the paper already uses the corrected labels.

| Audit item | Result |
|---|---|
| Coverage/procedure | **2,115/2,115 graded final trajectories (100%; census)**. The auditor saw the question, HLE reference, terminal response, and grader verdict/rationale. |
| Automatic composition | **184 TC / 1,252 FC / 624 TN / 55 FN**. |
| Agreement/corrections | **2,109/2,115 = 99.72%** agreement; **6/2,115 = 0.28%** corrected, all FC-to-TC; 0 unresolved. |
| By automatic stratum | TC 184/184, TN 624/624, and FN 55/55 agreed (100%); FC 1,246/1,252 agreed (99.52%) and **6/1,252 = 0.48%** were corrected. |
| Final composition/error types | **190 TC / 1,246 FC / 624 TN / 55 FN**; four answer-equivalence and two intended-precision rounding corrections. |
| IAA/scope | One human, so human-human IAA is unavailable. This audited equivalence to supplied HLE references, not independent expert validation of every gold answer. |

Automatic counts are reconstructed by reversing the six documented changes
because current files preserve final labels. Probe entries are test TC/FC and
balanced accuracy/AUROC on the unchanged submitted locked splits.

| Readout | Labels | Test TC/FC | Bal./AUROC |
|---|---|---:|---:|
| Proposer L32 | Automatic | 52/379 | 0.613/0.740 |
| Proposer L32 | Corrected/paper | 56/375 | 0.619/0.736 |
| Proposer L32 | Exclude six | 52/375 | 0.614/0.742 |
| CBL/L47 | Automatic | 58/372 | 0.556/0.620 |
| CBL/L47 | Corrected/paper | 61/369 | 0.565/0.604 |
| CBL/L47 | Exclude six | 58/369 | 0.555/0.619 |

The largest fixed-split change was 0.006 for Proposer L32 and 0.016 for CBL/L47;
neither relabeling nor exclusion reverses the result.

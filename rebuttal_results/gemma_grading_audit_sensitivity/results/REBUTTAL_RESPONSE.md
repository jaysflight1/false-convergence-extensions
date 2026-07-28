# Rebuttal response: grading audit

Thank you; the submission omitted these audit quantities. We used the
GPT-4o equivalence grader disclosed in the paper, following the original HLE
evaluation setup, and one human subsequently audited every graded Gemma
terminal trajectory. The paper's reported analyses already use the corrected
labels.

| Audit quantity | Quantitative result |
|---|---|
| Coverage and selection rule | **2,115/2,115 graded final trajectories (100%)**; a census, not a sample. The collection contained 2,145 records; 30 ungraded/incomplete records were outside the four-way partition. |
| Auditor access | One human saw the question, HLE reference answer, terminal proposer response, and GPT-4o verdict/rationale. |
| Automatic-label composition | **184 TC / 1,252 FC / 624 TN / 55 FN**. |
| Overall human-grader agreement | **2,109/2,115 = 99.72%**. |
| Corrections and unresolved cases | **6 corrections, all FC-to-TC; 0 unresolved; no other transition type**. |
| Overall correction rate | **6/2,115 = 0.28%**. |
| Agreement/correction by automatic stratum | TC: 184/184 agreement (100%; 0 corrected); FC: 1,246/1,252 agreement (**99.52%**), 6/1,252 corrected (**0.48%**); TN: 624/624 agreement (100%; 0 corrected); FN: 55/55 agreement (100%; 0 corrected). |
| Audited composition used in the paper | **190 TC / 1,246 FC / 624 TN / 55 FN**. The six corrections constitute 6/190 = **3.16%** of final TC. |
| Error composition | Four answer-equivalence cases (units, interval notation, equivalent radicals/algebraic notation) and two intended-precision rounding cases. |
| Inter-annotator agreement | One human auditor; human-human IAA is therefore unavailable. |
| Audit scope limitation | This checked grading equivalence to the supplied HLE reference; it was not an independent expert re-solution of every HLE question or validation of every gold answer. |

The automatic-label counts are reconstructed by reversing exactly the six
documented FC-to-TC adjudications because the current baseline files preserve
the final labels, not the original FC verdict fields.

Probe metrics below are balanced accuracy and AUROC on the submitted locked
70/30 grouped splits (seed 42, class-balanced logistic regression, C=0.01).
Split membership, activations, layers, and hyperparameters are identical across
conditions.

| Readout | Label treatment | Train TC/FC | Test TC/FC | Bal. acc. | AUROC | Delta Bal./AUROC vs. paper |
|---|---|---:|---:|---:|---:|---:|
| Proposer L32 | Original automatic | 132/873 | 52/379 | 0.613 | 0.740 | -0.006/+0.004 |
| Proposer L32 | Corrected (paper) | 134/871 | 56/375 | 0.619 | 0.736 | +0.000/+0.000 |
| Proposer L32 | Exclude six | 132/871 | 52/375 | 0.614 | 0.742 | -0.005/+0.006 |
| CBL/L47 | Original automatic | 126/879 | 58/372 | 0.556 | 0.620 | -0.009/+0.016 |
| CBL/L47 | Corrected (paper) | 129/876 | 61/369 | 0.565 | 0.604 | +0.000/+0.000 |
| CBL/L47 | Exclude six | 126/876 | 58/369 | 0.555 | 0.619 | -0.010/+0.015 |

Neither alternative reverses the result. Relative to the corrected paper
labels, the largest fixed-split change is 0.006 for Proposer L32 and 0.016 for
CBL/L47; AUROC is slightly higher under both conservative alternatives, while
balanced accuracy is lower by at most 0.010. Fitted-direction cosines remain
0.990 and 0.992 for Proposer L32 and 0.978 and 0.980 for CBL/L47. We
therefore view the label corrections as quantitatively
important to document but not load-bearing for the fixed-cell conclusions.

Nested-selection sensitivity is retained in the supporting artifact rather
than the main response because the reviewer asked for probe performance under
label correction/exclusion, which the locked-cell table directly answers.
Replication-model rows will be added only after their full audits complete.

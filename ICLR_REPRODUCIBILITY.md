# Reproducing the ICLR additions

## Environment and public tests

The recorded CPU and verifier fitting environment was Python 3.13.1, NumPy 2.5.2,
SciPy 1.18.1, scikit-learn 1.9.0, joblib 1.5.3, and threadpoolctl 3.6.0.
`requirements/iclr-analysis.txt` pins these versions and the process monitor.
Use an isolated environment; the older collection and IAB analysis environments
remain separately specified. Run commands from the repository root, with that
root on the Python import path. No editable package installation is needed.

```sh
python -m unittest discover -s tests/iclr_cpu -v
python -m unittest discover -s tests/iclr_reasoning_collector -v
python -m unittest discover -s tests/iclr_reasoning_analysis -v
python -m unittest discover -s tests/iclr_release -v
python -B scripts/verify_iclr_release.py
```

Run each discovery in a separate process because historical test module names
repeat between suites. Tests cover partition leakage, fitting-only normalization,
independent rank AUROC and refits, collection accounting, retry conditions,
incomplete-cohort rejection, amendment provenance, and disclosure boundaries.
They use synthetic inputs. They make no API calls and do not reproduce full
benchmark evaluation. Historical private-data verification receipts are retained
separately from the new packaging-test receipt.

## Reference-blind reasoning verifier

- `experiments/iclr_2027_reasoning_verifier/PROMPT.txt`: exact fixed prompt.
- `FROZEN_PROTOCOL.json` in that directory: a publication copy of the scientific
  collection protocol. Non-scientific billing metadata and operational instructions
  are omitted. Original hashes are retained in
  `results/iclr_2027/RELEASE_PROVENANCE.json`.
- `COMPLETION_AMENDMENT_V2.json`: the documented additional output-limit tier.
- `COLLECTION_INTEGRITY_AUDIT.json`: historical aggregate integrity receipt.
- `src/iclr_reasoning_collector/`: original collector, amendment wrapper and
  independent collection checker, unchanged byte for byte.
- `experiments/iclr_2027_reasoning_verifier_analysis/`: frozen analysis,
  technical amendment, all aggregate results and independent verification.
- `src/iclr_reasoning_analysis/`: original nested fitting and independent refits;
  the report formatter is adapted for publication.

`results/iclr_2027/PUBLICATION_TRANSFORMATIONS.json` records the original and
publication hashes, exact changed JSON fields, and checksums of the unchanged
fields and numerical values. The historical verification receipt remains unchanged
and refers to the original aggregate hash. The published aggregate differs only in
operational text embedded in its protocol; all scientific results are unchanged.

The fixed verifier receives the question and full terminal proposer response,
without references, labels, interaction history, or grader notes. It uses
`gpt-6-sol`, medium reasoning, no tools, disabled truncation, and `store=false`.
The initial/retry ceilings are 4096/8192 tokens. After 890 complete research scores,
before inspection of verifier performance, a technical amendment allowed one
32,768-token attempt only after both smaller limits were exhausted. One case needed
that tier. All 1,436 cases have valid scores. The historical ledger contains 1,453
attempts including two synthetic checks, with a conservative usage estimate
of 14.3423775 USD; this is not an invoice or a future cost guarantee.

The primary comparison is verifier-plus-terminal versus a matched verifier-only
logistic stack. Terminal features for meta-training are generated with nested
cross-fitting and layer selection confined to the relevant fitting partition.
All five planned contrasts remain in the aggregate, including the comparison
where the raw verifier exceeds the terminal-only probe. The cohort had already
been inspected in earlier analyses: this is a fixed new control on existing data,
not an independent preregistered replication.

### Offline rerun by an authorized data holder

The release provides a new offline entrypoint using unchanged fitting/metric
functions. This is distinct from the original historical frozen-run CLI:

```sh
python -m scripts.reproduce_verifier \
  --input-manifest PRIVATE_INPUTS.json \
  --output NEW_PRIVATE_RUN
```

The private JSON manifest must contain these six path fields:

```json
{
  "cpu_private": "PRIVATE_CPU_ARCHIVE/private",
  "cpu_run_manifest": "PRIVATE_CPU_ARCHIVE/run_manifest.json",
  "terminal_arrays": "PRIVATE_TERMINAL_ARRAY_DIRECTORY",
  "collection": "PRIVATE_COMPLETED_VERIFIER_COLLECTION",
  "mapping": "PRIVATE_EXPORT/mapping.json",
  "approved_inputs": "PRIVATE_EXPORT/inputs.jsonl"
}
```

`cpu_private` must contain `temporal_rows.json`,
`activation_receipts.json`, `fair_temporal_oof.npz`, the complete 60-layer
`selection_terminal_outer.json`, and the twenty corresponding
`selection_stack_outer{f}_inner{i}_terminal.json` caches. Rows contain run ID,
question ID, binary TC label, final round, and terminal-array relative path.
Activation files have shape (60,5376), float16; filenames correspond to each row's
terminal basename. Collection files comprise the manifest and score NPZ.
The exporter mapping binds transport IDs to the original run order.

The entrypoint checks cohort and fold identities, numerical environment, selection
cache signatures, activation hashes/shapes, collection input/score hashes, and the
terminal-only reproduction. It creates a new directory and never overwrites the
historical run. Individual scores written below `private/` stay restricted.
It hashes the approved input bundle to validate identity but never parses its text
or contacts an API.

The original `evaluation.py`, `verify.py`, collector and amendment CLI entrypoints
are preserved for provenance inspection and exact historical-workspace use. They
require the original private freeze chain and workspace layout. Their guards must
not be bypassed to accommodate redacted public files: the public protocol hash
intentionally differs after removal of non-scientific metadata, and shared helper modules are
excerpted in this release. Use the offline reproduction entrypoint for a fresh
release-based rerun. Generating new verifier responses additionally requires
independent benchmark-access authorization, an OpenAI SDK/API credential and paid
requests; it was not done while preparing this release.

## Five CPU controls

`src/iclr_cpu/` retains the original scientific functions. Only private network
recovery is removed and archived helper/summary paths are relocated. Shared
helpers under `src/iclr_semantic/` retain their historical import namespace but
contain no semantic embedding experiment or results.

The CPU scripts expect `local_analysis/iclr_2027_cpu_20260915/private/` and
`source/` under the repository root, populated from an authorized private archive.
Preparation checks the original cohort against the corrected audit, source
checksums and historical folds. `prepare.py` additionally requires the original
`source-tree.txt` and audited grading bundle at its documented private path.
All private workspaces are ignored by Git.

```sh
python -m src.iclr_cpu.prepare
python -m src.iclr_cpu.temporal validate
python -m src.iclr_cpu.temporal reproduce
python -m src.iclr_cpu.temporal fair
python -m src.iclr_cpu.temporal stack
python -m src.iclr_cpu.lexical
python -m src.iclr_cpu.temporal auc_sensitivity
python -m src.iclr_cpu.runtime_diagnostic
python -m src.iclr_cpu.verify
```

Use a disposable authorized-data checkout: these historical CPU commands write
aggregate outputs under `experiments/iclr_2027_cpu_revision/`. Preserve the shipped
summaries before rerunning. `reproduce` is a gate against the original temporal
analysis; `fair` separately selects the initial and terminal layers; `stack`
excludes each meta-validation fold from layer selection; `lexical` fits text
features inside training folds. AUROC-selection sensitivity and within-runtime
ranking are explicitly follow-up analyses. The latter reuses fixed predictions
without refitting. Confidence intervals condition on fixed fitted models and folds.

## Grading audit and original results

See `results/iclr_2027/grading_audit/README.md` for field meanings, reconstruction
limits and verification. The retained-label fraction is not independent grading
accuracy. One author performed the audit; this is not a second-human agreement study.
Original analyses are documented in `IAB_REPRODUCIBILITY.md`; their aggregate
summaries are retained unchanged. The ICLR copy of one historical report uses a
neutral heading, and its real-label report template no longer implies that a
separate permutation test was run. The ICLR registry links both old and new results.

## Verification scope

Public checking validates released hashes, census consistency and aggregate
arithmetic. Historical receipts report independent checks against restricted
predictions, including all 25 terminal and 10 meta-model refits for the verifier.
Synthetic tests validate implementation behavior without revealing data.
Neither public hashes nor tests replace independent evaluation on new data.

# False Convergence: IAB 2026 camera-ready artifact

Analysis code, protocols, aggregate results, and a content-free grading census
for *False Convergence: Representation-Level Signals of Incorrect Consensus in
Multi-Agent LLM Systems*.

Start with [IAB_REPRODUCIBILITY.md](IAB_REPRODUCIBILITY.md).
The [current result index](results/iab_2026_camera_ready/claim_registry.json)
maps the paper's analyses to code, result files, commands, and checksums.

## Included evidence

- Original nested Gemma readouts, temporal comparison, replay contrasts, and
  cross-model readouts and reopening results.
- Independent initial/terminal layer selection, fully cross-fitted score
  combination, TF-IDF controls, AUROC-selection sensitivity, and ranking
  within recorded software configurations.
- Reference-blind reasoning verifier: collection prompt and settings,
  completion amendment, nested evaluation, all five planned contrasts, and
  independent verification receipts.
- Unchanged-final-answer diagnostic, including all five folds and its
  post-hoc status and context limitation.
- Prepared-manifest, retained runtime-input, and original-record consistency
  checks, including missing runtime-file coverage.
- Randomized, content-free census of 2,115 graded trajectories and six
  correction summaries. This was a one-author audit, not independent
  second-reader agreement.

The artifact covers the analyses in the camera-ready paper. Aggregate results
are preserved with their uncertainty and limitations. Historical `iclr_2027`
and `aamas_2027` directory names identify the original analysis workspaces;
they do not imply publication at those venues.

## Verify without private data or API calls

```sh
python3 -B scripts/verify_iab_release.py
```

This standard-library check validates the file inventory and checksums, result
index, aggregate arithmetic, grading-census consistency, and recorded source
coverage. It does not independently reproduce fits or adjudicate HLE answers.
See the reproduction guide for synthetic tests and authorized-data commands.

## Data boundary

The release contains no HLE questions, reference answers, model responses,
original source identifiers, case-level model predictions, activation arrays,
API credentials or identifying audit records.
Random census IDs have no released mapping to benchmark items.

Recomputing fitted results requires authorized access to restricted inputs.
No raw data is downloaded by the public checks. Historical verifier collection
code can make paid requests only when explicitly run with separately supplied
credentials and authorized inputs; it is not invoked by the checks or tests.

The collection utilities include a separate Qwen configuration. This is an
example configuration, not a model evaluated in the reported results. See
[the collection guide](docs/README_IAB_AND_COLLECTION.md).

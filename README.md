# False Convergence — ICLR 2027 review artifact

This artifact contains analysis code, fixed protocols, aggregate results, and a
content-free grading census for the accompanying paper. Start with
[ICLR_REPRODUCIBILITY.md](ICLR_REPRODUCIBILITY.md) for the new experiments and
[IAB_REPRODUCIBILITY.md](IAB_REPRODUCIBILITY.md) for the original analyses.

## What is included

- Reference-blind reasoning-verifier collection, completion amendment, nested
  evaluation, independent numerical checks, and all five planned contrasts.
- Five CPU controls: independently selected initial/terminal layers, fully nested
  stacking, lexical controls, AUROC-selection sensitivity, and within-runtime ranking.
- Original joint-location probes, temporal comparison, assigned replay contrasts,
  and cross-model probes and behavioral replay.
- The complete randomized, content-free 2,115-row grading census and six correction
  summaries. These support coverage and consistency checks, not independent answer adjudication.

[The ICLR claim index](results/iclr_2027/claim_registry.json) maps results to code,
commands, and hashes. [Release provenance](results/iclr_2027/RELEASE_PROVENANCE.json)
distinguishes unchanged experiment code from packaging and privacy adaptations.

## Quick verification

From this directory, with Python 3.10 or newer:

```sh
python3 -B scripts/verify_iclr_release.py
python3 -B -m unittest discover -s results/iclr_2027/grading_audit/code -p 'test_*.py' -v
```

These commands use only released, content-free files and the standard library.
For synthetic numerical tests, use Python 3.13.1 and
`requirements/iclr-analysis.txt`, then follow the ICLR reproduction guide.
No quick-check command calls a model, contacts an API, or requires credentials.

## Data boundary

HLE questions, references, model responses, source identifiers, source-linked
labels, individual predictions, raw provider responses, and activation arrays are
not distributed. Random census IDs cannot be mapped to benchmark items from this
release. The named audit attestation and private mapping are also excluded.
Recomputing fitted results requires independently authorized access to the private
inputs; aggregate files and synthetic tests alone cannot reproduce those fits.

The original collection infrastructure remains available. Its older instructions
are preserved in [the legacy guide](docs/README_IAB_AND_COLLECTION.md). Its Qwen
replication setup is separate from the Gemma/GLM/Llama/Mistral results in this paper.

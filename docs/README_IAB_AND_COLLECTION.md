# False Convergence: IAB 2026 review artifact

Historical guide: this document describes the original IAB artifact and separate
Qwen collection infrastructure. For the current release, see
[the ICLR guide](../ICLR_REPRODUCIBILITY.md). The ICLR release additionally includes
a randomized, content-free grading census. It contains no source-linked questions,
answers, grades, or predictions. Statements below about the IAB artifact refer to
that historical release.

This branch contains the reviewer-facing analysis code and aggregate evidence
for *False Convergence: Representation-Level Signals of Incorrect Consensus in
Multi-Agent LLM Systems*. The main entry points are:

- `src/probing/fully_nested_probe_selection.py` for the five-outer/four-inner
  search over 300 Gemma role--anchor--layer locations;
- `src/grading/build_grading_audit_artifact.py` for the aggregate-safe human
  grading-audit census and correction-transition record;
- `src/probing/fully_nested_round0_terminal.py` for the selection-aware
  round-0 versus terminal proposer comparison;
- `src/replay/paired_assigned_projection_contrasts.py` for the
  outcome-unconditioned within-source replay contrasts;
- `src/probing/probe_hle.py` and `scripts/sanitize_cross_model_probes.py` for
  layer-nested GLM, Llama, and Mistral terminal readouts;
- `src/replay/summarize_cross_model_behavior.py` for paired, source-level GLM,
  Llama, and Mistral behavioral replay contrasts;
- `results/iab_2026/` for reviewer-safe aggregate summaries; and
- `IAB_REPRODUCIBILITY.md` for exact commands and the public/private artifact
  boundary.

The public artifact intentionally excludes HLE questions, reference answers,
transcripts, row-level grades and predictions, activations, run identifiers,
and absolute paths. Those restricted inputs are required for an end-to-end
rerun but are not necessary to inspect the split logic, tests, fold-level
aggregates, or figure inputs.

This repository contains no HLE questions, gold answers, transcripts,
row-level grades or predictions, activations, or run identifiers. The checked-in
IAB result files are aggregate-only summaries. The claim registry links each
paper claim to its result file and analysis-code digest.

## Separate Qwen replication infrastructure

The remainder of this repository contains infrastructure for a planned
`Qwen/Qwen3-32B` replication in BF16 non-thinking mode. That collection is not
evidence for the IAB paper and is kept separate from `results/iab_2026/`.

## Scientific configuration

The confirmatory run is locked to:

- Qwen3-32B as proposer, critic, and judge.
- `enable_thinking=False` in every official Qwen chat-template call.
- BF16, no quantization, no remote model code.
- Greedy decoding and the original five-round prompts/protocol.
- Protocol-locked `rstrip_ascii_horizontal_v1` output normalization.
- `transformers==5.6.2`, matching the paired Gemma baseline toolchain.
- The exact 2,150-item text-only HLE manifest, verified against the private
  corrected Gemma collection.
- 25 items per shard, yielding 86 collision-free Slurm array jobs.

See `UPSTREAM_PROVENANCE.md` for the imported source snapshot.

## 1. Install and configure

Use Python 3.11. The primary cluster environment should be built from the
Dockerfile or `Apptainer.def`. A virtual environment is acceptable for smoke
tests only until its full version fingerprint matches the locked toolchain.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/analysis.txt
python -m pip install --no-deps -e .
```

Provide secrets through the shell or cluster secret store, never through a
committed file:

```bash
export HF_TOKEN=...
export HF_HOME=/shared/huggingface-cache
export RUN_ROOT=/shared/false-convergence-artifacts
```

`OPENAI_API_KEY` is not needed for model collection. Supply it only later,
through the cluster secret store, when running the external grading stage.

`RUN_ROOT` must be restricted shared storage outside this Git repository with
at least 250 GiB free. Pre-download Qwen into the shared `HF_HOME` from a node
with network access so compute nodes do not download it independently.

For Apptainer, build once on the cluster and freeze its digest:

```bash
apptainer build qwen3-fc.sif Apptainer.def
export FC_CONTAINER=/shared/containers/qwen3-fc.sif
export FC_CONTAINER_SHA256=$(sha256sum "$FC_CONTAINER" | awk '{print $1}')
```

Record the resulting digest with the experiment materials and keep the SIF
read-only for the pilot and full collection.

## 2. Resolve immutable assets and build the paired manifest

```bash
make resolve
make manifest BASELINE_RUNS_DIR=/restricted/corrected-gemma/runs
make plan
```

`resolve` writes `experiment.lock.json` with immutable Hugging Face revisions.
`manifest` downloads that exact HLE revision, checks every available Gemma
baseline question hash, writes the restricted manifest under
`manifests/private/`, and writes a content-free hash manifest under
`manifests/`. The full run refuses manifest or revision drift.

If the corrected private Gemma records cannot be supplied, stop after smoke
testing. Do not silently substitute a current HLE snapshot.

## 3. Preflight and pilot

```bash
make test

# Print the exact scheduler command for review.
make pilot PROFILE=1xh200 PARTITION=<partition> ACCOUNT=<account>

# Submit the pilot. It runs GPU preflight on its allocated node first.
make submit-pilot PROFILE=1xh200 PARTITION=<partition> ACCOUNT=<account>

# After the job finishes, produce the content-free pilot acceptance report.
make pilot-audit
```

Use `PROFILE=2x80gb` when an H200 is unavailable. That profile is one process
controlling two 80GB GPUs; do not use one process per GPU. `make preflight`
remains available for an interactive GPU allocation, but submission performs
the authoritative preflight on the pilot's actual worker.

The pilot runs 20 items with full activation capture. Before scaling, verify:

- No `<think>` or `</think>` output.
- At least 98% format compliance for each role.
- All expected arrays have shape `[64, 5120]`.
- No unexplained OOM, EOS, repetition, or token-limit failures.
- Resume succeeds after an interrupted pilot.
- Measured storage and GPU-hour projections fit the allocation.

`make pilot-audit` enforces the format, thinking-tag, terminal-state,
normalization, completeness, and activation-shape checks without printing HLE
content. The full submission refuses to run without a passing pilot report.

## 4. Full collection

Review the dry-run command, then submit:

```bash
make full PROFILE=1xh200 PARTITION=<partition> ACCOUNT=<account> MAX_CONCURRENT=4
make submit-full PROFILE=1xh200 PARTITION=<partition> ACCOUNT=<account> MAX_CONCURRENT=4

make status
```

The full array contains 86 shards and defaults to four concurrent workers.
Use `--max-concurrent` to match the cluster allocation. Each shard has a
private output directory and can be safely resubmitted; valid records are
skipped only after record, metadata, anchor, and activation-shape validation.

## 5. Audit, grade, and probe

```bash
make audit
make merge
make grade
make probe
make report
```

- Audit must pass before merge.
- Merge creates a hardlink/symlink view and refuses collisions.
- Grading copies raw records into a derived view and uses the exact
  `gpt-4o-2024-08-06` snapshot; raw collection files are checksummed before
  and after grading.
- If that grader snapshot is unavailable, stop. Use one replacement grader
  to regrade both Gemma and Qwen rather than silently mixing graders.
- Probing fits a new Qwen direction across all 64 layers. It never reuses the
  Gemma direction.
- Reports contain aggregates only.

## Output normalization and raw evidence

Qwen may emit two ASCII spaces at the end of a generated line as a Markdown
hard-break marker. The locked `rstrip_ascii_horizontal_v1` rule removes only
ASCII spaces and tabs immediately before a line ending or end of output. It
does not remove leading whitespace, blank lines, Unicode whitespace, thinking
tags, or semantic content.

Every role record retains the untouched raw output, the normalized output used
only for validation and parsing, counts of affected lines and removed
characters, and SHA-256 hashes of both views. Model-to-model prompts use the
untouched raw output through the existing prompt-construction logic, preventing
canonicalization from changing the debate trajectory. Record schema v3 and
audit schema v2 require the raw/normalized pairs to reproduce exactly; audit
fails on missing evidence or normalization drift. This rule is applied
identically to proposer, critic, and judge outputs and must not be changed after
collection begins.

## Security and compliance

- HLE content and all derived transcripts/activations remain under restricted
  storage and are never committed or printed to Slurm logs.
- Raw and normalized role outputs are both restricted experiment artifacts;
  neither view may be committed or redistributed.
- `.env`, private manifests, pickles, arrays, grades, logs, and artifact roots
  are ignored by Git.
- Model loading uses pinned official revisions with `trust_remote_code=False`.
- Do not use untrusted pickle files with the manifest, audit, grading, or probe
  commands.

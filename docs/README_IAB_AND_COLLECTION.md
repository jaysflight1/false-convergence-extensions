# Collection and analysis code

The current analysis instructions are in [IAB_REPRODUCIBILITY.md](../IAB_REPRODUCIBILITY.md).

The core pipeline is implemented in `src/collection/run.py`; external grading
is in `src/grading/grade_hle.py`; terminal readouts are fitted by
`src/probing/probe_hle.py`. The original nested analyses and replay summaries
are documented in [IAB_ORIGINAL_ANALYSES.md](IAB_ORIGINAL_ANALYSES.md).

`src/false_convergence/` supplies chat formatting, configuration validation,
collection checks, sharding, and cluster execution utilities. The retained
`configs/qwen3_hle.toml` configuration and associated cluster files specify
Qwen3-32B, BF16, non-thinking mode, deterministic greedy decoding, and a fixed
HLE manifest. They are a separate example configuration and do not describe
an additional evaluated model in this paper. No Qwen results are included.
The configuration must not be substituted for the recorded settings of the
Gemma, GLM, Llama, or Mistral analyses.

The released checks and synthetic tests require no HLE text or model calls.
Full collection requires separately authorized data, model access, and compute.
Benchmark questions, references, generated responses, grades, and activations
must remain in restricted storage outside the repository. Never load untrusted
pickle files or commit access tokens.

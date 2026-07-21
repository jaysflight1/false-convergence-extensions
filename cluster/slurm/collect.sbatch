#!/usr/bin/env bash
#SBATCH --job-name=fc-qwen3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail

: "${RUN_ROOT:?RUN_ROOT must point to restricted shared storage}"
: "${HF_TOKEN:?HF_TOKEN must be supplied by the cluster secret environment}"
: "${FC_LOCK:?FC_LOCK must point to experiment.lock.json}"

FC_MODE="${FC_MODE:-full}"
FC_LIMIT="${FC_LIMIT:-20}"
FC_REPO_ROOT="${FC_REPO_ROOT:-${SLURM_SUBMIT_DIR}}"
mkdir -p "${FC_REPO_ROOT}/logs"

FC_BASE_COMMAND=(
  python -m false_convergence.cli
  --lock "${FC_LOCK}"
)
FC_PREFLIGHT_COMMAND=(
  "${FC_BASE_COMMAND[@]}"
  preflight
  --gpu
)
FC_COLLECT_COMMAND=(
  "${FC_BASE_COMMAND[@]}"
  collect
  --mode "${FC_MODE}"
  --shard-id "${SLURM_ARRAY_TASK_ID}"
  --limit "${FC_LIMIT}"
)

run_fc() {
  if [[ -n "${FC_CONTAINER:-}" ]]; then
    apptainer exec --nv \
      --bind "${FC_REPO_ROOT}:${FC_REPO_ROOT}" \
      --bind "${RUN_ROOT}:${RUN_ROOT}" \
      --bind "${HF_HOME:-${HOME}/.cache/huggingface}:${HF_HOME:-${HOME}/.cache/huggingface}" \
      --pwd "${FC_REPO_ROOT}" \
      "${FC_CONTAINER}" env \
      "PYTHONPATH=${FC_REPO_ROOT}/src" \
      "$@"
  else
    export PYTHONPATH="${FC_REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
    "$@"
  fi
}

# The pilot performs preflight on its actual allocated GPU node and writes the
# report consumed by collection. Full runs require that passing pilot report.
if [[ "${FC_MODE}" == "pilot" ]]; then
  run_fc "${FC_PREFLIGHT_COMMAND[@]}"
fi
run_fc "${FC_COLLECT_COMMAND[@]}"

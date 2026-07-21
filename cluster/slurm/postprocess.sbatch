#!/usr/bin/env bash
#SBATCH --job-name=fc-postprocess
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
: "${RUN_ROOT:?RUN_ROOT must point to restricted shared storage}"
: "${FC_LOCK:?FC_LOCK must point to experiment.lock.json}"
: "${OPENAI_API_KEY:?OPENAI_API_KEY must be supplied for grading}"

FC_REPO_ROOT="${SLURM_SUBMIT_DIR}"
export PYTHONPATH="${FC_REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

python -m false_convergence.cli --lock "${FC_LOCK}" audit
python -m false_convergence.cli --lock "${FC_LOCK}" merge
python -m false_convergence.cli --lock "${FC_LOCK}" grade
python -m false_convergence.cli --lock "${FC_LOCK}" probe --n-jobs 32
python -m false_convergence.cli --lock "${FC_LOCK}" report

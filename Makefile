PYTHON ?= python3
LOCK ?= experiment.lock.json
BASELINE_RUNS_DIR ?=
PROFILE ?= 2x80gb
PARTITION ?=
ACCOUNT ?=
MAX_CONCURRENT ?= 4
SLURM_SELECTION = --profile "$(PROFILE)" --max-concurrent "$(MAX_CONCURRENT)" $(if $(strip $(PARTITION)),--partition "$(PARTITION)") $(if $(strip $(ACCOUNT)),--account "$(ACCOUNT)")

.PHONY: help test resolve manifest preflight plan pilot submit-pilot pilot-audit full submit-full status audit merge grade probe report

help:
	@PYTHONPATH=src $(PYTHON) -m false_convergence.cli --help

test:
	@PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -v

resolve:
	@PYTHONPATH=src $(PYTHON) -m false_convergence.cli --lock $(LOCK) resolve-assets

manifest:
	@test -n "$(BASELINE_RUNS_DIR)" || (echo "Set BASELINE_RUNS_DIR to the corrected private Gemma runs" && exit 2)
	@PYTHONPATH=src $(PYTHON) -m false_convergence.cli --lock $(LOCK) build-manifest --baseline-runs-dir "$(BASELINE_RUNS_DIR)"

preflight:
	@PYTHONPATH=src $(PYTHON) -m false_convergence.cli --lock $(LOCK) preflight --gpu

plan:
	@PYTHONPATH=src $(PYTHON) -m false_convergence.cli --lock $(LOCK) plan-shards

pilot:
	@PYTHONPATH=src $(PYTHON) -m false_convergence.cli --lock $(LOCK) submit-slurm --mode pilot $(SLURM_SELECTION) --dry-run

submit-pilot:
	@PYTHONPATH=src $(PYTHON) -m false_convergence.cli --lock $(LOCK) submit-slurm --mode pilot $(SLURM_SELECTION)

pilot-audit:
	@PYTHONPATH=src $(PYTHON) -m false_convergence.cli --lock $(LOCK) pilot-audit --limit 20

full:
	@PYTHONPATH=src $(PYTHON) -m false_convergence.cli --lock $(LOCK) submit-slurm --mode full $(SLURM_SELECTION) --dry-run

submit-full:
	@PYTHONPATH=src $(PYTHON) -m false_convergence.cli --lock $(LOCK) submit-slurm --mode full $(SLURM_SELECTION)

status:
	@PYTHONPATH=src $(PYTHON) -m false_convergence.cli --lock $(LOCK) status

audit:
	@PYTHONPATH=src $(PYTHON) -m false_convergence.cli --lock $(LOCK) audit

merge:
	@PYTHONPATH=src $(PYTHON) -m false_convergence.cli --lock $(LOCK) merge

grade:
	@PYTHONPATH=src $(PYTHON) -m false_convergence.cli --lock $(LOCK) grade

probe:
	@PYTHONPATH=src $(PYTHON) -m false_convergence.cli --lock $(LOCK) probe

report:
	@PYTHONPATH=src $(PYTHON) -m false_convergence.cli --lock $(LOCK) report

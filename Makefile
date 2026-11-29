PYTHON ?= /opt/homebrew/bin/python3.11
PYTHONPATH := .

.PHONY: help test reproduce baselines story clean

help:
	@echo "weight-harness targets:"
	@echo "  make test       - Run unit and integration tests"
	@echo "  make baselines  - Run Phase 1 baseline characterization & headroom report"
	@echo "  make reproduce  - Run full end-to-end pilot experiment, ablations, stats, and story figures"
	@echo "  make story      - Regenerate narrative report and Plotly figures from results"
	@echo "  make clean      - Remove generated artifacts and caches"

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

baselines:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) run_experiment.py --config configs/base.yaml --mode baselines

reproduce:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) run_experiment.py --config configs/base.yaml --mode reproduce

story:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m story.narrative --results-dir experiments/pilot/artifacts

clean:
	rm -rf experiments/pilot/artifacts/* evaluation/results_tables/* story/figures/* __pycache__ */__pycache__

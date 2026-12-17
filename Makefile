.PHONY: test lint transform execute classify calibrate report sweep clean

PYTHON ?= python

test:
	$(PYTHON) -m pytest tests/ -v

lint:
	$(PYTHON) -m ruff check src/ tests/

transform:
	$(PYTHON) -m harness.cli transform --config configs/default_sweep.yaml

execute:
	$(PYTHON) -m harness.cli execute --config configs/default_sweep.yaml

classify:
	$(PYTHON) -m harness.cli classify --config configs/default_sweep.yaml

calibrate:
	$(PYTHON) -m harness.cli calibrate --config configs/default_sweep.yaml

report:
	$(PYTHON) -m harness.cli report --config configs/default_sweep.yaml

sweep: transform execute classify calibrate report

clean:
	rm -rf outputs/ .pytest_cache/ .ruff_cache/

.PHONY: setup run ingest transform quality gold eda test
PY := .venv/bin/python

setup:
	python3 -m venv .venv
	.venv/bin/pip install --only-binary=:all: -r requirements.txt

run:
	$(PY) -m src.pipeline run
	$(MAKE) notebook

ingest transform quality gold:
	$(PY) -m src.pipeline $@

eda:
	$(PY) -m src.pipeline eda
	$(MAKE) notebook

.PHONY: advanced-eda
advanced-eda:
	$(PY) -m src.eda.advanced.report
	.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/Advanced_EDA.ipynb

.PHONY: notebook
notebook:
	.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/EDA.ipynb

test:
	$(PY) -m pytest

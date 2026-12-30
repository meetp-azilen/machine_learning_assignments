.PHONY: setup eda

setup:
	python3 -m venv .venv
	.venv/bin/pip install --only-binary=:all: -r requirements.txt

eda:
	.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb

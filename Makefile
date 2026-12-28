.PHONY: check demo

check:
	python -m ruff check .
	python -m ruff format --check .
	python -m pytest -q

demo:
	python -m fedevt demo demo --run

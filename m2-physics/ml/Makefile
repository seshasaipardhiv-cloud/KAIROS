PYTHON ?= python3

.PHONY: test conformance run-all

test:
	$(PYTHON) -m pytest -q tests

conformance:
	$(PYTHON) -m unittest discover -s tests -p "test_conformance.py" -v

run-all:
	$(PYTHON) tools/run_m2_all.py

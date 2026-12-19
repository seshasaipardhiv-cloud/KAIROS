PYTHON ?= python3

.PHONY: test conformance

test:
	$(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

conformance:
	$(PYTHON) -m unittest discover -s tests -p "test_conformance.py" -v

PYTHON ?= python3

.PHONY: test conformance

test:
	$(PYTHON) -m unittest discover -s tests -p "test_smoke.py" -v

conformance:
	$(PYTHON) -m unittest discover -s tests -p "test_conformance.py" -v

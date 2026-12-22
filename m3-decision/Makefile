PYTHON ?= python3

.PHONY: test conformance

test:
	$(PYTHON) -m unittest discover -s tests -p "test_smoke.py" -v
	$(MAKE) -C ml test

conformance:
	$(PYTHON) -m unittest discover -s tests -p "test_conformance.py" -v
	$(MAKE) -C ml conformance

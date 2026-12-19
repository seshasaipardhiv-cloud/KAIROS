PYTHON ?= python3

.PHONY: test conformance fixtures

test:
	$(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

conformance:
	$(PYTHON) -m unittest discover -s tests -p "test_conformance.py" -v

fixtures:
	$(PYTHON) tests/generate_fixtures.py

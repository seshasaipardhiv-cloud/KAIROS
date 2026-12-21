PYTHON ?= python3
PYTHONPATH := src

.PHONY: test conformance test-all fixtures synthetic-check audit-check claims offline-check clean

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

conformance:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m unittest discover -s tests -p "test_conformance.py" -v

test-all: test conformance claims offline-check

fixtures:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) fixtures/build_fixtures.py --out fixtures/out

claims:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) tools/check_model_cards.py

offline-check:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) tools/verify_no_network.py

clean:
	$(PYTHON) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in [pathlib.Path('work'), pathlib.Path('fixtures/out'), pathlib.Path('.pytest_cache'), pathlib.Path('__pycache__')]]"

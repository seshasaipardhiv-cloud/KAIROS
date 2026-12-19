PYTHON ?= python3
PYTHONPATH := src

.PHONY: test conformance test-all train-t0 claims offline-check clean

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

conformance:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m unittest discover -s tests -p "test_conformance.py" -v

test-all: test conformance claims offline-check

train-t0:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) tools/train_all.py --tier T0 --out artifacts

claims:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) tools/check_claims.py

offline-check:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) tools/verify_no_network.py

clean:
	$(PYTHON) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in [pathlib.Path('work'), pathlib.Path('.pytest_cache'), pathlib.Path('__pycache__')]]"

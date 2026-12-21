PYTHON ?= python3

.PHONY: test conformance corpus train-all export clean

test:
	$(PYTHON) -m pytest -q tests

conformance:
	$(PYTHON) -m unittest discover -s tests -p "test_conformance.py" -v

corpus:
	$(PYTHON) tools/build_corpus.py --out corpus/default

train-all:
	$(PYTHON) tools/run_all.py --out artifacts --tier T0

clean:
	$(PYTHON) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in [pathlib.Path('work'), pathlib.Path('corpus'), pathlib.Path('.pytest_cache'), pathlib.Path('__pycache__')]]"

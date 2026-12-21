PYTHON ?= python3
NODE ?= node

.PHONY: test conformance codegen fixtures mock eval experiments ui replay docs claims offline-build twist airplane-gate clean

test:
	$(PYTHON) -m pytest -q

conformance:
	$(PYTHON) fixtures/generate_fixtures.py --out fixtures/out
	$(PYTHON) -m unittest discover -s tests -p "test_conformance.py" -v

codegen:
	$(PYTHON) -c "from witness_platform.contracts.codegen import generate_all; generate_all()"

fixtures:
	$(PYTHON) fixtures/generate_fixtures.py --out fixtures/out

mock:
	$(PYTHON) tools/mock_runs.py --out work/mock_runs

eval: mock
	$(PYTHON) tools/run_eval.py --runs work/mock_runs --out results

experiments:
	$(PYTHON) tools/run_experiments.py --out results

ui:
	$(NODE) ui/build.mjs

replay: mock eval ui
	$(PYTHON) tools/build_replay.py --results results --mock work/mock_runs --ui ui/dist/app.js --out dist/replay.html

docs:
	$(PYTHON) tools/generate_docs.py --results results --out docs

claims:
	$(PYTHON) tools/claims_check.py --root .

offline-build: codegen fixtures ui replay docs claims
	$(PYTHON) tools/vendor_toolchain.py --verify-only

twist:
	$(PYTHON) tools/twist_drill.py --out work/twist

airplane-gate:
	$(PYTHON) tools/airplane_mode_gate.py

clean:
	$(PYTHON) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in [pathlib.Path('work'), pathlib.Path('fixtures/out'), pathlib.Path('dist'), pathlib.Path('ui/dist'), pathlib.Path('.pytest_cache')]]"

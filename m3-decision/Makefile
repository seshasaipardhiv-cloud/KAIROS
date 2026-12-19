PYTHON ?= python3
CARGO ?= $(shell command -v cargo 2>/dev/null || echo $(HOME)/.cargo/bin/cargo)
JULIA ?= $(shell command -v julia 2>/dev/null || echo $(HOME)/.juliaup/bin/julia)

.PHONY: test conformance test-rust verify-kani oracle-gap fixtures all

test:
	$(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

conformance:
	$(PYTHON) -m unittest discover -s tests -p "test_conformance.py" -v

test-rust:
	cd rust && "$(CARGO)" test --offline && "$(CARGO)" build --release --offline

verify-kani:
	cd rust && "$(CARGO)" kani --package witness-cut --default-unwind 6

oracle-gap:
	"$(JULIA)" --project=julia/oracle julia/oracle/scripts/run_oracle_gap.jl

fixtures:
	$(PYTHON) fixtures/generate_fixtures.py

all: test conformance test-rust verify-kani

PYTHON ?= python3
CARGO ?= $(shell command -v cargo 2>/dev/null || echo $(HOME)/.cargo/bin/cargo)
JULIA ?= $(shell command -v julia 2>/dev/null || echo $(HOME)/.juliaup/bin/julia)

.PHONY: test conformance test-ml conformance-ml test-rust build-rust verify-kani oracle-gap fixtures all

build-rust:
	cd rust && "$(CARGO)" build --release --offline

test: build-rust
	$(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

conformance:
	$(PYTHON) -m unittest discover -s tests -p "test_conformance.py" -v

test-ml:
	$(MAKE) -C ml test

conformance-ml:
	$(MAKE) -C ml conformance

test-rust:
	cd rust && "$(CARGO)" test --offline && "$(CARGO)" build --release --offline

verify-kani:
	cd rust && "$(CARGO)" kani --package witness-cut --default-unwind 6

oracle-gap:
	"$(JULIA)" --project=julia/oracle julia/oracle/scripts/run_oracle_gap.jl

fixtures:
	$(PYTHON) fixtures/generate_fixtures.py

all: test conformance test-ml conformance-ml test-rust verify-kani

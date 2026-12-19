PYTHON ?= python3
CARGO ?= $(HOME)/.cargo/bin/cargo
RUST_PATH = $(HOME)/.cargo/bin:$(PATH)

.PHONY: test conformance fixtures audit rust-test rust-conformance rust-wasm rust-bench track-b

test:
	$(PYTHON) -m unittest discover -s tests -p "test_*.py" -v
	$(PYTHON) -m unittest discover -s tests/physics -p "test_*.py" -v
	$(MAKE) rust-test

conformance:
	$(PYTHON) -m unittest discover -s tests -p "test_conformance.py" -v
	$(MAKE) rust-conformance

fixtures:
	$(PYTHON) tests/generate_fixtures.py

audit:
	$(PYTHON) -m unittest discover -s tests/physics -p "test_*.py" -v

rust-test:
	cd rust/engine && PATH="$(RUST_PATH)" $(CARGO) test --offline --locked
	cd rust/planner && PATH="$(RUST_PATH)" $(CARGO) test --offline --locked
	cd rust/filter && PATH="$(RUST_PATH)" $(CARGO) test --offline --locked

rust-conformance:
	cd rust/engine && PATH="$(RUST_PATH)" $(CARGO) build --offline --locked
	$(PYTHON) tests/rust_seed_conformance.py --engine rust/engine/target/debug/engine
	cd rust/planner && PATH="$(RUST_PATH)" $(CARGO) build --offline --locked --bin planner
	$(PYTHON) tests/planner_conformance.py --planner rust/planner/target/debug/planner
	cd rust/filter && PATH="$(RUST_PATH)" $(CARGO) test --offline --locked --test filter trace_archive_contains_contract_keys_and_filter_arrays

rust-wasm:
	cd rust/engine && PATH="$(RUST_PATH)" $(CARGO) build --offline --locked --target wasm32-unknown-unknown

rust-bench:
	cd rust/engine && PATH="$(RUST_PATH)" $(CARGO) bench --offline --locked --bench rollout
	cd rust/planner && PATH="$(RUST_PATH)" $(CARGO) bench --offline --locked --bench arrival_fields

track-b:
	cd rust/filter && PATH="$(RUST_PATH)" $(CARGO) run --offline --locked --bin track_b -- \
		--config ../../simulation/track_b_config.json \
		--out ../../results/track_b

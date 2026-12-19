# m3-decision (`WITNESS` Decision & Planning Module)

- **Owner:** Member 3 (`@m3-owner`)
- **Reviewer (next in ring):** Member 4 (`@m4-owner`)
- **Branch:** `m3/witness-core` (never pushed directly to `main`)
- **Milestone tags:** `m3-v0.1` (S1–S3), `m3-v0.2` (S4–S6), `m3-v0.3` (S7–S9); `m3-v1.0` pending S10 (`m2-physics/spec/` not yet on `main`)

## Key Documents
- [INTERFACE.md](INTERFACE.md) — Inputs consumed, outputs produced, exact `CONTRACT_v0.1.md` adapters, and offline run commands.
- [REPORT.md](REPORT.md) — What is done, audit fixes, measured results, proven vs. fuzzed invariants, known gaps, and `[VERIFY]`/`[ASSUMPTION]` items.
- [QUESTIONS.md](QUESTIONS.md) — Contract question log (Q1 resolved by `27dd0bd`) & documented defaults.
- [witness_m3/contract_v01.py](witness_m3/contract_v01.py) — Exact ratified `contracts/CONTRACT_v0.1.md` adapters, validators, and `run_hash` exporter.
- [results/oracle_gap.md](results/oracle_gap.md) — Rust planner vs. exact Julia/JuMP+HiGHS oracle gap distribution (2,000 instances).

## Offline Verification

```bash
make -C m3-decision test
make -C m3-decision conformance
```

Additional native verification targets (offline once toolchains are installed):

```bash
make -C m3-decision test-rust     # Rust dual-graph cut tests + proptest + release build
make -C m3-decision verify-kani   # Kani bounded model-checking proofs (CBMC)
make -C m3-decision oracle-gap    # Re-run 2,000-instance Julia JuMP/HiGHS gap benchmark
make -C m3-decision fixtures      # Regenerate deterministic *.npz & JSON fixtures
```

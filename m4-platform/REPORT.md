# REPORT — `m4-platform` (WITNESS Member 4)

> **Status:** Standalone mock-driven platform S1–S9 complete, verified offline on branch `m4/platform-foundation`.  
> **Provenance:** All datasets, traces, metrics, and plots in this standalone build are explicitly tagged **`simulated`**.

## Completed Milestones

| Stage | Deliverable | Key Paths | Milestone Tag |
| --- | --- | --- | --- |
| **S0** | Monorepo bootstrap (prior commits `c9f15dd`, `27dd0bd`) | `contracts/CONTRACT_v0.1.md`, `CODEOWNERS`, `.github/workflows/ci.yml` | *(repo root; `CONTRIBUTING.md` logged in `QUESTIONS.md`)* |
| **S1** | Contract JSON Schemas (Draft 2020-12), NPZ/JSON/Arrow validators, `witness-validate` CLI, codegen (Python/Rust/Julia/TypeScript), deterministic fixture generator | `witness_platform/contracts/`, `witness_platform/generated/`, `tools/witness_validate.py`, `fixtures/generate_fixtures.py` | **`m4-v0.1`** |
| **S2** | Honest offline toolchain spike report + manifest verifier (`vendor/MANIFEST.json`) | `docs/TOOLCHAIN_SPIKE.md`, `tools/vendor_toolchain.py`, `vendor/MANIFEST.json` | — |
| **S3** | Deterministic mock run generator (`B0..O-full`) with controllable effect sizes (incl. null & positive) and mock `splitmix64` noise | `witness_platform/mocks/mock_runs.py`, `tools/mock_runs.py` | — |
| **S4** | Paired CRN evaluation harness (scenario unit of analysis, bootstrap 95% CIs, Wilcoxon + Holm, Cohen's `d_z`, rank-biserial, worst-10% p90, right-censored containment stats, forest plot) | `witness_platform/eval/`, `tools/run_eval.py`, `results/summary.csv`, `results/deltas.csv`, `results/eval_summary.json`, `results/forest_plot.png`, `results/results.md` | **`m4-v0.2`** |
| **S5** | Nine-rung ablation ladder, 8-condition robustness suite, LOO unit credit with CIs, optimism gap, 3D policy robustness map | `witness_platform/experiments/suites.py`, `tools/run_experiments.py`, `results/experiments.json`, `results/experiments.md` | — |
| **S6** | Zero-network TypeScript Canvas 2D UI (all provenance-tagged layers, timeline/speed, selectors, sliders, kill-a-unit, click-to-ignite, side-by-side comparison, live metrics, LOO credit, PNG/JSON/CSV exports) | `ui/src/`, `ui/index.html`, `ui/build.mjs` | — |
| **S7** | Worker/WASM bridge expecting `engine.wasm` (from M2 later) with deterministic `MockJsEngine` fallback & swap-in test | `ui/src/engine_bridge.ts`, `ui/src/mock_engine.ts`, `ui/src/worker.ts`, `ui/tests/bridge.test.mjs` | — |
| **S8** | Single-file offline `dist/replay.html` bundler, `claims_check.py`, `JUDGES_GUIDE.md`, `METHODOLOGY.md`, `ASSUMPTIONS.md` with explicit "Claims We Do Not Make" | `witness_platform/docs_gen/`, `tools/build_replay.py`, `tools/generate_docs.py`, `tools/claims_check.py`, `docs/` | — |
| **S9** | Config-only twist drill tool with golden hashes + local clean-clone airplane-mode gate script | `witness_platform/twist/`, `tools/twist_drill.py`, `tools/airplane_mode_gate.py`, `results/twist_golden.json` | **`m4-v1.0`** |

## Honest Gaps & Open Items

1. **Missing external compilers on this host:** `cargo`/`rustc`, `julia`, `zig`, `mojo`, `make`, `tsc`, and `esbuild` are not installed locally, so Rust/Julia/Zig/Mojo stores could not be compiled or vendored here (`[VERIFY]` in `docs/TOOLCHAIN_SPIKE.md`).
2. **Python wheelhouse (`vendor/wheelhouse/`):** Scripted (`tools/vendor_toolchain.py --download-wheels`), not pre-populated in git to avoid committing large binaries.
3. **Browser DevTools interactive verification:** Zero-network compliance is verified statically across `ui/index.html`, `ui/src/*.ts`, and the bundled `dist/replay.html`, plus Node syntax/unit checks. Opening `dist/replay.html` in a live browser DevTools Network tab to confirm 0 requests visually is left for manual review.
4. **Cross-module dependencies (pending M1/M2/M3):**
   - `m2-physics/spec/rng.md` (canonical RNG constants)
   - `engine.wasm` (real Rust/WASM physics engine drop-in for `ui/src/engine_bridge.ts`)
   - Root `CONTRIBUTING.md` (outside `m4-platform/`, logged in `QUESTIONS.md`)
   - Real M1/M2/M3 outputs replacing mock runs
5. **Spec ambiguities:** Logged in `QUESTIONS.md` instead of silently guessing.

## Claims We Do Not Make

- No real 100m/10-min ground truth.
- Simulated response gains aren't real effectiveness.
- No operational safety certification.
- Conformal coverage is conditional.
- Novelty = "not found in reviewed sources".

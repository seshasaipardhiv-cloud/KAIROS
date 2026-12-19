# KAIROS_SYSTEM_INTEGRATION_MAP.md

> **Scope:** Unified KAIROS architecture on branch `kairos/integration` (`HEAD d31baa9`, based on `origin/main` `27dd0bd`).
> **Frozen contract:** `contracts/CONTRACT_v0.1.md` (`27dd0bd` on `origin/main`).
> **Conventions:** Row 0 = north; C-contiguous arrays; `wind_to_deg` (`0=N` clockwise, `to=(from+180) mod 360`); `cell_m`, `rows`, `cols`, `dt_min` from config; `run_hash = sha256(state_t<i1 || arrival_min<f4)`; unobserved cells (`mask == 0`) are NEVER no-fire labels; provenance tags in `{observed, derived, forecast, simulated}`.

## 1. Integrated Branch & Release Map (Merged onto `kairos/integration`)

| Component / Subsystem | Source Branch | Remote Commit / Tag | Merge Commit | Status | Notes |
| --- | --- | --- | :---: | :---: | --- |
| Contracts & CI Scaffold | `origin/main` | `27dd0bd` | base | Frozen | `CONTRACT_v0.1.md`, `CODEOWNERS`, path-filtered CI |
| M1 Data Pipeline | `origin/m1/data-pipeline` | `31d505e` (`m1-v1.0` @ `4d0156f`) | `b098b8f` | Merged | `trust.py`, loaders, cleaning, Track A, S9–S10 conformal |
| M1 ML (Models 1–4 + `FireMAE v2`) | `origin/m1/ml2-models` | `714771e` (`m1-ml2-v1.0`) + restored local audit/v2 | `b4fe2a2` | Merged + local | `FireMAE` v1 `DROPPED`, `FireMAE v2` `KEPT`, `DataDefect` `PARTIAL`, `RegimeEnc` `PARTIAL`, `FireNP` `KEPT` |
| M2 Reference Physics Engine | `origin/m2/physics-world-model` | `05d4e53` (`m2-spec-v0.1` @ `c7093b5`) | `d125cd4` | Merged (19/19 OK) | Approved `spec/physics.md`, `spec/rng.md` (1,024/1,024 vectors match), Python engine, 3 fixtures |
| M2 ML (Models 5–7 + SMC) | local `m2-physics/ml/` | restored uncommitted (0 overlap w/ remote M2) | local | Restored | `DiffEikonal` `VALIDATED`, `EikonalOperator` v1/v2 `PARTIAL`, `PosteriorGen+SMC` `KEPT` |
| M3 Decision Core | `origin/m3/witness-core` | `96d4e24` (`m3-v0.1..v0.3`) | `1ece6b6` | Merged | Rust/Kani/Julia/Python + `contract_v01.py` exact adapters |
| M3 ML Dispatcher (Models 8–11) | `origin/m3/ml-dispatcher` | `8d3eff9` (`m3-ml2-v1.0`) | `d31baa9` | Merged | All ML files under `m3-decision/ml/`; `AlphaFire`/`WorldModel`/`Adversarial` `SURVIVE`; `MAPPO`/`Distilled` `KILL/MARGINAL` |
| M4 Platform / Eval / UI / Replay | `origin/m4/platform-foundation` | `d5b1fe7` (`m4-v1.0`, **PR #1 OPEN**) | `667bd2d` | Merged (PR #1 open) | `witness-validate`, CRN eval, Canvas UI, WASM bridge, replay, twist drills |

*Actual merge conflict audit:*
- All 6 `--no-ff` merges completed with **0 overlapping paths and 0 conflicts** (`m3-decision/ml/` is isolated from `m3-decision/` root scaffold).

## 2. End-to-End Dependency & Data-Flow Graph

```mermaid
flowchart LR
  M1D["M1 Data Pipeline<br/>Landscape.npz + Weather.npz + Observation.json"] --> M1DD["M1 DataDefectModel<br/>(K3 trust modulation)"]
  M1D --> M1FM["M1 FireMAE v2<br/>encode() -> tokens & cell_feats"]
  M1D --> M1RE["M1 RegimeEncoder<br/>(aug-invariant embedding)"]
  M1D --> M1NP["M1 FireNP<br/>(ros_mult + group-conformal CI)"]
  M1DD --> M2E["M2 Physics Engine / mtt_dijkstra<br/>(spec/physics.md + spec/rng.md)"]
  M1NP --> M2E
  M2E --> M2DE["M2 DiffEikonal (Model 6)<br/>(grad cal + line relaxation)"]
  M2E --> M2EO["M2 EikonalOperator (Model 5)<br/>(fast surrogate screening)"]
  M1D --> M2PG["M2 PosteriorGenerator (Model 7)<br/>(observed-only flow guidance)"]
  M2PG --> M2SMC["M2 Defensive SMC<br/>(physics likelihood)"]
  M2E --> AF["Contract ArrivalFields.npz<br/>(p20/p50/p80_min, burn_prob)"]
  M2SMC --> AF
  AF --> M3C["M3 Core & AlphaFire / WorldModel<br/>(contract_v01.py -> Actions.json)"]
  M3C --> M2E
  M2E --> TR["Contract Trace.npz + Metrics.json<br/>(little-endian run_hash)"]
  TR --> M4["M4 Platform<br/>(witness-validate, CRN eval, replay.html)"]
```

## 3. Known Interface Alignment Notes

- **Time units:** `CONTRACT_v0.1.md` stores `t_min`, `arrival_min`, `p20_min/p50_min/p80_min` in **minutes**. M3 core internally uses seconds (`dt_s`, `arrival_time_s`) and converts cleanly at the boundary in `witness_m3/contract_v01.py` (`/ 60.0`).
- **Wind convention:** `CONTRACT_v0.1.md` and `m2-physics/spec/physics.md` both require **`wind_to_deg`** (`to = (from + 180) mod 360`). M1 `corpus_factory.py` and M3 `contract_v01.py` both honor this conversion.
- **M2 reference physics vs local standalone `toy_planner.py`:** `origin/m2/physics-world-model` supplies the **authoritative** approved `spec/physics.md` (Rothermel SI conversions + elliptical spread + `burn_duration`) and `spec/rng.md` + `rng_vectors.json` (**1,024 / 1,024** vectors verified matching in `m2-physics/py/rng.py`).
- **M2 `Trace.npz` -> M4 `witness_validate.py` (FIXED):** `validators.py` now uses `_decode_trace_meta_entry()` to support raw UTF-8 `bytes`, `bytearray`, `memoryview`, `str`, `np.str_`, `np.bytes_`, 0-d/1-element NumPy arrays, and 1D `uint8` byte buffers. All 3 M2 fixtures (`calm-circle`, `north-wind`, `barrier-spotting`) now validate `rc=0`.
- **M3 RNG vs M2 authoritative RNG (FIXED):** `m3-decision/witness_m3/contract_v01.py:splitmix64_noise_stub()` now implements the approved sequential SplitMix64 mixing from `m2-physics/spec/rng.md` v0.1 (`noise(42, 1, 2, 3) == 7251016025068861108`, **1,024 / 1,024** `rng_vectors.json` match).
- **M1 real-event namespace:** `real/` remains empty across branches; all trained models carry `simulated-trained`.

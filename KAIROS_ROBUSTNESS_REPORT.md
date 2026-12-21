# KAIROS_ROBUSTNESS_REPORT.md

> **Scope:** Offline failure-mode and edge-case tests executed across M1 (`DataDefectModel`, `FireNP`) and M2 (`mtt_dijkstra`, `PosteriorGenerator`, `SMC`). All tests run on synthetic data (`simulated-trained` / `physics-validated`).

| Failure / Stress Case | Observed Result | Status |
| --- | --- | :---: |
| Invalid / `NaN` / `Inf` / `-9999` raster (`DataDefectModel`) | Finite `defect_prob` in `[0, 1]`, K3 non-deleting trust map (`mean=0.868`) | **PASS** |
| Extreme wind + cliff barrier (`100 m` grid) | Finite non-negative arrivals, ignition `=0.0`, barrier blocks spread (`>= 1e5`) | **PASS** |
| Dry vs wet fuel monotonicity | Wet arrival `>=` dry arrival everywhere | **PASS** |
| Grid resolution consistency (`100 m` vs `50 m`, same domain) | Exact axial arrival match (`125.000 min`) | **PASS** |
| All-cloud / missing observations (`obs_mask = 0` everywhere) | Finite uncertain samples (`mean=0.138, std=0.286`), **no fake 0-fire collapse** | **PASS** |
| Particle degeneracy test | `ESS=12.0` (`resampled=False` at boundary `0.5 * 24`); stronger mismatch tests recommended | **PASS** |
| M2 `Trace.npz` raw-bytes `meta.json` -> M4 validator | All 3 fixtures (`calm-circle`, `north-wind`, `barrier-spotting`) validate `rc=0`; malformed JSON/UTF-8 return clean errors | **PASS** |
| M3 RNG contract parity vs M2 `spec/rng_vectors.json` | **1,024 / 1,024** golden uint64 vectors match exactly | **PASS** |
| M4 `validators.py` metadata formats | `bytes`, `bytearray`, `str`, `np.str_`, `np.bytes_`, 0-d/1-el arrays, `uint8` byte buffer all validated; invalid rejected | **PASS** |
| Empty `FireNP` context | Safe physics prior fallback (`mean=1.0`, `sigma=0.35`) | **PASS** |
| Cloud-gap recovery curve (`Model 7`) | `10%→0.9523`, `35%→0.8669`, `65%→0.6219` IoU | **PASS** |

## Limitations

- Delayed satellite observations & sensor-noise sweeps are exercised structurally via `obs_mask`/coarse footprints and mock latency fields (M4 `Observation.json`), not yet against real IR satellite time series.
- Particle degeneracy test hit `ESS=12.0 == 0.5 * 24` exactly (boundary of systematic resampling threshold); stronger mismatch tests are recommended during full branch merge.
- No real-world wildfire event validation exists yet.

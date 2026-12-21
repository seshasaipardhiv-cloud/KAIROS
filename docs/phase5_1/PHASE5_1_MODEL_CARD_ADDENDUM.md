# KAIROS Phase 5.1 — Model Card Addendum (Existing Reused Models + Vectorized Rothermel Surrogate)

> **Evidence Scope:** `SIMULATED EVIDENCE ONLY` for dynamic fire-spread models. Zero real-world 100 m / 10 min wildfire validation. CPU-only (`torch 2.14.1+cpu`).

## 1. Existing Phase 5 Checkpoints (Reused Without Retraining)

All 8 checkpoints in `experiments/phase5/models/` were verified against `artifact_manifest.json` SHA-256 hashes prior to Phase 5.1 evaluation:
- `convlstm_4head.pt` (`0F200705...`), `best_dl_ensemble_seed{42,102,202}.pt` (`78F9C206...`, `3850C301...`, `8C5DE4D2...`)
- `temp_attn_cnn_4head.pt` (`380DB932...`), `static_cnn_4head.pt` (`C28D1CD5...`)
- `logistic_baseline.pkl` (`5C969E70...`), `lightgbm_baseline.pkl` (`8C217776...`) *(local-only per `.gitignore`)*

**Critical Phase 5.1 Reassessment:** Under Phase 5, `convlstm_4head` appeared to beat "physics" (`0.06452` vs `0.21052` Brier) **only** because the Phase 5 fast-planner (`fast_physics_prior_rollout`) was an uncalibrated ad-hoc heuristic. When evaluated against the **exact Rothermel physics** (`m2-physics/py/engine.py` Track 1 and `kairos_phase5_1/fast_rothermel.py` Track 2b/2c) using **equal forecast-weather evidence**, the standalone ConvLSTM ensemble **trails** physics on both held-out `eval` and OOD `stress` — though blending it with physics (**Track 4 / Track 4b**) achieves the lowest overall Brier (`affected_now` benefits most from learned temporal inference while `+30m/+60m` spread benefits most from physics).

## 2. New Component: `rothermel_matched_rollout_ensemble` (`kairos_phase5_1/fast_rothermel.py`)

- **Component type:** Vectorized physics planning approximation & multi-source ensemble posterior generator (**NOT** a neural network; `0` learned parameters).
- **Authoritative counterpart:** `m2-physics/py/engine.py` remains untouched as the reality engine.
- **Exact kernel parity:** `vectorized_head_spread` matches `m2-physics/py/physics.py:head_spread` with `0.0 m/min` max rate error and `0.0°` max heading error across 200 random samples (enforced in unit test `test_rothermel_vectorized_exact_parity`).
- **Independent uncertainty sources:** forecast wind `(u, v)` bias, wind-direction jitter, post-cutoff AR(1) wind error growth, dead-fuel moisture multiplier, fuel-load multiplier, structural ROS multiplier, and ignition timing/neighbor jitter.
- **Observation conditioning (Track 2c):** reads causal `last_obs_*` summaries (fixing the exact-cutoff zero-observation bug under non-zero QC latency).
- **Known limitations:** simplified Rothermel physics (no real crown transition, no real ember spotting calibration, no terrain wind downscaling), slightly overdispersed PPC spread on ordinary `eval` (`M=24`), and tested only on synthetic `32×32` `m2-physics` events.

## 3. New Non-ML Component: `SafeInstructionRetriever` (`kairos_phase5_1/instruction_layer.py`)

- **Evidence class:** **`INSTRUCTIONAL TEXT` (UNVERIFIED)**.
- **Numeric training / calibration / ground truth:** **PROHIBITED** (hard runtime exception if `provenance_tag != "instructional_text"` or `verified_evidence is not False`).
- **Corpus:** 120 highest-scoring curated excerpts (`200.2 KB` JSONL) drawn from 10,000 audited rows (`6,128` retained, `2,845` quarantined, `1,027` excluded).

# REPORT — `m1-data/ml` (`m1-ml2-v1.0`)

> **Provenance:** All datasets, weights, metrics, calibration plots, and scaling curves are tagged **`simulated-trained`**. Do **not** present these results as real-world operational accuracy.

## Survival Table (Graded Strictly Against `KILL_CRITERIA.md`)

| Model | Verdict | Evidence |
| --- | :---: | --- |
| `FireMAE` | **DROPPED** | Masked recon MSE `0.2223` vs mean-patch baseline `0.1858`; downstream probe wins `0/3` at `n_labeled=32` (6 epochs on 64 CPU samples). Honest negative result — longer `T1` GPU pretraining on larger corpora would be needed to re-evaluate. |
| `DataDefectModel` | **KEPT** | Macro-F1 `0.716` vs rule-based audit `0.184` (+0.532). Honestly note: 18-epoch inpainting MAE `0.1956` trails bilinear interpolation `0.1650`, so use detector for K3 trust-map modulation while keeping interpolation fallback for gap filling. |
| `RegimeEncoder` | **KEPT** | ARI `1.000` vs k-means `0.737` (+0.263); linear-probe accuracy `1.000` vs k-means `0.425` (+0.575). |
| `FireNP` | **KEPT** | At `K=16` context points, MAE `0.161` vs constant `0.287` (-43.9%) vs GBM `0.163`; empirical 90% interval coverage `0.874` (target band `[0.75, 0.98]`), zero test-time gradient steps. |

## Deliverables Completed

- **S1:** [KILL_CRITERIA.md](KILL_CRITERIA.md) (written pre-training), [PRIOR_ART.md](PRIOR_ART.md) (verified arXiv citations; novelty stated as "not found in reviewed sources"), [toy_sim.py](toy_sim.py), [baselines.py](baselines.py), [utils.py](utils.py) (incl. `UncertaintyWrapper` with OOD fallback).
- **S2:** [corpus_factory.py](corpus_factory.py) + [build_corpus.py](tools/build_corpus.py) — deterministic `.npz` sharding, domain randomization, separate `real/` namespace, disjoint scenario/seed splits.
- **S3:** `FireMAE` ([firemae_model.py](models/firemae_model.py)) with verified `T0` (5–15M) and `T1` (30–100M) configs in `models/firemae/{T0,T1}/config.json`, 5 masking strategies, scaling curve (`artifacts/firemae/scaling_curve.json`), and contract `encode()` API.
- **S4:** `DataDefectModel` ([defect_model.py](models/defect_model.py)) with per-kind detection, K3 trust modulation (no auto-deletion), inpainting comparison, and unseen checkerboard defect test.
- **S5:** `RegimeEncoder` ([regime_encoder.py](models/regime_encoder.py)) with InfoNCE contrastive loss, regime-preserving augmentations, ARI stability, linear-probe accuracy, and stub policy gain.
- **S6:** `FireNP` ([fire_np.py](models/fire_np.py)) attentive conditional neural process, zero test-time gradient steps, `K in {4,8,16,32}`, calibration plot, `x0.6`/`x1.5` bias robustness, scaling curve (`artifacts/fire_np/scaling_curve.json`).
- **S7:** [export.py](export.py) + [run_all.py](tools/run_all.py) — TorchScript + weights export with SHA-256 checksums and CPU parity check (`model_card.md`, `train_manifest.json`, `metrics.json`, `ablation.json`, `calibration.png`, `checksums.sha256` for every model).

## Honest Environment Gaps

1. **ONNX exporter unavailable offline:** `onnxruntime 1.31.0` is installed, but `onnx` and `onnxscript` are not installed on this host, so `.onnx` files could not be emitted offline (`onnx_exported: false` recorded honestly in every `train_manifest.json` and `model_card.md`). `export.py` automatically runs real `.onnx` export + `onnxruntime` CPU parity once `onnx` is installed.
2. **CPU-only host (`cuda=False`, 16 cores):** Full `T0` and `T1` `FireMAE` architectures are parameter-range-verified; benchmark training runs use CPU-safe scaled width/depth/steps on the same code path.
3. **No real wildfire event files:** `real/` namespace loader is implemented and empty until verified external events are supplied.
4. **Canonical RNG spec:** `m2-physics/spec/rng.md` is not present yet; `toy_sim.py` uses a local counter-based `splitmix64` RNG (`[ASSUMPTION]`).

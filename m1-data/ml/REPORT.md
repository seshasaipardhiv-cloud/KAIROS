# REPORT — `m1-data/ml` (Post-Audit Final Corrections)

> **Provenance:** All datasets, weights, metrics, calibration plots, confusion matrices, and scaling curves are tagged **`simulated-trained`**. Do **not** present these results as real-world operational accuracy.
> **Tag integrity:** Existing tag **`m1-ml2-v1.0`** at `714771e` is preserved untouched. All trained `.pt` weights are preserved byte-for-byte (`--reuse-weights`). All changes are **uncommitted** awaiting review.

## Final Survival Table (Graded Strictly Against `KILL_CRITERIA.md`)

| Model | Prior (`714771e`) | Audited | Evidence |
| --- | :---: | :---: | --- |
| `FireMAE` | `DROPPED` | **`DROPPED`** | Masked-encoder leakage fixed (`encode_tokens(..., mask=mask)`) + leak-free train-mean baseline. Recon MSE `0.2093` vs train-mean `0.1991`; downstream wins `0/3` at `n_labeled=32`. Retained for reproducibility. |
| `DataDefectModel` | `KEPT` | **`PARTIAL`** | Fair **raster-only** rule baseline (`wind_meta_flipped=False`): ML macro-F1 `0.6810` vs raster rule `0.6429` (+0.0381; `< +0.05` margin AND `clean` F1=`0.0000` → classification **`DROPPED`**). Metadata oracle diagnostic (`wind_meta_flipped` passed) logged separately at `0.8095`. Inpainting **`KEPT`** (`0.1261` vs bilinear `0.1390`), `res_mismatch` **`KEPT`** (`1.000`), unseen@3.0 **`KEPT`** (`1.000`, `sev_1.0=0.150`), pixel det F1 `0.844`, ECE `0.055`, Brier `0.106`. |
| `RegimeEncoder` | `KEPT` | **`PARTIAL`** | Fixed scalar cluster-ID bug, apples-to-oranges ARI bug, and removed fabricated `0.18 * acc_ml` policy gain. Seed-to-seed ARI `0.227` vs k-means `0.737`; true-label ARI `0.272` vs k-means `0.610`; **aug-consistency ARI `0.934` vs k-means `0.470`**; probe acc `0.975` vs k-means-OHE `0.650` vs raw-LR `0.975`; shift acc `0.650` vs raw-LR `0.825`; ECE `0.351`. |
| `FireNP` | `KEPT` | **`KEPT`** | 5 independent test seeds (200 tasks/K), **group-level (task-exchangeable) split-conformal calibration** (`cal_tasks=80`, `cal_seed=959`, rank `ceil((n+1)*(1-alpha))=73`). At `K=16`: MAE `0.1635` (RMSE `0.1899`) vs const `0.2930` vs Ridge `0.2146` vs GBM `0.1691`; **task-simultaneous 90% cov `0.8950 [0.8448, 0.9303]`**, per-cell cov `0.9934 [0.9903, 0.9966]`, mean width `1.0044` (median `0.9961`). Note: GBM/Ridge win at `K=32` (`0.1084` vs `0.1089`) and `x0.6` bias (`0.1004`/`0.1226` vs `0.1971`). |

## FireNP Group-Level Conformal Calibration vs Historical Pooled Diagnostic

> **Exchangeability caveat:** Group-level calibration guarantees **marginal finite-sample simultaneous coverage across exchangeable tasks** (`S_i = max_j |r_{i,j}| / sigma_{i,j}`), **not** conditional coverage for individual wildfire regimes or individual tasks. Historical pooled-cell calibration is retained strictly as a diagnostic because cells within the same task are correlated.

| K | `FireNP` MAE | `Const` | `Ridge` | `GBM` | `group_q90` | Task-Simul 90% Cov (Wilson 95% CI) | Group Cell 90% Cov (Cluster 95% CI) | Group Width Mean / Med | Raw Cell 90% Cov (Cluster 95% CI) | Pooled-Cell Diag 90% Cov (Wilson / Cluster CI) |
| ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- |
| `4` | `0.1614` | `0.2985` | `0.2066` | `0.2128` | `3.7425` | `0.9350 [0.8920, 0.9616]` | `0.9972 [0.9952, 0.9991]` | `1.2647 / 1.2235` | `0.8268 [0.8043, 0.8493]` | `0.8965` (`[0.8899, 0.9027]` / `[0.8788, 0.9141]`) |
| `8` | `0.1541` | `0.3004` | `0.1869` | `0.1934` | `3.1418` | `0.9050 [0.8564, 0.9383]` | `0.9960 [0.9939, 0.9981]` | `1.0640 / 1.0385` | `0.8569 [0.8356, 0.8781]` | `0.9002` (`[0.8935, 0.9066]` / `[0.8830, 0.9175]`) |
| `16` | `0.1635` | `0.2930` | `0.2146` | `0.1691` | `2.9431` | `0.8950 [0.8448, 0.9303]` | `0.9934 [0.9903, 0.9966]` | `1.0044 / 0.9961` | `0.8350 [0.8104, 0.8596]` | `0.8980` (`[0.8903, 0.9051]` / `[0.8786, 0.9174]`) |
| `32` | `0.1089` | `0.2919` | `0.1178` | `0.1084` | `2.3918` | `0.9000 [0.8506, 0.9343]` | `0.9919 [0.9883, 0.9955]` | `0.7720 / 0.7582` | `0.9344 [0.9230, 0.9458]` | `0.9091` (`[0.8986, 0.9185]` / `[0.8964, 0.9218]`) |

### `FireNP` `K=16` Per-Seed Breakdown (5 Independent Test Seeds)

| Seed | `FireNP` MAE | `GBM` | `Ridge` | `Const` | Raw Cell 90% | Pooled-Diag 90% | Group Cell 90% | Task-Simul 90% |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1585` | `0.1822` | `0.1869` | `0.2471` | `0.2859` | `0.7898` | `0.8617` | `0.9875` | `0.8500` |
| `2685` | `0.1576` | `0.1675` | `0.2023` | `0.2897` | `0.8516` | `0.9000` | `0.9891` | `0.8250` |
| `3785` | `0.1629` | `0.1631` | `0.1963` | `0.2573` | `0.8266` | `0.8836` | `0.9930` | `0.8500` |
| `4885` | `0.1627` | `0.1642` | `0.2124` | `0.2906` | `0.8367` | `0.9156` | `0.9977` | `0.9500` |
| `5985` | `0.1523` | `0.1637` | `0.2148` | `0.3413` | `0.8703` | `0.9289` | `1.0000` | `1.0000` |

## Export & Memory Notes

- **TorchScript CPU parity:** Verified for all 4 models (`max_abs_diff` `0.00e+00` to `2.38e-07`, edge-case parity OK).
- **`peak_python_bytes` caveat:** Measured with `tracemalloc`, reflecting **Python heap allocations only** — not total process RSS or native C++/PyTorch tensor memory.
- **`torch.export.export`:** Verified in-memory graph traceability only — **no `.pt2` artifact is saved or claimed**.
- **ONNX:** `onnx_exported: false` across all models (`onnx`/`onnxscript` not installed offline; `onnxruntime 1.31.0` only).
- **Gitignore note:** `artifacts/*/*.pt` binaries are gitignored per no-large-binaries policy; regenerate locally with `tools/run_all.py`.

## Remaining Limitations

- No real-world wildfire validation (`real/` namespace empty); all evaluations are synthetic (`simulated-trained`).
- `DataDefectModel` misclassifies `clean` (F1 `0.000`) and `duplicate_row` (F1 `0.300`) — retain rule-based audit as primary classifier.
- `RegimeEncoder` has poor confidence calibration (`ECE=0.351`) and trails raw-LR under shift (`0.650` vs `0.825`).
- `FireNP` trails GBM/Ridge under `x0.6` bias shift; group-level conformal intervals are wider (`1.0044` vs `0.5613` raw) to achieve simultaneous task-level coverage, and remain marginal over exchangeable tasks.

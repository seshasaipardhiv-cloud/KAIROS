# KAIROS Model Availability & Status Matrix

> **Branch:** `kairos/integration` (`d31baa9` + integration fixes)
> **Date:** 2026-12-19
> **Real-world wildfire validation:** **None.** Every trained ML model carries provenance tag `simulated-trained`. Numerical physics solvers carry `physics-validated`.

## 1. Summary Counts

- **Total catalogued components:** `15` (`13` trained ML models across M1/M2/M3, `1` differentiable physics solver, `1` reference physics engine).
- **Trained ML models with usable local CPU weights right now:** **`13 / 13`** (`8` preserved M1/M2 `.pt` + TorchScript pairs, `5` freshly regenerated M3 `.pt` checkpoints in `m3-decision/ml/work/weights/`).
- **ML models with verified local `.onnx` files right now:** **`0 / 13`** (`onnx` Python package is not installed offline in this Python 3.11 environment; M1/M2 record `onnx_exported: false`; M3's 5 `.onnx` entries in `m3-decision/ml/artifacts/MANIFEST.json` remain unregenerated locally and are not claimed locally).
- **Active / Kept / Survive / Validated:** `FireMAE v2` (`KEPT`), `FireNP` (`KEPT`), `PosteriorGenerator + SMC` (`KEPT`), `DiffEikonal` (`VALIDATED`), `m2-physics/py/engine.py` (`VALIDATED`), `Model 8: AlphaFire` (`SURVIVE`), `Model 9: World Model` (`SURVIVE`), `Model 10: Adversarial` (`SURVIVE`).
- **Partial:** `DataDefectModel` (`PARTIAL`), `RegimeEncoder` (`PARTIAL`), `EikonalOperator` v1 (`PARTIAL`), `EikonalOperatorV2` (`PARTIAL`).
- **Historical / Dropped / Kill-Marginal:** `FireMAE` v1 (`DROPPED`, preserved), `Model 11: MAPPO` (`KILL/MARGINAL`), `S7: Distilled Policy` (`KILL/MARGINAL`).

## 2. Full Component Matrix

| Component & Version | Type | Training Status | Local Checkpoint Available | Inference Format (Local) | Regenerable Offline | Key Result vs Baseline | Test Status | Verdict | Main Limitation |
| --- | --- | --- | :---: | --- | :---: | --- | --- | :---: | --- |
| `FireMAE` v1.0.0 (`m1-data/ml`) | ML | Trained (historical) | Yes (`weights.pt`, `model.pt`, SHA-256 OK) | PyTorch / TorchScript CPU | Yes | Recon MSE `0.2093` vs train-mean `0.1991`; `0/3` probes @ `n=32` | M1-ml pytest PASS | **DROPPED** | Superseded by `FireMAE v2`; kept untouched for history. |
| `FireMAE v2` v2.0.0 (`m1-data/ml`) | ML | Trained (`simulated-trained`) | Yes (`weights.pt`, `model.pt`, SHA-256 OK) | PyTorch / TorchScript CPU (norm embedded) | Yes | 6-phys MSE `0.02312 ± 0.00038` vs TrainMean `0.23177` / VisibleMean `0.03105`; `2/3` @ `n=32`, `3/3` @ `n=128` | M1-ml pytest PASS | **KEPT** | Training-seed std across 48 shared synthetic scenarios; no ONNX. |
| `DataDefectModel` v1.0.0 (`m1-data/ml`) | ML | Trained (`simulated-trained`) | Yes (`weights.pt`, `model.pt`, SHA-256 OK) | PyTorch / TorchScript CPU | Yes | Clf macro-F1 `0.681` vs raster rule `0.6429` (`clean` F1=`0.000`); inpaint `0.1261` vs bilinear `0.1390`; `res_mismatch` `1.000`; unseen@3.0 `1.000` | M1-ml pytest PASS | **PARTIAL** | Clean-class false positives; classification dropped vs raster rule. |
| `RegimeEncoder` v1.0.0 (`m1-data/ml`) | ML | Trained (`simulated-trained`) | Yes (`weights.pt`, `model.pt`, SHA-256 OK) | PyTorch / TorchScript CPU | Yes | Aug ARI `0.934` vs km `0.470`; seed ARI `0.227` vs km `0.737`; true ARI `0.272` vs km `0.610`; shift `0.650` vs raw-LR `0.825` | M1-ml pytest PASS | **PARTIAL** | Trails k-means on seed/true ARI and raw-LR on shift; ECE `0.351`. |
| `FireNP` v1.0.0 (`m1-data/ml`) | ML | Trained (`simulated-trained`) | Yes (`weights.pt`, `model.pt`, SHA-256 OK) | PyTorch / TorchScript CPU | Yes | K=16 MAE `0.1635` vs const `0.2930` / Ridge `0.2146` / GBM `0.1691`; group-conformal task cov90 `0.8950 [0.8448, 0.9303]` | M1-ml pytest PASS | **KEPT** | Marginal task-level guarantee only; GBM/Ridge beat at K=32 & `x0.6` shift. |
| `m2-physics/py/engine.py` | Physics solver | N/A (analytical/numerical) | N/A | Pure Python stdlib | N/A | 1,024/1,024 RNG vectors match; 3/3 fixtures pass M4 `witness-validate` | M2 unittest 19/19 PASS | **VALIDATED** | Rust/WASM build unavailable locally (`cargo` missing). |
| `DiffEikonal` v1.0.0 (`m2-physics/ml`) | Physics (autograd) | N/A (no ML training) | N/A | PyTorch CPU autograd | N/A | Grad rel err `6.0e-05`; field cal `12.877 -> 1.426 min`; fireline saves `6.0/6.0` | M2-ml pytest PASS | **VALIDATED** | Soft-min bias `-0.134/-0.668/-2.005 min` at `tau=0.01/0.05/0.15`. |
| `EikonalOperator` v1.0.0 (`m2-physics/ml`) | ML | Trained (historical) | Yes (`weights.pt`, `model.pt`, SHA-256 OK) | PyTorch / TorchScript CPU | Yes | Test MAE `8.853 min` vs const `35.131 min`; `21.2x` speedup | M2-ml pytest PASS | **PARTIAL** | Above `2.5 min` target; preserved untouched. |
| `EikonalOperatorV2` v2.0.0 (`m2-physics/ml`) | ML | Trained (`simulated-trained`) | Yes (`weights.pt`, `model.pt`, SHA-256 OK) | PyTorch / TorchScript CPU (`ts_diff=0.0`) | Yes | Test MAE `3.657 min` vs v1 `8.853` / prior `5.769`; `32.05x` speedup | M2-ml pytest PASS | **PARTIAL** | Still above `2.5 min` target (`no-bar 2.995`, `bar 3.717 min`). |
| `PosteriorGenerator + SMC` v1.0.0 (`m2-physics/ml`) | ML + SMC inference | Trained (`simulated-trained`) | Yes (`weights.pt`, `model.pt`, SHA-256 OK) | PyTorch / TorchScript CPU | Yes | Toy Gaussian `mu_err=0.0128`, `ESS_ratio=0.710`; vs fair PF: IoU `0.8092` vs `0.6809`, MAE `0.0677` vs `0.1636`, cov90 `0.8965` | M2-ml pytest PASS | **KEPT** | Synthetic sensor noise; no ONNX; all-cloud retains uncertainty. |
| `Model 8: AlphaFire` v1.0.0 (`m3-decision/ml`) | ML | Regenerated offline (`.pt`) | Yes (`work/weights/alphafire.pt`, `192,397 B`) | PyTorch CPU (`.onnx` absent locally) | Yes (`.pt` only; 1.68s) | Regen eval `mean_J=0.2736` (hist `0.2736`) vs heuristic `22.7541`, `viol=0` | M3-ml subset PASS | **SURVIVE** | Local `.onnx` blocked (`onnx` missing); hash differs across torch 2.14 vs 2.10. |
| `Model 9: World Model` v1.0.0 (`m3-decision/ml`) | ML | Regenerated offline (`.pt`) | Yes (`work/weights/world_model.pt`, `80,892 B`) | PyTorch CPU (`.onnx` absent locally) | Yes (`.pt` only; 0.22s) | Regen eval `mean_J=0.5025` (hist `0.5025`) vs heuristic `22.7541`, `viol=0` | M3-ml subset PASS | **SURVIVE** | Local `.onnx` blocked (`onnx` missing); hash differs across torch 2.14 vs 2.10. |
| `Model 10: Adversarial` v1.0.0 (`m3-decision/ml`) | ML | Regenerated offline (`.pt`) | Yes (`work/weights/alphafire_adversarial.pt`, `193,773 B`) | PyTorch CPU (`.onnx` absent locally) | Yes (`.pt` only; 1.41s) | Regen stress `mean_J=45.1795` / `worst_J=133.7614` vs uniform `45.3206` / `134.1846` (hist `48.1414` vs `47.9281`), `viol=0` | M3-ml subset PASS | **SURVIVE** | Local `.onnx` blocked (`onnx` missing); hash differs across torch 2.14 vs 2.10. |
| `Model 11: MAPPO` v1.0.0 (`m3-decision/ml`) | ML | Regenerated offline (`.pt`) | Yes (`work/weights/mappo.pt`, `184,306 B`) | PyTorch CPU (`.onnx` absent locally) | Yes (`.pt` only; 0.77s) | Regen eval `mean_J=47.2901` (hist `27.966`) vs heuristic `22.7541`, `viol=0` | M3-ml subset PASS | **KILL/MARGINAL** | Unstable PPO across torch versions; comparison baseline only. |
| `S7: Distilled Policy` v1.0.0 (`m3-decision/ml`) | ML | Regenerated offline (`.pt`) | Yes (`work/weights/distilled_policy.pt`, `45,615 B`) | PyTorch CPU (`.onnx` absent locally) | Yes (`.pt` only; 0.13s) | Regen eval `mean_J=25.0096` (hist `26.3265`) vs teacher `0.2736`, `viol=0` | M3-ml subset PASS | **KILL/MARGINAL** | High regret vs AlphaFire teacher; local `.onnx` absent. |

## 3. M3 Missing-File Recovery Status (All 10 `MANIFEST.json` Entries)

- **Recovered offline as genuine PyTorch `.pt` checkpoints** (`m3-decision/ml/work/weights/regen_pt_manifest.json`, `config_hash` exact match `2582cb71c36f56e0...`, `reload_max_abs_diff = 0.0`):
  `alphafire.pt`, `world_model.pt`, `alphafire_adversarial.pt`, `mappo.pt`, `distilled_policy.pt`.
- **Historical SHA-256 note:** `m3-decision/ml/artifacts/MANIFEST.json` (tag `m3-ml2-v1.0`, Python `3.13.4` / `torch 2.10.0`) is preserved untouched. Regenerated `.pt` SHA-256s differ because of runtime version (`Python 3.11.9` / `torch 2.14.1+cpu`) and checkpoint metadata (`git_sha`, ZIP serialization).
- **Not regenerated locally (`onnx` missing offline):**
  `alphafire.onnx`, `world_model.onnx`, `alphafire_adversarial.onnx`, `mappo.onnx`, `distilled_policy.onnx`.
  Command to regenerate all 10 files (including ONNX parity) once `onnx` and `onnxscript` are installed:
  `python m3-decision/ml/tools/train_all.py --tier T0`

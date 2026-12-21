# `FIREMAE_RECOVERY_REPORT.md`

> **Status:** Isolated recovery experiment under `m1-data/ml/experiments/firemae_recovery/` (`simulated-trained`).
> **Original checkpoint preservation:** Original `artifacts/firemae/weights.pt` (`DROPPED`) and ALL other M1 model checkpoints/reports remain untouched.
> **Verdict:** **`KEPT` (candidate recovery; original `artifacts/firemae/` remains `DROPPED` pending integration decision)**

## 1. Root-Cause Diagnosis of Original `FireMAE` Failure

Diagnostic inspection of the original `FireMAE` (`artifacts/firemae/weights.pt`) and the training tensor distribution (`build_split_arrays`, `train`, `n=64`) revealed four compounding defects:

1. **Severe channel variance imbalance (10x spread):**
   - `wind_sin` (`std=0.6847`) and `wind_cos` (`std=0.7184`) dominated raw unnormalized MSE (~65% of loss), drowning out `elev_norm` (`std=0.3917`), `fuel_load` (`std=0.2544`), `m_dead` (`std=0.2483`), and `wind_speed_norm` (`std=0.2699`).
   - `fire_active` (`ch6`) is 98.1% zeros (`mean=0.0192`).
   - `obs_mask` (`ch7`) is temporally i.i.d. random clouds (`tm_ac=0.001`), injecting unlearnable noise into the reconstruction objective.
2. **Severe undertraining:** Original `run_firemae` ran only `6` epochs on `64` samples (`24` optimizer steps total) on a `307,072`-param Transformer — failing to beat `TrainMean` on 6 of 8 channels.
3. **Fake zero-padding in encoder instead of true asymmetric MAE:** Original `FireMAE` replaced masked tokens with zeros inside the encoder rather than dropping them before self-attention (wasting attention budget and introducing train-vs-inference distribution shift).
4. **No train-only per-channel standardization:** Targets and inputs lacked train-set z-score normalization, causing slow/biased optimization across channels.

Meanwhile, the dataset DOES carry strong learnable spatiotemporal structure: `elev_norm` (`sp_ac=0.991, tm_ac=1.000`), `fuel_load` (`sp_ac=0.964, tm_ac=1.000`), `m_dead` (`sp_ac=0.892, tm_ac=1.000`), `wind_*` (`sp_ac=1.000, tm_ac=0.965..0.992`), and `fire_active` (`sp_ac=0.669, tm_ac=0.761`).

## 2. Architecture & Training Changes (`firemae_v2.py`)

- **True asymmetric He et al. (2022) encoder:** Masked patch tokens are dropped strictly **before** encoder self-attention (`encode_visible`); learned `mask_token`s are inserted only at the decoder input.
- **Train-only standardization buffers (`chan_mean`, `chan_std`):** Fit exclusively on `x_train` (`set_train_norm(x_tr)`); never reads val or test.
- **Channel-balanced normalized reconstruction loss:** Computes MSE on z-scored continuous channels (+ optional `obs_channel_weight` for `ch7` and `fire_bce_weight=0.25` for `ch6`), denormalizing predictions back to raw scale for apples-to-apples reporting.
- **Expanded strictly disjoint corpus:** `train=160` (`100_000+`), `val=40` (`200_000+`), `test=48` (`300_000+`), verified zero scenario/seed overlap.
- **Optimizer & schedule:** `AdamW` (`weight_decay=1e-2`) with cosine LR decay and gradient clipping (`1.0`).

## 3. Validation-Only Controlled Sweep (Test Set Never Touched)

All 7 configurations evaluated on identical paired validation masks (`mask_ratio=0.60`):

| Config | Patch | `d / depth / dec` | `mr` | Loss | `obs_w` | Epochs | Params | Val 6-phys MSE | Val 7-cont MSE | Val TrainMean (phys) |
| --- | :---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_mr60_p3x8_e24` | `3x8x8` | `64/2/48x1` | `0.60` | raw | `1.0` | `24` | `269,888` | `0.04026` | `0.06143` | `0.22892` |
| `norm_mr60_p3x8_e32` | `3x8x8` | `64/2/64x2` | `0.60` | norm | `1.0` | `32` | `345,408` | `0.02532` | **`0.04862`** | `0.22858` |
| `norm_mr40_p3x8_e32` | `3x8x8` | `64/2/64x2` | `0.40` | norm | `0.0` | `32` | `345,408` | `0.02580` | `0.05862` | `0.22892` |
| `norm_mr60_p3x8_obs0_e32` | `3x8x8` | `64/2/64x2` | `0.60` | norm | `0.0` | `32` | `345,408` | `0.02506` | `0.05792` | `0.23001` |
| `norm_mr75_p3x8_obs0_e32` | `3x8x8` | `64/2/64x2` | `0.75` | norm | `0.0` | `32` | `345,408` | `0.02639` | `0.05940` | `0.22973` |
| **`norm_mr60_p3x8_med_obs0_e40`** | **`3x8x8`** | **`96/3/64x2`** | **`0.60`** | **norm** | **`0.0`** | **`40`** | **`559,392`** | **`0.02372`** | `0.05836` | `0.22917` |
| `norm_mr60_p2x8_obs0_e32` | `2x8x8` | `64/2/64x2` | `0.60` | norm | `0.0` | `32` | `279,360` | `0.02452` | `0.05738` | `0.22955` |

Selected winner (frozen strictly by **validation `phys_mse`**): **`norm_mr60_p3x8_med_obs0_e40`**.

## 4. Frozen Test-Set Results vs Baselines (3 Training Initializations on 48 Shared Held-Out Scenarios)

> **Statistical clarification:** Seeds `101, 202, 303` are **3 independent training initializations** evaluated on the **SAME 48 held-out test scenarios and fixed mask** (`te_mask`, `seed=4242`). Reported `±` std reflects **training-seed variance**, not test-dataset sampling variance. Normalization buffers (`chan_mean`, `chan_std`) are embedded inside `best_model.pt` and fit strictly on `x_train`.

All methods evaluated on the exact same masked test positions (`te_mask`, `n_test=48`, `mask_ratio=0.60`):

| Model / Baseline | 6-Physical-Ch MSE (↓) | 6-Physical-Ch RMSE (↓) | 7-Cont-Ch MSE (incl. random `obs_mask`) |
| --- | ---: | ---: | ---: |
| TrainMean (per-channel) | `0.23177` | `0.48142` | `0.22550` |
| Original `FireMAE` (`artifacts/firemae/weights.pt`) | `0.20832` | `0.45642` | `0.21044` |
| VisibleMean (same-sample visible patches) | `0.03105` | `0.17621` | **`0.05503`** |
| **`FireMAE v2` (frozen winner, 3-seed mean ± std)** | **`0.02312 ± 0.00038`** | **`0.15205`** | `0.05667 ± 0.00075` |

- **Improvement on 6-physical-channel MSE:** **-90.0%** vs `TrainMean`, **-88.9%** vs original `FireMAE`, and **-25.5%** vs `VisibleMean` (all 3 seeds beat every baseline).
- **Per-channel nuance (honest comparison vs `VisibleMean`):**
  - `FireMAE v2` strongly beats `VisibleMean` on `elev_norm` (`0.05135` vs `0.10464`, **-50.9%**) and edges it on `fuel_load` (`0.06166` vs `0.06575`) and `fire_active` (`0.01957` vs `0.02153`).
  - `VisibleMean` is slightly sharper on spatially uniform weather channels (`wind_speed_norm`: `0.00120` vs `0.00252`, `wind_sin`: `0.00387` vs `0.00777`, `wind_cos`: `0.00384` vs `0.00835`) and `m_dead` (`0.00697` vs `0.00706`).
  - Because `obs_w=0.0`, `v2` did not fit the random cloud mask (`obs_mask` `0.25796`), making 7-cont-ch MSE slightly above `VisibleMean` (`0.05667` vs `0.05503`).
- **By regime (6-physical MSE):** `calm_mild=0.01947`, `extreme_wind=0.02114`, `moderate_dry=0.02531`, `wet_night=0.02656`.

## 5. Downstream Frozen Probes (All 3 Seeds, `n_labeled in {32, 64, 128}`)

| Seed | `n_labeled` | Burned MAE (`raw` → `v2`) | Arrival MAE (`raw` → `v2`) | Regime Acc (`raw` → `v2`) | Wins / 3 |
| ---: | ---: | --- | --- | --- | :---: |
| `101` | `32` | `3.9642` → **`3.0640`** | **`0.6503`** → `0.9184` | `0.6042` → **`0.9792`** | **`2/3`** |
| `202` | `32` | `3.9642` → **`3.3556`** | **`0.6503`** → `0.8728` | `0.6042` → **`0.9792`** | **`2/3`** |
| `303` | `32` | `3.9642` → **`3.4606`** | **`0.6503`** → `0.8060` | `0.6042` → **`0.9792`** | **`2/3`** |
| `101` | `64` | `3.7558` → **`2.5435`** | **`0.6481`** → `0.7381` | `0.8333` → **`0.9792`** | **`2/3`** |
| `202` | `64` | `3.7558` → **`2.9074`** | **`0.6481`** → `0.7856` | `0.8333` → **`0.9792`** | **`2/3`** |
| `303` | `64` | `3.7558` → **`2.9085`** | **`0.6481`** → `0.7530` | `0.8333` → **`0.9583`** | **`2/3`** |
| `101` | `128` | `3.6860` → **`2.1331`** | `0.5977` → **`0.5765`** | `0.8125` → **`1.0000`** | **`3/3`** |
| `202` | `128` | `3.6860` → **`2.4444`** | `0.5977` → **`0.5681`** | `0.8125` → **`1.0000`** | **`3/3`** |
| `303` | `128` | `3.6860` → **`2.3377`** | `0.5977` → **`0.5813`** | `0.8125` → **`0.9792`** | **`3/3`** |

## 6. Export Parity & Saved Artifacts (`experiments/firemae_recovery/artifacts/`)

- `best_model.pt`, `best_torchscript.pt` (TorchScript CPU `max_abs_diff=2.38e-07`, `ok=True`; `onnx_exported=False` due to missing `onnx`/`onnxscript` offline)
- `sweep_results.json`, `test_results.json`, `model_card.md`, `checksums.sha256`
- `training_curves.png`, `reconstruction_comparison.png`, `per_channel_error.png`, `downstream_probes.png`

## 7. Remaining Limitations

- All data are synthetic (`simulated-trained`); no real wildfire event validation exists yet.
- At `n_labeled=32` and `64`, frozen probes still trail raw summary features on arrival-time regression (`0.806–0.918` vs `0.650`), catching up only at `n_labeled=128` (`0.568–0.581` vs `0.598`).
- Full `T0` (5–15M) and `T1` (30–100M) capacities were not trained on this CPU-only host; the recovery winner has `559,392` parameters.
- `obs_w=0.0` trades off `obs_mask` reconstruction (`0.25796`); if joint `obs_mask` reconstruction is needed, `norm_mr60_p3x8_e32` (`obs_w=1.0`, val `cont_mse=0.04862`) is the runner-up.

# KAIROS_MODEL_PERFORMANCE_REPORT.md

> **Provenance:** All ML metrics are **`simulated-trained`**; numerical solvers are **`physics-validated`**. Zero real-world wildfire event validation exists yet.

## 1. Unified Model Performance Table

| Member | Model | Params | CPU Latency | Key Metric vs Baseline | Verdict |
| --- | --- | ---: | ---: | --- | :---: |
| **M1** | `FireMAE` (v1) | `307,072` | `13.07 ms` *(TS)* | Recon MSE `0.2093` vs train-mean `0.1991`; `0/3` probes @ `n=32` | **`DROPPED`** |
| **M1** | `FireMAE v2` (promoted) | `559,392` | `1.14 ms` *(eager)* | 6-phys MSE **`0.02312 ± 0.00038`** *(3 train seeds, 48 shared test scenarios)* vs TrainMean `0.23177`, Orig `0.20832`, VisibleMean `0.03105`; wins `2/3`@32, `3/3`@128 | **`KEPT`** |
| **M1** | `DataDefectModel` | `119,580` | `0.78 ms` *(eager)* | Raster-only clf `0.681` vs rule `0.643` (`clean` `0.000`; oracle `0.810`); inpaint `0.1261` vs bilinear `0.1390`; `res_mismatch` `1.000`; unseen@3.0 `1.000` | **`PARTIAL`** |
| **M1** | `RegimeEncoder` | `19,832` | `4.51 ms` *(TS)* | Aug ARI **`0.934` vs km `0.470`**; seed ARI `0.227` vs km `0.737`; true ARI `0.272` vs km `0.610`; probe `0.975` vs raw-LR `0.975`; shift `0.650` vs raw-LR `0.825`; ECE `0.351` | **`PARTIAL`** |
| **M1** | `FireNP` | `26,882` | `0.43 ms` *(eager)* | `K=16` (200 tasks, 5 seeds): MAE `0.1635` vs const `0.2930`, Ridge `0.2146`, GBM `0.1691`; group-conformal task-simul cov90 **`0.8950 [0.8448, 0.9303]`** (width `1.0044`) | **`KEPT`** |
| **M2** | `DiffEikonal` (Model 6) | — | — | Grad rel err **`6.0e-05`**; `tau=0.01→0.15` bias explains 1D cal gap (`err 0.021→0.118`); 196-param field cal `12.877→1.426m`; fireline saves `6/6` assets | **`VALIDATED`** |
| **M2** | `EikonalOperator` v1 (Model 5) | `186,081` | `21.2×` Dijkstra | Test MAE `8.853m` (`RMSE 12.766m`) vs const `35.131m`; TorchScript diff `0.0` | **`PARTIAL`** |
| **M2** | `EikonalOperator` v2 (Model 5, residual) | `267,577` | **`32.05×` Dijkstra** | Test MAE **`3.657m`** (`no_bar=2.995m`, `bar=3.717m`) vs v1 `8.853m` (**-58.7%**) vs aniso prior `5.769m` (**-36.6%**); TorchScript diff `0.0` | **`PARTIAL`** |
| **M3** | `Model 8: AlphaFire` | `12,554` | — *(CPU `.pt`)* | Regen eval `mean_J=0.2736` (hist `0.2736`) vs heuristic `22.7541`, `viol=0` | **`SURVIVE`** |
| **M3** | `Model 9: World Model` | `4,045` | — *(CPU `.pt`)* | Regen eval `mean_J=0.5025` (hist `0.5025`) vs heuristic `22.7541`, `viol=0` | **`SURVIVE`** |
| **M3** | `Model 10: Adversarial` | `12,554` | — *(CPU `.pt`)* | Regen stress `45.1795` / worst `133.7614` vs uniform `45.3206` / `134.1846` (hist `48.1414` vs `47.9281`), `viol=0` | **`SURVIVE`** |
| **M3** | `Model 11: MAPPO` | `12,290` | — *(CPU `.pt`)* | Regen eval `mean_J=47.2901` (hist `27.966`) vs heuristic `22.7541`, `viol=0` | **`KILL/MARGINAL`** |
| **M3** | `S7: Distilled Policy` | `2,017` | — *(CPU `.pt`)* | Regen eval `mean_J=25.0096` (hist `26.3265`) vs teacher `0.2736`, `viol=0` | **`KILL/MARGINAL`** |
| **M2** | `PosteriorGenerator` + SMC (Model 7) | `15,653` | `3.99 ms` *(4s, 8st)* | Exact Gaussian toy: `mu_err=0.0128`, `var_err=0.0021`, `ESS=0.710`. **Vs FAIR-prior PF:** IoU **`0.8092` vs `0.6809`**, MAE **`0.0677` vs `0.1636`**, cov90 `0.8965` | **`KEPT`** |

## 2. Deep-Dive Highlights

- **`EikonalOperatorV2` error analysis:** Residual physics anchoring (`relu(T_base + delta_T)`) cut test MAE by **58.7%** (`8.853 → 3.657m`) at **`32.05×` CPU speedup**, still slightly above the `2.5m` target (`no_bar=2.995m`, `bar=3.717m`). Operational boundary: use as a **fast screening/ranking surrogate**; exact Dijkstra remains authoritative for dispatch and safety decisions.
- **`DiffEikonal` 1D calibration discrepancy explained:** Soft-min Boltzmann relaxation introduces a negative arrival-time bias (`-2.005m` @ `tau=0.15`, `-0.668m` @ `tau=0.05`, `-0.134m` @ `tau=0.01`), causing GD to underestimate the scalar ROS multiplier (`1.332 → 1.393 → 1.429` vs true `1.450`). In high-D (196 heterogeneous ROS params), GD excels (`12.877 → 1.426m` in 25 steps).
- **`PosteriorGenerator` + SMC fair-prior audit:** Replacing the uninformed prior baseline (`IoU=0.2106`) with a spatially interpolated fair-prior PF raised the baseline to `IoU=0.6809` (`MAE=0.1636`); `SMC + Model 7` **still beats the fair baseline decisively** (`IoU=0.8092`, `MAE=0.0677`, `cov90=0.8965`).

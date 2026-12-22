# SURVIVAL TABLE — `m2-physics/ml`

> **Provenance:** `simulated-trained` (ML models 5 & 7) and `physics-validated` (Model 6 & SMC).

| Component | Version | Verdict | Key Evidence |
| --- | :---: | :---: | --- |
| `DiffEikonal` (Model 6) | `1.0.0` | **VALIDATED** | grad rel err `6e-05`; `tau=0.01/0.05/0.15` bias explains 1D cal gap (`err 0.021/0.057/0.118`); 196-param cal `12.88→1.43m`; line saved `6.0/6.0`. |
| `EikonalOperator` (Model 5) | `1.0.0` | **PARTIAL** | MAE `8.85m` vs const `35.13m`; `21.2×` CPU speedup (preserved untouched). |
| `EikonalOperatorV2` (Model 5, residual) | `2.0.0` | **PARTIAL** | MAE **`3.66m`** (`no_bar=3.00m`, `bar=3.72m`) vs v1 `8.85m` vs aniso prior `5.77m`; **`32.05×` CPU speedup**; above `2.5m` target (screening surrogate only). |
| `PosteriorGenerator + SMC` (Model 7) | `1.0.0` | **PARTIAL (NEEDS RERUN)** | Toy `mu_err=0.0128`, `var_err=0.0021`. Prior table reported `IoU 0.809 vs 0.681`, `MAE 0.068 vs 0.164`, `cov90 0.897` — **RECONCILED NOTE:** `run_defensive_smc` previously omitted `-log q(x)` importance correction and padded `cov90` by `±0.05`; fixed in `smc.py` and flagged for rerun against a non-white-noise baseline. |

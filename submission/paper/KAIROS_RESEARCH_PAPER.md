# KAIROS: An Evidence-Scoped Wildfire Digital Twin for Uncertainty-Aware Fire-State Inference and Risk-Aware Response Planning

**Project Repository:** `KAIROS` (`kairos/rigor-gap-gates`, base integration commit `4ef412866947eb9f3f42ffb592c08b6ca7c7f0d2`)  
**Frozen Contract:** `contracts/CONTRACT_v0.1.md`  
**Manuscript Status:** Complete Final Submission Draft (Offline Reproducible, Zero Unverified Citations)

---

## 1. Abstract

Operational wildfire state at the spatial and temporal resolution required for containment and dispatch planning is rarely directly observable. Available satellite imagery, active-fire detections, meteorological forecasts, and surface station logs are incomplete, delayed, noisy, and mismatched in resolution. Treating a single deterministic segmentation map or uncalibrated forecast as ground truth conceals uncertainty and induces brittle resource-allocation decisions. We present **KAIROS**, an offline-capable, contract-governed, seven-layer evidence-scoped wildfire digital twin that explicitly separates (i) provenance-tagged data ingestion, (ii) observation and evidence extraction, (iii) hidden fine-grid fire-state posterior inference, (iv) audited physics-based fire propagation, (v) risk-aware bottleneck planning, (vi) information-aware dispatch, and (vii) counterfactual accountability and rigor auditing. Across the unified repository, simulated-trained ML components are strictly gated behind physics invariants, provenance labels, and `CONTRACT_v0.1`. We evaluate component-level real-data performance on four public datasets: **Sen2Fire** (`127` patches, `scene4` unseen study area), **EO4Wildfires** (`327` real event cubes, `40` naturally missing Sentinel-1 SAR), **USDA FPA-FOD 7th Ed.** (`33,600` unbiased records, 1992–2024), **NOAA ISD paired with Open-Meteo Previous Runs** (`41,515` fixed-lead hourly pairs across 24 US stations), and **NOAA GEFS v12 GRIB2** (`361` verified 5-member seasonal ensemble cases). On Sen2Fire (13ch), a multispectral `SegFormerMiT` achieves mean `PR-AUC = 0.2308 ± 0.0902` (`4.08×` prevalence) and `F1 = 0.3383` versus U-Net `0.1680` / `0.1525`. On EO4Wildfires, `MultimodalFusionNet` cross-attention achieves the highest 3-seed mean `PR-AUC = 0.7443 ± 0.0038` while modality dropout recovers `+0.0208` `PR-AUC` under simulated optical occlusion. On GEFS v12, 5-member forecasts exhibit severe underdispersion (`spread/skill = 0.128–0.349`) and cold bias in `2t` (right-skewed rank histogram, `obs > max member`), motivating calibrated residual uncertainty (`P6_n3_weather_v2` GP LOSO `spread/skill = 0.89–0.97`). We report negative findings openly (including `FireMAE v1`, `swin_tiny_seg`, `convnext_tiny_seg`, `gated_fusion`, `MAPPO`, and FPA-FOD geographic shift) and state clearly that current public datasets validate observation and weather sub-components rather than real-world dynamic fine-grid fire-spread forecasting.

## 2. Keywords

Wildfire digital twin; partial observability; data provenance; multispectral segmentation; multimodal fusion; sequential Monte Carlo; differentiable eikonal physics; ensemble calibration; risk-aware planning; counterfactual credit.

## 3. Introduction

Wildfire management demands rapid spatial decisions—where to construct firelines, when to deploy suppression resources, and where to task reconnaissance—under severe partial observability. Satellite platforms provide intermittent overpasses with varying spectral coverage, aerosol attenuation, cloud masking, and coarse thermal footprints; numerical weather prediction (NWP) grids smooth local terrain winds and suffer systematic moisture and temperature biases. Yet many wildfire machine-learning systems collapse these heterogeneous inputs into a single deterministic raster mask or point prediction and pass it downstream as if it were ground truth.

KAIROS addresses this architectural mismatch through **evidence scoping**: every array carries an explicit provenance tag (`observed`, `derived`, `forecast`, or `simulated`), missing or cloud-masked pixels are **never** encoded as no-fire labels (`mask == 0`), learned models propose or guide inference without bypassing physics invariants, and planning optimizes under posterior arrival-time uncertainty rather than a single point estimate.

## 4. Problem Formulation

Let a study domain be discretized on a north-up (`row 0 = north`) C-contiguous grid of shape `(rows, cols)` with cell spacing `cell_m` and step size `dt_min`, configured strictly via `Scenario.json` (`CONTRACT_v0.1.md`). At tick $t$:

- The true latent fire state $X_t$ comprises discrete cell states $s \in \{0\text{ unburned}, 1\text{ burning}, 2\text{ burned}, 3\text{ contained}, 4\text{ non-burnable}\}$, continuous arrival time `arrival_min`, burnout time, suppression state $[0,1]$, ROS multiplier, moisture boost, and remaining fuel.
- Decisions observe only coarse, delayed, and masked measurements $O_t = \mathcal{H}(X_{t-\ell}, \text{sensor\_cfg})$, where unobserved entries satisfy `mask == 0`.
- A response policy selects per-unit actions $a_t \in \{\text{move}, \text{build\_line}, \text{drop}, \text{direct\_attack}, \text{observe}, \text{hold}\}$ subject to travel, speed, water, cooldown, intensity, and line-construction constraints, evaluated via common random numbers (CRN) on objective $J$ combining burned area, containment time, asset loss, and resource cost.

The central scientific problem is **evidence-scoped sequential decision-making under scale-bridged partial observability**: inferring calibrated posterior distributions over $X_t$ from incomplete, multi-resolution evidence and propagating them through an audited stochastic physics model for risk-aware planning and accountable dispatch.

## 5. Related Work

The repository's verified prior-art reviews (`m1-data/ml/PRIOR_ART.md`, `m2-physics/ml/PRIOR_ART.md`, and public-dataset metadata) ground KAIROS in the following published methods:

- **Dense spatial segmentation & masked self-supervision:** U-Net (Ronneberger, Fischer, & Brox, 2015) provides the canonical encoder-decoder baseline for biomedical and remote-sensing segmentation; Masked Autoencoders (He et al., 2022) motivate asymmetric patch-tokenized masked reconstruction adapted in `FireMAE` to 3D spatiotemporal wildfire state tensors with sensor-footprint masking.
- **Time-series & conditional neural processes:** TS2Vec (Yue et al., 2022) informs contrastive temporal representation learning in `RegimeEncoder`; Attentive Neural Processes (Kim et al., 2019) underpin `FireNP` for zero-gradient in-context adaptation of ROS multipliers with predictive uncertainty.
- **Real public wildfire datasets:** **EO4WildFires** (Sykas, Zografakis, & Demestichas, 2024) pairs Sentinel-1 SAR, Sentinel-2 multispectral imagery, NASA POWER meteorology, and EFFIS burned masks across 31,730 events (2018–2022). **Sen2Fire** (Xu, Berg, & Haglund, 2024) provides 2,466 13-channel Sentinel-2 + Sentinel-5P aerosol patches with MODIS-derived active-fire labels across four study areas.
- **Physics & numerical solvers:** Minimum travel time (MTT) / anisotropic Dijkstra propagation forms the authoritative reference baseline (`m2-physics/spec/physics.md`), complemented by soft-min differentiable eikonal relaxation (`DiffEikonal`), residual neural operator screening (`EikonalOperatorV2`), and defensive-mixture Feynman-Kac sequential Monte Carlo (`smc.py`).

*Scope note on citations:* Only references directly verified in repository records are cited above; no unverified arXiv identifiers or DOIs are included.

## 6. Research Gap and Motivation

Existing components in the reviewed literature typically solve isolated tasks—static burned-area mapping, active-fire pixel detection, weather post-processing, or deterministic fire-growth simulation—without enforcing a single contract spanning observation masks, provenance, posterior state estimation, physics feasibility, dispatch economics, and counterfactual evaluation. Specifically, our gap-gate audit (`docs/rigor/KAIROS_RIGOR_AND_GAP_GATE_REPORT.md`) tested four candidate deep-learning gaps (`N1–N4`) before training:

- **N1 (Residual spread forecaster):** `BLOCKED` (real time-stamped perimeter progression sequences are absent; static endpoint masks cannot validate arrival-time dynamics).
- **N2 (Fast posterior sampler distillation):** **`KILL`** (measured real `PosteriorGenerator` + SMC warm P95 latency is `19.97 ms ≤ 40.0 ms` T0 CPU budget — distillation is unnecessary).
- **N3 (Calibrated forecast-error ensemble):** Initially `BLOCKED` on 0 real pairs; advanced in Phases 3–4 to a **`VALIDATED DETERMINISTIC PILOT`** (`41,515` fixed-lead pairs, `24` stations) plus a 5-member, 3-season GEFS v12 GRIB2 verification (`361` cases).
- **N4 (Latent suppression deconfounding):** `BLOCKED` (no real operational suppression/response logs exist).
- **N5 (Deployment & fallback audit):** Audited (`14` registry entries; pure-stdlib physics-only fallback passes `19/19` tests with zero ML weights).

## 7. KAIROS System Architecture

KAIROS enforces a strict **seven-layer contract-governed architecture** (see `submission/architecture/kairos_7layer_architecture.png` and `kairos_data_inference_flow.png`):

1. **Layer 1 — Evidence & Data Provenance (`m1-data/`):** Ingests `Landscape.npz`, `Weather.npz`, and `Scenario.json` with per-layer source, native resolution, timestamp, quality, and tag in `{observed, derived, forecast, simulated}`. Wind direction is converted once at load to `wind_to_deg = (from + 180) mod 360`.
2. **Layer 2 — Observation & Evidence Extraction (`m1-data/ml/`, `scripts/public_data/`):** Applies `observe(fine_active_mask, t_min, sensor_cfg) -> Observation.json` preserving `mask == 0` as unobserved. Houses research-stage defect detection (`DataDefectModel`), representation learning (`FireMAE v2`, `RegimeEncoder`), real-satellite segmentation (`SegFormerMiT`, `MultimodalFusionNet`), and weather residual modeling (`P6 GP/LGB`).
3. **Layer 3 — Hidden Fire-State Inference (`m2-physics/ml/`):** Scale-bridge inference via defensive-mixture SMC (`smc.py`) guided by `PosteriorGenerator` (Model 7), outputting `ArrivalFields.npz` (`p20_min`, `p50_min`, `p80_min`, `burn_prob`).
4. **Layer 4 — Physics-Based Fire Propagation (`m2-physics/py/`):** Pure-stdlib deterministic reference engine (`engine.py`, `spec/physics.md`) with counter-based SplitMix64 RNG (`spec/rng.md`, `1,024/1,024` golden vectors verified across M2 and M3). `DiffEikonal` supports differentiable calibration; `EikonalOperatorV2` serves **only** as a fast screening surrogate (`32.05×` Dijkstra speedup).
5. **Layer 5 — Risk-Aware Planning (`m3-decision/`):** Min-cut and bottleneck fireline planning (`witness-cut` / `witness_m3`), time-feasible construction against `p20/p50/p80` arrival uncertainty, intensity constraints, CVaR-aware objective, and time-dependent reachability (`rigor/reachability.py`).
6. **Layer 6 — Information-Aware Dispatch (`m3-decision/`, `rigor/voi.py`):** Action primitives (`move`, `build_line`, `drop`, `direct_attack`, `observe`, `hold`), value-of-information tasking, congestion pricing, and simulated-trained policy baselines (`AlphaFire`, `WorldModel`, `Adversarial` marked `SURVIVE`; `MAPPO` and `Distilled` marked `KILL/MARGINAL`).
7. **Layer 7 — Accountability & Evaluation (`m4-platform/`, `rigor/`):** Contract validator (`witness-validate`), CRN paired evaluation harness, Canvas 2D zero-network UI, self-contained `replay.html`, twist drills, and eight rigor modules (Section 17).

## 8. Data Sources and Provenance

| Dataset | License | Provenance | Actual Count (Splits) | Target Semantics & Caveats |
|---|---|---|---|---|
| **Sen2Fire** (Xu et al., 2024) | `CC BY 4.0` | `observed` (S2/S5P) + `derived` (MODIS) | **`127` patches** (`78` train `scene1+2`, `25` val `scene3`, `24` test `scene4`; `8/4/5` pos) | Active-fire mask (`5.15%` of `2,466` archive); `0.0%` nodata; separate `aerosol` key concatenated as ch 13 |
| **EO4WildFires** (Sykas et al., 2024) | `CC BY-SA 4.0` | `observed` (S1/S2) + NASA POWER + `derived` (EFFIS) | **`327` events** (`206` train, `55` val, `66` test; `40` missing S1) | Static post-fire `burned_mask` (`1.03%` of `31,730` archive); `NaN -> 0.0` per official `eo4wildfires.py` |
| **FPA-FOD 7th Ed.** (USDA FS) | US Gov Public Domain | `observed` ignition records | **`33,600` records** (`22,400` train `1992–2017`, `4,800` val `2018–2020`, `6,400` test `2021–2024`) | Unbiased 16-stratum offset sampling across 21 yrs, 52 states (`DOY q50=160`); retrospective final size only |
| **NOAA ISD + Open-Meteo Previous Runs** | Mixed: **PD + `CC BY 4.0`** | `observed` paired w/ fixed-lead `forecast` | **`41,515` hourly pairs** (`24` stations, `7` US regions, months `[1,7,9,10]`) | Fixed leads `day1/2/3`; Open-Meteo attribution required (NOT wholly public domain) |
| **NOAA GEFS v12 GRIB2** | US Gov Public Domain | `forecast` (5-member ensemble) | **`361` verified cases** (`3` dates × `2` leads × `5` mem, `30/30` files) | Decoded via `eccodes 2.50.1` against 24 ISD stations (`5/31` members, `3` dates) |
| **KAIROS Synthetic Corpora** | Internal | `simulated` | M1/M2/M3 generated corpora | Clearly tagged `simulated-trained`; reserved `data/external_user_dataset/` untouched |

*Sen2Fire manifest reconciliation:* `smoke_manifest.json` (`4`) + `pilot52_manifest.json` (`52`, zero overlap) = `56` Phase 3 unique patches; `phase4_expand_manifest.json` (`72`) shared exactly **one** patch (`scene4/scene_4_patch_15_12.npz`, recorded as `status="cached"`) with `pilot52_manifest.json`, yielding **`56 + 72 − 1 = 127` unique CRC32-verified patches** (`submission/manifests/sen2fire_reconciliation.json`).

## 9. Observation and Evidence Extraction

To preserve physical meaning across heterogeneous sensors, Phase 4 architectures use a dedicated **`SpectralStem`** (`1×1` spectral mixer + patchify convolution + `LayerNorm2d`) instead of discarding channels to fit RGB stems. On EO4Wildfires, Sentinel-1 GRD (Ascending + Descending, 6ch) and Sentinel-2A (6ch) pass through separate modality encoders (`ModalityEncoder`) gated by explicit per-sample binary availability masks (`has_s1`, `has_s2`) so the `40/327` (`12.2%`) real events lacking Sentinel-1 SAR never inject fabricated zeros. In Phase 4, five architectures were trained offline from scratch on CPU (`pretrained_weights=False`): `UNetBaseline` (`484K`), `SegFormerMiT` (`824K`), `SwinSegNet` (`1.05M`), `ConvNeXtSeg` (`1.01M`), and `MultimodalFusionNet` (`118K–288K`, six fusion modes + optional modality dropout + 1D-CNN NASA POWER `9×31` weather FiLM).

## 10. Hidden-State and Posterior Inference

Rather than converting observations into one brittle map, `m2-physics/ml/` combines a conditional rectified flow-matching **`PosteriorGenerator` (Model 7, `15,653` params)** with a **defensive-mixture Feynman-Kac SMC particle filter** (`smc.py`). Guidance operates strictly on observed cells (`mask == 1`). On a fair-prior audit against spatially interpolated particle filtering, `SMC + Model 7` improved `IoU` from **`0.6809` to `0.8092`** and cut `MAE` from **`0.1636` to `0.0677`** (`cov90 = 0.8965`). Conformal prediction wraps event/task-level scores (`FireNP` group-level split conformal `cov90 = 0.8950 [0.8448, 0.9303]` on 200 simulated tasks; `rigor/conformal_posterior.py`).

## 11. Fire Propagation Engines

The authoritative reference engine (`m2-physics/py/engine.py`) implements approved `m2-physics/spec/physics.md` and counter-based SplitMix64 `spec/rng.md` (`1,024/1,024` golden vectors matched identically between M2 and M3 after integration fix `noise(42,1,2,3) == 7251016025068861108`). `DiffEikonal` (Model 6) provides PyTorch autograd through soft-min Boltzmann arrival relaxation (`grad rel err = 6.0e-05`; 196-parameter field calibration `12.877 → 1.426 m`; documented soft-min negative bias explains the 1D calibration offset). `EikonalOperatorV2` (Model 5, residual `relu(T_base + ΔT)`) cuts test MAE by `58.7%` vs v1 (`8.853 → 3.657 m`) at **`32.05×` Dijkstra CPU speedup**, but remains above the `2.5 m` target and is restricted to fast screening—never safety-critical dispatch.

## 12. Risk-Aware Planning

`m3-decision/` converts `ArrivalFields.npz` minutes to internal seconds cleanly (`contract_v01.py`) and computes time-feasible line placement via min-cut/bottleneck formulations (`witness-cut` / Python fallback), incorporating slope/travel rules, intensity limits, and CVaR-oriented risk penalties. `rigor/reachability.py` extends pathing with fire-arrival safety margins and emits JSON overlays matching an exhaustive Bellman-Ford reference identically.

## 13. Information-Aware Dispatch

Dispatch executes contract action primitives (`move`, `build_line`, `drop`, `direct_attack`, `observe`, `hold`). `rigor/voi.py` measures decision-unit value of information (blocking future-data leakage `t_avail > t_dec` and returning `0.0` for uninformative sensors). Among simulated-trained ML dispatch baselines (`m3-decision/ml/`), `Model 8: AlphaFire` (`mean_J = 0.2736`), `Model 9: World Model` (`0.5025`), and `Model 10: Adversarial` (`stress 45.18` vs uniform `45.32`) earned `SURVIVE` (`viol = 0`), while `Model 11: MAPPO` (`47.29`) and `S7: Distilled Policy` (`25.01`) were honestly marked `KILL/MARGINAL`.

## 14. Experimental Setup

- **Hardware:** `Intel Core 7 240H` CPU, `16.87 GB` RAM (`1.89 GB` free at Phase 4 start), `108.35 GiB` disk free. A physical `NVIDIA GeForce RTX 5050 Laptop GPU` (`8,151 MiB`, driver `610.74`) is present, but system Python runs `torch 2.14.1+cpu` (`cuda=False`); CUDA wheel installation (`2.86 GB`) was deferred due to slow initial link bandwidth. All reported experiments ran on **CPU**.
- **Validation hygiene:** Strict scene/event/temporal/station separation (`0` overlap verified in manifests), train-only normalization statistics, validation-only threshold selection, multi-seed reporting (`3` seeds for main comparisons), and **group-level bootstrap 95% CIs** (patch-level on Sen2Fire, event-level on EO4Wildfires, station-level on P6 Weather, year×region block-level on FPA-FOD v2).
- **Reproducible artifacts:** `53/53` Phase 4 checkpoints and `7/7` Phase 3 satellite checkpoints passed SHA-256 verification; `5/5` Phase 4 architecture families passed deterministic reload inference checks.

## 15. Results

### 15.1 P2 — Sen2Fire Active-Fire Segmentation (`127` Patches, `scene4` Test, `128×128` CPU)

| Architecture / Mode | Ch | Params | Seeds | Test PR-AUC (mean ± std) | ROC-AUC | F1 (val th) | IoU | Brier | Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Constant prevalence | — | — | — | `0.05659` | `0.50000` | `0.0000` | `0.0000` | `0.05427` | — |
| **`segformer_mit_b0` (`13ch`)** | 13 | `824,161` | 3 | **`0.23084 ± 0.09021`** | `0.74237` | **`0.33826`** | **`0.21107`** | **`0.08373`** | `13.6 ms` |
| `unet_baseline` (`13ch`) | 13 | `484,177` | 3 | `0.16798 ± 0.12802` | `0.66128` | `0.15254` | `0.09599` | `0.21462` | `7.4 ms` |
| `convnext_tiny_seg` (`13ch`) | 13 | `1,005,945` | 3 | `0.14049 ± 0.05554` | `0.73720` | `0.12360` | `0.06648` | `0.12591` | `11.8 ms` |
| `swin_tiny_seg` (`13ch`) | 13 | `1,048,989` | 3 | `0.08376 ± 0.03160` | `0.55546` | `0.08239` | `0.04355` | `0.09621` | `16.6 ms` |
| `segformer_mit_b0` (`s2_12ch`) | 12 | `824,137` | 2 | `0.13922 ± 0.02510` | **`0.75216`** | `0.17401` | `0.09582` | `0.08795` | `5.0 ms` |
| `segformer_mit_b0` (`rgb`) | 3 | `823,921` | 2 | `0.13462 ± 0.02666` | `0.57798` | `0.11474` | `0.06086` | `0.10256` | `4.6 ms` |
| `unet_baseline` (`rgb`) | 3 | `482,737` | 2 | `0.06105 ± 0.00125` | `0.52200` | `0.01636` | `0.00829` | `0.21743` | `9.2 ms` |
| `unet_baseline` (`s2_12ch`) | 12 | `484,033` | 2 | `0.05303 ± 0.00796` | `0.44889` | `0.01558` | `0.00786` | `0.21673` | `10.3 ms` |

*Note:* Phase 3 (`56` patches, `256×256`, 1 seed) and Phase 4 (`127` patches, `128×128`, 3 seeds) differ in patch count and resolution and are **not** directly equated as architecture-only gains.

### 15.2 P1 — EO4Wildfires Burned-Area Fusion (`327` Events, `66` Test, `64×64` CPU, 3 Seeds)

| Model / Fusion Mode | Params | Clean PR-AUC (mean ± std) | ROC-AUC | F1 | Event Macro F1 | Optical Dropped PR | SAR Dropped PR |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`cross_attention`** | `255,457` | **`0.74426 ± 0.00376`** | **`0.75801`** | **`0.72079`** | `0.69720` | `0.68109` | `0.70436` |
| `late_fusion` | `235,586` | `0.73962 ± 0.00614` | `0.75359` | `0.71710` | `0.69609` | `0.68956` | `0.68860` |
| `cross_attn_wx_film` | `270,881` | `0.73167 ± 0.00402` | `0.75116` | `0.71598` | `0.69548` | `0.68911` | `0.70560` |
| `cross_attn_moddrop` | `255,457` | `0.72719 ± 0.00347` | `0.74797` | `0.71527` | `0.69475` | **`0.70186`** | `0.70557` |
| `segformer_mit_b0` | `824,137` | `0.72661 ± 0.00472` | `0.74911` | `0.71808` | **`0.70041`** | **`0.70913`** | `0.71783` |
| `early_concat` | `118,657` | `0.72554 ± 0.00425` | `0.74719` | `0.71532` | `0.69471` | `0.70269` | `0.71705` |
| `swin_tiny_seg` | `1,048,965` | `0.72319 ± 0.01112` | `0.74637` | `0.71575` | `0.69773` | `0.68603` | `0.71770` |
| `convnext_tiny_seg` | `1,005,921` | `0.72138 ± 0.01001` | `0.74230` | `0.71325` | `0.69474` | `0.69484` | **`0.72092`** |
| `gated_fusion` | `287,521` | `0.72033 ± 0.01912` | `0.74144` | `0.71253` | `0.69046` | `0.68169` | `0.68620` |
| `optical_only` (S2 6ch) | `117,793` | `0.71668 ± 0.00657` | `0.74526` | `0.71603` | `0.69734` | `0.71668`* | `0.71668`* |
| `sar_only` (S1 6ch) | `117,793` | `0.69846 ± 0.00776` | `0.73857` | `0.71248` | `0.69140` | `0.69846`* | `0.69846`* |

*\*Unimodal baselines only consume their own sensor. Event-level 95% bootstrap CIs (`n=66`) overlap modestly between `cross_attention` and `early_concat`; cross-attention wins on all 3 seeds but statistical significance at `α=0.05` is not claimed.*

### 15.3 P5 — FPA-FOD v2 Retrospective Final Fire Size (`33,600` Unbiased Records, Non-DL GBDT)

Correcting `P5_pilot_v1`'s `90%` Jan–Feb ordering bias (`DOY q90=61 → q90=300`) lowered the test large-fire prevalence (`≥300 ac`) from `4.47%` to `1.39%`. On the `2021–2024` temporal holdout (`n=6,400`), `XGBoost` / `LightGBM` reached `log1p_R² = 0.114 / 0.112`, `Spearman = 0.429 / 0.448`, `PR-AUC = 0.0558 / 0.0522` (`3.75–4.01×` prevalence), and `ROC-AUC = 0.752 / 0.775`. However, train/geo-seasonal medians beat L2-trained GBDTs on L1 `log1p_MAE` (`0.725 / 0.750` vs `0.784 / 0.786`), original-acres `R² ≈ −0.0007` (megafire tail), and geographic holdout (`Mountain_West + Southwest` unseen) sharply degraded `LightGBM` (`R² = +0.032`) and collapsed `XGBoost` (`R² = −0.188`).

### 15.4 P6 — Fixed-Lead Multi-Station Weather & GEFS v12 Ensemble Verification

- **24-station Leave-One-Station-Out (`day1 ~24h`, `41,515` pairs, Open-Meteo `CC BY 4.0` + NOAA ISD PD):**
  - `rh_pct`: raw RMSE `12.766%` (`bias = −5.385%`) → **GP `10.271%`** (`−19.5%`, non-overlapping 95% station CI `[9.38, 11.18]` vs `[11.09, 14.22]`), `cov90 = 0.871`.
  - `temp_c`: raw `2.253 °C` → **GP `2.236 °C`** (`cov90 = 0.876`), while LGB overfits unseen stations (`2.462 °C`, `cov90 = 0.740`).
  - `wind_speed_ms`: raw `1.860 m/s` → GP `1.824 m/s` (`cov90 = 0.899, spread/skill = 0.968, PIT KS = 0.016`) / LGB **`1.795 m/s`** (`cov90 = 0.864`).
  - Strong lag-1 hourly error autocorrelation (`temp 0.815, rh 0.834, wind 0.430`) confirms i.i.d. residual sampling underestimates trajectory uncertainty.
- **GEFS v12 multi-date 5-member ensemble (`361` verified cases, `2024-01-15 / 07-15 / 10-15`, `f006 / f024`):**
  - **`2t`:** `f006` RMSE `3.174 °C`, `bias = −1.520 °C`, `spread/skill = 0.128`, `CRPS = 2.245`, rank hist **`[12, 2, 4, 3, 3, 40]`** — **right-skewed** (forecast systematically *colder* than observed station temperatures, `62.5%` of obs exceeding the highest member!) **combined with** underdispersion (`f024`: `[13, 3, 0, 1, 6, 33]`, `bias = −1.077 °C`, `s/s = 0.272`).
  - **`2r`:** `f006` RMSE `12.621%`, `bias = +0.628%`, `s/s = 0.192`, `CRPS = 8.597`, rank hist **`[27, 1, 3, 5, 4, 24]`** — **nearly symmetric U-shaped underdispersion** (`f024`: `[19, 4, 3, 5, 5, 20]`, `RMSE = 14.962%`, `s/s = 0.174`).
  - **`wind_ms`:** `f006` RMSE `1.820 m/s`, `bias = −0.013 m/s`, `s/s = 0.204`, `CRPS = 1.167`, rank hist **`[28, 7, 2, 2, 2, 24]`** — **nearly symmetric U-shaped underdispersion** (`f024`: `[16, 2, 2, 8, 9, 19]`, `bias = −0.325 m/s`, `s/s = 0.349`).

*(Correction from Phase 4 summary: explicitly distinguishes **`2t` cold-bias right-skew + underdispersion** from **`2r`/`wind_ms` symmetric U-shaped underdispersion**; see `submission/results/plots/gefs_rank_histograms.png`.)*

## 16. Ablation and Robustness Findings

- **Modality dropout (`H5`):** Adding `mod_drop_p=0.25` to `cross_attention` trades `−0.0171` clean PR-AUC (`0.7443 → 0.7272`) for **`+0.0208` optical-dropped recovery** (`0.6811 → 0.7019`), demonstrating controllable clean-vs-resilience engineering.
- **Natural missing SAR:** `40/327` (`12.2%`) real EO4Wildfires cubes lack Sentinel-1 SAR (`train=26, val=6, test=8`); explicit `has_s1` masks keep training and evaluation crash-free without zero-imputation bias.
- **Negative ablations retained:** `FireMAE v1` (`DROPPED`), `gated_fusion` (`0.7203 < 0.7255 early_concat`), `swin_tiny_seg` on Sen2Fire (`0.0838 < 0.1680 UNet`), `convnext_tiny_seg` on Sen2Fire (`0.1405`), `MAPPO` & `Distilled Policy` (`KILL/MARGINAL`), and FPA-FOD v2 geographic transfer collapse (`XGB R² = −0.188`).

## 17. Rigor and Accountability

All eight selected rigor capabilities (`rigor/*.py`, `10/10` unit tests recorded passing in `docs/rigor/KAIROS_RIGOR_AND_GAP_GATE_REPORT.md` and Phase 4 verification) remain intact: (1) posterior predictive checks (`rigor/ppc.py`), (2) counterfactual unit credit with exact Shapley for `≤8` units and CRN LOO fallback (`rigor/credit.py`), (3) conformal posterior sets (`rigor/conformal_posterior.py`), (4) CRN sensitivity analysis (`rigor/sensitivity.py`), (5) decision-unit VOI (`rigor/voi.py`), (6) reproducible scenario grammar (`rigor/scenario_grammar.py`), (7) time-dependent reachability (`rigor/reachability.py`), and (8) five-class failure-mode taxonomy (`rigor/failure_taxonomy.py`).

## 18. Discussion

Three consistent architectural lessons emerge. First, **inductive bias beats parameter count in low-data remote sensing**: `SegFormerMiT` (`824K`) outperformed `Swin` (`1.05M`) and `ConvNeXt` (`1.01M`) on `78` Sen2Fire training patches, while compact `cross_attention` (`255K`) outperformed all 1M-parameter single-stream encoders on `206` EO4Wildfires training events. Second, **calibration matters as much as discrimination**: both `pos_weight` segmentation networks and raw 5-member NWP ensembles exhibit severe miscalibration unless explicitly post-processed or modeled with heteroscedastic residual GPs. Third, **honest scoping protects decision integrity**: separating observation extraction from physics propagation prevented static burn masks from masquerading as dynamic fire-spread predictors.

## 19. Limitations

1. **No real-world dynamic fire-spread validation:** All fire-propagation, posterior-SMC, and dispatch evaluations use simulated scenarios (`simulated-trained`).
2. **Bounded public subsets:** Sen2Fire `127/2,466` (`5.15%`, only `5` positive `scene4` test patches, wide patch CIs); EO4Wildfires `327/31,730` (`1.03%`, `66` test events); GEFS `5/31` members across `3` dates.
3. **CPU-only scratch training:** No ImageNet-pretrained encoders, no GPU training run, downsampled `128×128` (Sen2Fire) and `64×64` (EO4W) resolutions.
4. **Uncalibrated segmentation probabilities & threshold transfer:** `pos_weight` Dice+BCE produces elevated Brier scores (`0.084–0.215` vs `0.054` prev) and cross-scene FPR drift.
5. **Non-causal observational proxies:** `FPA-FOD v2` lacks weather/fuel/terrain inputs and captures retrospective size correlations, not causal fire growth.

## 20. Responsible Use and Deployment Boundaries

KAIROS is a **research prototype**, not an operationally certified firefighting system. It makes **zero claims** of real 100 m / 10 min ground-truth accuracy, operational safety certification, causal suppression effectiveness, or field-validated response gains. Conformal coverage holds marginally under exchangeability—not conditionally on extreme out-of-distribution fires. Real deployment requires full-archive GPU validation, post-hoc calibration, multi-date 31-member NWP integration, human-in-the-loop incident command review, and real progression/suppression datasets (`N1`, `N4`).

## 21. Conclusion

KAIROS demonstrates how a contract-governed, evidence-scoped digital twin integrates real multispectral/SAR/weather evidence extraction with uncertainty-preserving hidden-state inference, audited physics propagation, bottleneck planning, information-aware dispatch, and counterfactual accountability. Every component, dataset, negative result, and limitation is frozen, traceable by SHA-256 manifest, and reproducible offline.

## 22. References

1. He, K., Chen, X., Xie, S., Li, Y., Dollár, P., & Girshick, R. (2022). *Masked Autoencoders Are Scalable Vision Learners.* CVPR 2022. https://arxiv.org/abs/2111.06377
2. Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI 2015. https://arxiv.org/abs/1505.04597
3. Yue, Z., Wang, Y., Duan, J., Yang, T., Huang, C., Tong, Y., & Xu, B. (2022). *TS2Vec: Towards Universal Representation of Time Series.* AAAI 2022. https://arxiv.org/abs/2106.10466
4. Kim, H., Mnih, A., Schwarz, J., Garnelo, M., Eslami, S. M. A., Rosenbaum, D., Vinyals, O., & Teh, Y. W. (2019). *Attentive Neural Processes.* ICLR 2019. https://arxiv.org/abs/1901.05761
5. Sykas, D., Zografakis, D., & Demestichas, K. (2024). *Deep Learning Approaches for Wildfire Severity Prediction: A Comparative Study of Image Segmentation Networks and Visual Transformers on the EO4WildFires Dataset.* Fire, 7(11), 374. doi:10.3390/fire7110374
6. Xu, Y., Berg, A., & Haglund, L. (2024). *Sen2Fire: A Challenging Benchmark Dataset for Wildfire Detection using Sentinel Data.* Zenodo (2024-03-26). doi:10.5281/zenodo.10881058
7. USDA Forest Service. *Fire Program Analysis Fire-Occurrence Database (FPA-FOD), Seventh Edition (1992–2024).* https://apps.fs.usda.gov/arcx/rest/services/EDW/EDW_FireOccurrenceCurrentEdition_01/MapServer
8. NOAA NCEI. *Integrated Surface Database (ISD) Global Hourly.* https://noaa-global-hourly-pds.s3.amazonaws.com/
9. NOAA NCEP. *Global Ensemble Forecast System (GEFS) v12.* https://noaa-gefs-pds.s3.amazonaws.com/
10. Open-Meteo. *Previous Runs API* (`CC BY 4.0`). https://previous-runs-api.open-meteo.com/v1/forecast
11. KAIROS / WITNESS Internal Specifications: `contracts/CONTRACT_v0.1.md`, `m2-physics/spec/physics.md`, `m2-physics/spec/rng.md`.

# KAIROS — THE BLACKOUT Definitive Artifact Inventory

Closure timestamp: `2026-12-21` | Branch: `kairos/rigor-gap-gates` @ `4ef412866947eb9f3f42ffb592c08b6ca7c7f0d2`  
Archive SHA-256 (`data/blackout/raw/PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip`): `ECC1ED79B0552878BA48B84152E3237C7B8B811C6AA6060655DC225BC7123E08`  
Provenance tag: `simulated` (supplied synthetic benchmark — zero replacement data created).  
**Evaluation-Role Notice:** `CAL01` checkpoint `t=66` is classified as a **development diagnostic / temporal-holdout validation checkpoint** (inspected during Run 1 `task-1628` → Run 2 `task-1645` SMC bug fix & Model 1 baseline inclusion), NOT an untouched blind test. `BLIND01` and `BLIND02` are strictly inference-only (zero truth supplied; zero blind accuracy claimed).

## 1. Six Model Checkpoints + SHA-256 Manifest

| Path | Bytes | SHA-256 | Model Role |
|---|---:|---|---|
| `experiments/blackout/models/burnability/model_lgb.pkl` | 90,924 | `6A63AB336BDF5338C41105351759E6554C3BDFD6B188AF6715FAC43D6A804257` | Static Burnability (LightGBM, 4,096 terrain cells) |
| `experiments/blackout/models/model1_transition_hazard/model_bundle.pkl` | 1,345 | `69461E55B29FE45E6096E7745882D793B1C3F28CF718D2A80A298114E889AB0D` | Model 1 Fire Transition Hazard (`logistic_baseline`, 12,000 rows, 120 scenarios) |
| `experiments/blackout/models/model2_state_estimator/cnn_multihead.pt` | 242,883 | `B72C8B06E83C47D28A11880ED5ECF11E01AACEC48220142153A4C667C43D065F` | Model 2 State Estimator (PyTorch MultiHeadGridCNN, CPU) |
| `experiments/blackout/models/model2_state_estimator/lgb_models.pkl` | 946,618 | `81FFFA727912700E479E881B79B51E5B9F1FAB1C218C57F953B3BFF1A094AD20` | Model 2 State Estimator (LightGBM `burning_now` + `affected_now`) |
| `experiments/blackout/models/model3_spread_forecaster/cnn_multihead.pt` | 248,323 | `1D40026184F7A4F0CF00F50E7D4C60B4AEB994BE2053BA8C4793B941921167B6` | Model 3 30/60m Spread Forecaster (PyTorch MultiHeadGridCNN, CPU) |
| `experiments/blackout/models/model3_spread_forecaster/lgb_models.pkl` | 946,014 | `2DBEF041398AAE8C425E74F21456BCB43A86D4695F6CE3ADD757B9F8B3A52918` | Model 3 30/60m Spread Forecaster (LightGBM `new_affected_3` + `new_affected_6`) |

Manifests:
- `experiments/blackout/models/SHA256SUMS.txt` (630 B — 6/6 verified PASS)
- `experiments/blackout/models/artifact_manifest.json` (936 B)

## 2. Four Model Cards
- `experiments/blackout/models/burnability/model_card.md`
- `experiments/blackout/models/model1_transition_hazard/model_card.md`
- `experiments/blackout/models/model2_state_estimator/model_card.md`
- `experiments/blackout/models/model3_spread_forecaster/model_card.md`

## 3. Configuration, Manifests, Metrics & Pipeline Scripts
- Training config: `experiments/blackout/configs/blackout_locked_config.json` (3,229 B)
- Data manifest: `experiments/blackout/manifests/BLACKOUT_DATA_MANIFEST.json` (12,818 B)
- Training metrics: `experiments/blackout/metrics/blackout_training_metrics.json` (61,980 B; JSON key `locked_test_66` retained as schema key — scientifically reclassified as development diagnostic `t=66`)
- Inference & containment summary: `experiments/blackout/metrics/blackout_inference_summary.json` (252,595 B)
- Leakage verification: `experiments/blackout/metrics/blackout_leakage_verification.json` (4,335 B; 10/10 PASS, `max_abs_diff=0.0`)
- Pipeline scripts: `scripts/blackout/{__init__.py, clean_and_audit.py, features_asof.py, physics_smc.py, train_blackout_models.py, run_blackout_inference.py, generate_reports_and_plots.py, export_dashboard_data.py}`

## 4. Fifteen Checkpoint Inference Outputs + Containment Plans
For each scenario in `{CAL01, BLIND01, BLIND02}` and each cutoff `t in {18, 30, 42, 54, 66}` (60 files total):
- `experiments/blackout/predictions/{SCENARIO}/checkpoint_{t}_probs.npz` (4 primary `(64,64)` probability maps + burnable + uncertainty + reliability + conflict + age + blackout + raw unclipped + wind timeline)
- `experiments/blackout/predictions/{SCENARIO}/checkpoint_{t}_probs.csv` (4,096 rows, `C0000..C4095`, `row*64+col`)
- `experiments/blackout/predictions/{SCENARIO}/checkpoint_{t}_decisions.json` (6 unchanged supplied units `U1..U6`, `59/59` capacity cells, 0 violations)
- `experiments/blackout/predictions/{SCENARIO}/checkpoint_{t}_audit.json` (provenance, delayed-packet summary, wind shift, consistency violations = 0, checksums)

Semantic verification: **0 issues across all 15 checkpoints** (`finite`, `[0,1]`, `4,096` cells, `burning <= affected`, `new30 <= new60`, `new30/new60 <= burnable - affected`, `affected <= burnable`, exact `U1..U6` constraints preserved).

## 5. Ten Reports (`experiments/blackout/reports/`)
1. `BLACKOUT_DATA_AUDIT.md` (5,302 B)
2. `BLACKOUT_DATA_MANIFEST.json` (12,818 B)
3. `BLACKOUT_FEATURE_SPECIFICATION.md` (7,402 B)
4. `BLACKOUT_TRAINING_REPORT.md`
5. `BLACKOUT_MODEL_COMPARISON.md`
6. `BLACKOUT_TEMPORAL_LEAKAGE_REPORT.md`
7. `BLACKOUT_SENSOR_RELIABILITY_REPORT.md` (2,375 B)
8. `BLACKOUT_FORECAST_REPORT.md`
9. `BLACKOUT_CONTAINMENT_REPORT.md` (2,597 B)
10. `BLACKOUT_LIMITATIONS.md`

## 6. Seven Plots (`experiments/blackout/plots/`)
1. `data_audit_overview.png` (293,309 B)
2. `model1_transition_eval.png` (172,557 B)
3. `model2_model3_comparison.png` (76,016 B)
4. `cal01_spatial_comparison.png` (210,213 B)
5. `blind_evolution_grid.png` (236,533 B)
6. `delayed_evidence_belief_update.png` (163,945 B)
7. `containment_plan_overview.png` (145,181 B)

## 7. Interactive Dashboard (`m4-platform/dist/`)
- `m4-platform/dist/blackout.html` (Offline Canvas 2D default + optional Google Maps Live via dynamic `importLibrary`, `mapId: "DEMO_MAP_ID"`, `internalUsageAttributionIds: ["gmp_git_agentskills_v1"]`, custom Canvas `OverlayView`, `AdvancedMarkerElement`, NO hardcoded API key)
- `m4-platform/dist/blackout_data.json` (933.4 KB; North-up uint8-quantized layers; CAL01 truth layers present ONLY on `CAL01`, verified `False` on `BLIND01` and `BLIND02`)

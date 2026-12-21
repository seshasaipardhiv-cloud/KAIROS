"""Generate docs/public_data/PHASE4_MODEL_CARDS/*.md and update 8-sheet catalog directly from verified JSON."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CARDS_DIR = ROOT / "docs" / "public_data" / "PHASE4_MODEL_CARDS"
MANIFEST_DIR = ROOT / "data" / "public" / "manifests"


def load(p: str) -> dict:
    fp = ROOT / p
    return json.loads(fp.read_text(encoding="utf-8")) if fp.is_file() else {}


def main() -> int:
    CARDS_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()

    s2 = load("experiments/public_multimodal/phase4_sen2fire/metrics.json")
    eo = load("experiments/public_multimodal/phase4_eo4w_fusion/metrics.json")
    gefs = load("experiments/public_multimodal/phase4_gefs_multidate/metrics.json")
    p5 = load("experiments/public_multimodal/p5_fpa_fod_v2/metrics.json")
    p6 = load("experiments/public_multimodal/p6_n3_weather_v2/metrics.json")

    # Individual model cards (directly read from verified metrics.json)
    for arch in ["unet_baseline", "segformer_mit_b0", "swin_tiny_seg", "convnext_tiny_seg"]:
        a = s2["aggregated"][f"{arch}__s2_plus_aerosol"]
        e_key = arch if arch in eo["aggregated"] else "early_concat"
        ea = eo["aggregated"][e_key]
        card = f"""# Model Card — `{arch}` (Phase 4)

- **Provenance:** Trained from scratch (`pretrained_weights=False`, CPU `torch 2.14.1+cpu`, 3 seeds `[42, 101, 202]`).
- **Multispectral stem:** Dedicated `SpectralStem` (`1x1` spectral mixer + patchify conv + `LayerNorm2d`) preserving all physical bands (never drops bands).
- **Sen2Fire (`scene1+2=78` train / `scene3=25` val / `scene4=24` test, `128x128`, 13ch active-fire mask, `CC BY 4.0`):**
  - Params: `{a['n_params']:,}` | Mean train time: `{a['train_s_mean']}s` | Latency: `{a['lat_ms_mean']} ms/patch`
  - Test PR-AUC: **`{a['pr_auc_mean']} ± {a['pr_auc_std']}`** (const prev=`{s2['constant_prev_baseline_test']['pr_auc']}`)
  - Test ROC-AUC: `{a['roc_auc_mean']}` | F1 (val th): `{a['f1_mean']}` | IoU: `{a['iou_mean']}` | Brier: `{a['brier_mean']}`
- **EO4Wildfires (`206` train / `55` val / `66` test events, `64x64`, 12ch S1+S2 burned-area mask, `CC BY-SA 4.0`):**
  - Mapped key: `{e_key}` | Test Clean PR-AUC: `{ea['clean_pr_auc_mean']} ± {ea['clean_pr_auc_std']}` | Event Macro F1: `{ea['clean_event_macro_f1_mean']}`
- **Limitations:** Trained on bounded real-data subsets (`127/2,466` Sen2Fire patches; `327/31,730` EO4W events) without pretrained weights; **NOT** dynamic fire-spread forecasting.
"""
        (CARDS_DIR / f"{arch}.md").write_text(card, encoding="utf-8")

    ca = eo["aggregated"]["cross_attention"]
    cm = eo["aggregated"]["cross_attn_moddrop"]
    cw = eo["aggregated"]["cross_attn_wx_film"]
    lf = eo["aggregated"]["late_fusion"]
    gf = eo["aggregated"]["gated_fusion"]
    fusion_card = f"""# Model Card — `MultimodalFusionNet` (Phase 4)

- **Provenance:** Separate S2 optical (`6ch`) and S1 SAR (`6ch`) encoders with explicit binary modality masks (`40/327` real events miss S1!), optional modality dropout (`p=0.25`), and optional 1D-CNN NASA POWER `9x31` weather FiLM conditioning.
- **Data:** `EO4Wildfires` (`CC BY-SA 4.0`), `206` train / `55` val / `66` test real event-disjoint cubes (`64x64`, CPU, 20 epochs, 3 seeds `[42, 101, 202]`).
- **Results (EO4W Test Clean / Optical Dropped / SAR Dropped PR-AUC):**
  - **`cross_attention`** (`{ca['n_params']:,}` params): **`{ca['clean_pr_auc_mean']} ± {ca['clean_pr_auc_std']}`** / `{ca['no_optical_pr_auc_mean']}` / `{ca['no_sar_pr_auc_mean']}` (`F1={ca['clean_f1_mean']}`)
  - **`late_fusion`** (`{lf['n_params']:,}` params): `{lf['clean_pr_auc_mean']} ± {lf['clean_pr_auc_std']}` / `{lf['no_optical_pr_auc_mean']}` / `{lf['no_sar_pr_auc_mean']}` (`F1={lf['clean_f1_mean']}`)
  - **`cross_attn_wx_film`** (`{cw['n_params']:,}` params): `{cw['clean_pr_auc_mean']} ± {cw['clean_pr_auc_std']}` / `{cw['no_optical_pr_auc_mean']}` / `{cw['no_sar_pr_auc_mean']}`
  - **`cross_attn_moddrop`** (`{cm['n_params']:,}` params): `{cm['clean_pr_auc_mean']} ± {cm['clean_pr_auc_std']}` / **`{cm['no_optical_pr_auc_mean']}`** / `{cm['no_sar_pr_auc_mean']}`
  - **`gated_fusion`** (`{gf['n_params']:,}` params): `{gf['clean_pr_auc_mean']} ± {gf['clean_pr_auc_std']}` (negative vs early_concat)
- **Limitations:** Static post-fire `burned_mask` (NOT active-fire or dynamic spread forecasting). `1.03%` of full 31,730-event archive.
"""
    (CARDS_DIR / "multimodal_fusion_net.md").write_text(fusion_card, encoding="utf-8")

    gefs_card = f"""# Verification Card — NOAA GEFS v12 Multi-Date 5-Member Ensemble (Phase 4)

- **Source:** `https://noaa-gefs-pds.s3.amazonaws.com/` (US Government Public Domain), decoded with `eccodes 2.50.1` in `.venv-kairos-train/`.
- **Scope:** `{gefs['total_verified_cases']}` verified station-date-lead cases across dates `{gefs['dates']}`, leads `{gefs['leads_h']}h`, members `{gefs['members']}`, vs 24 US NOAA ISD stations.
- **Results (`f006` / `f024`):**
  - `2t`: RMSE `{gefs['by_var_lead']['2t']['f006']['rmse']}` / `{gefs['by_var_lead']['2t']['f024']['rmse']} °C`, spread/skill **`{gefs['by_var_lead']['2t']['f006']['spread_skill_ratio']}` / `{gefs['by_var_lead']['2t']['f024']['spread_skill_ratio']}`**, CRPS `{gefs['by_var_lead']['2t']['f006']['mean_crps']}` / `{gefs['by_var_lead']['2t']['f024']['mean_crps']}`
  - `2r`: RMSE `{gefs['by_var_lead']['2r']['f006']['rmse']}` / `{gefs['by_var_lead']['2r']['f024']['rmse']}%`, spread/skill **`{gefs['by_var_lead']['2r']['f006']['spread_skill_ratio']}` / `{gefs['by_var_lead']['2r']['f024']['spread_skill_ratio']}`**, CRPS `{gefs['by_var_lead']['2r']['f006']['mean_crps']}` / `{gefs['by_var_lead']['2r']['f024']['mean_crps']}`
  - `wind_ms`: RMSE `{gefs['by_var_lead']['wind_ms']['f006']['rmse']}` / `{gefs['by_var_lead']['wind_ms']['f024']['rmse']} m/s`, spread/skill **`{gefs['by_var_lead']['wind_ms']['f006']['spread_skill_ratio']}` / `{gefs['by_var_lead']['wind_ms']['f024']['spread_skill_ratio']}`**, CRPS `{gefs['by_var_lead']['wind_ms']['f006']['mean_crps']}` / `{gefs['by_var_lead']['wind_ms']['f024']['mean_crps']}`
- **Finding:** Classic U-shaped underdispersion (`spread/skill = 0.13–0.35`) at 0.5° vs point stations. NOT a full 31-member 365-day operational archive.
"""
    (CARDS_DIR / "gefs_multidate_verification.md").write_text(gefs_card, encoding="utf-8")

    # Update 8-sheet catalog
    inv_rows = [
        {"dataset_id": "sen2fire_phase4", "name": "Sen2Fire (Phase 4 Expanded HTTP-Range Subset)", "status": "trained_evaluated_4arches_3seeds",
         "records_or_patches": 127, "unique_events_or_scenes": 4, "train": 78, "val": 25, "test": 24,
         "target_type": "active_fire_mask (MODIS-derived)", "license": "CC BY 4.0", "source_url": "https://zenodo.org/records/10881058", "recorded_utc": now},
        {"dataset_id": "eo4wildfires_phase4", "name": "EO4WildFires (Phase 4 Expanded Streamed Subset)", "status": "trained_evaluated_33models_3seeds",
         "records_or_patches": 327, "unique_events_or_scenes": 327, "train": 206, "val": 55, "test": 66,
         "target_type": "burned_area_mask (EFFIS, NaN=0)", "license": "CC BY-SA 4.0", "source_url": "https://huggingface.co/datasets/AUA-Informatics-Lab/eo4wildfires", "recorded_utc": now},
        {"dataset_id": "noaa_gefs_multidate_p4", "name": "NOAA GEFS v12 GRIB2 (3 Seasons x 2 Leads x 5 Members)", "status": "verified_crps_spread_skill",
         "records_or_patches": gefs["total_verified_cases"], "unique_events_or_scenes": 24, "train": 0, "val": 0, "test": gefs["total_verified_cases"],
         "target_type": "ensemble_weather_grib2", "license": "US Gov Public Domain (NOAA)", "source_url": "https://noaa-gefs-pds.s3.amazonaws.com/", "recorded_utc": now},
        {"dataset_id": "fpa_fod_v2_stratified", "name": "FPA-FOD 7th Ed. (v2 Unbiased 1992-2024)", "status": "preserved_phase3_evaluated",
         "records_or_patches": p5.get("total_rows", 33600), "unique_events_or_scenes": p5.get("total_rows", 33600), "train": 22400, "val": 4800, "test": 6400,
         "target_type": "final_fire_size_retrospective", "license": "US Gov Public Domain (USDA FS)", "source_url": "https://apps.fs.usda.gov/arcx/rest/services/EDW/EDW_FireOccurrenceCurrentEdition_01/MapServer", "recorded_utc": now},
        {"dataset_id": "noaa_isd_v2_om_prevruns", "name": "NOAA ISD + Open-Meteo Previous Runs (v2, 24 stations)", "status": "preserved_phase3_evaluated",
         "records_or_patches": p6.get("total_rows", 41515), "unique_events_or_scenes": 24, "train": "Jan+Jul", "val": "LOSO", "test": "Sep+Oct",
         "target_type": "paired_fixed_lead_fcst_obs_error", "license": "MIXED: ISD PD + Open-Meteo CC BY 4.0", "source_url": "https://previous-runs-api.open-meteo.com/v1/forecast", "recorded_utc": now},
    ]

    lic_rows = [
        {"dataset_id": "sen2fire_phase4", "license": "CC BY 4.0", "attribution": "Yes (Sen2Fire Zenodo 10881058)", "provenance": "observed (S2/S5P) + derived_label (MODIS)"},
        {"dataset_id": "eo4wildfires_phase4", "license": "CC BY-SA 4.0", "attribution": "Yes + ShareAlike", "provenance": "observed (S1/S2) + NASA POWER + EFFIS"},
        {"dataset_id": "noaa_gefs_multidate_p4", "license": "US Gov Public Domain", "attribution": "Recommended", "provenance": "forecast (5-member ensemble GRIB2)"},
        {"dataset_id": "noaa_isd_v2_om_prevruns", "license": "MIXED: PD + CC BY 4.0", "attribution": "YES (Open-Meteo CC BY 4.0)", "provenance": "observed + deterministic fixed-lead forecast"},
        {"dataset_id": "fpa_fod_v2_stratified", "license": "US Gov Public Domain", "attribution": "Recommended", "provenance": "observed occurrence record"},
    ]

    qual_rows = [
        {"dataset_id": "sen2fire_phase4", "nodata_frac": 0.0, "duplicates": 0, "overlap": 0, "notes": "17 positive patches (8/4/5); separate aerosol key fixed"},
        {"dataset_id": "eo4wildfires_phase4", "nodata_frac": 0.0, "duplicates": 0, "overlap": 0, "notes": "40/327 (12.2%) naturally missing S1; burned_mask NaN=0 fixed"},
        {"dataset_id": "noaa_gefs_multidate_p4", "nodata_frac": 0.0, "duplicates": 0, "overlap": 0, "notes": "30/30 GRIB2 files decoded via eccodes 2.50.1; U-shaped underdispersion"},
    ]

    tr_rows = [
        {"phase": "P4", "experiment_id": "Phase4_Sen2Fire_Benchmark", "n_models": 20, "hardware": "CPU (torch 2.14.1+cpu)", "dir": "experiments/public_multimodal/phase4_sen2fire"},
        {"phase": "P4", "experiment_id": "Phase4_EO4W_Fusion_Benchmark", "n_models": 33, "hardware": "CPU (torch 2.14.1+cpu)", "dir": "experiments/public_multimodal/phase4_eo4w_fusion"},
        {"phase": "P4", "experiment_id": "Phase4_GEFS_MultiDate_Ensemble", "n_models": 0, "hardware": "CPU (eccodes 2.50.1)", "dir": "experiments/public_multimodal/phase4_gefs_multidate"},
        {"phase": "P3", "experiment_id": "P2_sen2fire_v1 (preserved)", "n_models": 3, "hardware": "CPU", "dir": "experiments/public_multimodal/p2_sen2fire_v1"},
        {"phase": "P3", "experiment_id": "P1_eo4wildfires_v1 (preserved)", "n_models": 4, "hardware": "CPU", "dir": "experiments/public_multimodal/p1_eo4wildfires_v1"},
        {"phase": "P3", "experiment_id": "P5_fpa_fod_v2 (preserved)", "n_models": 4, "hardware": "CPU", "dir": "experiments/public_multimodal/p5_fpa_fod_v2"},
        {"phase": "P3", "experiment_id": "P6_n3_weather_v2 (preserved)", "n_models": 6, "hardware": "CPU", "dir": "experiments/public_multimodal/p6_n3_weather_v2"},
    ]

    mm_rows = []
    for k, v in s2["aggregated"].items():
        mm_rows.append({"experiment_id": "Phase4_Sen2Fire", "model": k, "params": v["n_params"], "seeds": v["n_seeds"],
                        "primary_metric": "PR-AUC", "value": v["pr_auc_mean"], "std": v["pr_auc_std"],
                        "secondary": f"ROC={v['roc_auc_mean']} F1={v['f1_mean']} IoU={v['iou_mean']} Brier={v['brier_mean']} lat={v['lat_ms_mean']}ms"})
    for k, v in eo["aggregated"].items():
        mm_rows.append({"experiment_id": "Phase4_EO4W_Fusion", "model": k, "params": v["n_params"], "seeds": v["n_seeds"],
                        "primary_metric": "PR-AUC", "value": v["clean_pr_auc_mean"], "std": v["clean_pr_auc_std"],
                        "secondary": f"ROC={v['clean_roc_auc_mean']} F1={v['clean_f1_mean']} evF1={v['clean_event_macro_f1_mean']} noOpt={v['no_optical_pr_auc_mean']} noSAR={v['no_sar_pr_auc_mean']}"})
    for var in ("2t", "2r", "wind_ms"):
        for lh in ("f006", "f024"):
            d = gefs["by_var_lead"][var][lh]
            mm_rows.append({"experiment_id": "Phase4_GEFS_MultiDate", "model": f"{var}_{lh}", "params": 0, "seeds": 5,
                            "primary_metric": "CRPS", "value": d["mean_crps"], "std": None,
                            "secondary": f"RMSE={d['rmse']} spread/skill={d['spread_skill_ratio']} rank={d['rank_hist_6bins']}"})

    dep_rows = [
        {"component": "segformer_mit_b0 (Sen2Fire 13ch)", "verdict": "BEST_SEN2FIRE_PILOT", "production_ready": "No (5.15% archive; needs calibration & GPU full run)"},
        {"component": "MultimodalFusionNet cross_attention (EO4W)", "verdict": "BEST_EO4W_FUSION", "production_ready": "No (1.03% archive; static burn mask only)"},
        {"component": "cross_attn_moddrop (EO4W)", "verdict": "BEST_OCCLUSION_ROBUST", "production_ready": "Recommended design when optical sensors drop"},
        {"component": "swin_tiny_seg / convnext_tiny_seg (scratch)", "verdict": "NEGATIVE_VS_SEGFORMER", "production_ready": "No (need larger data or pretrained weights)"},
        {"component": "gated_fusion (EO4W)", "verdict": "NEGATIVE_VS_EARLY_CONCAT", "production_ready": "No"},
        {"component": "GEFS 5-mem raw spread", "verdict": "UNDERDISPERSED_WARNING", "production_ready": "Must calibrate via P6 GP residual model"},
    ]

    df_inv = pd.DataFrame(inv_rows)
    df_inv.to_csv(MANIFEST_DIR / "public_dataset_catalog.csv", index=False)
    xlsx = MANIFEST_DIR / "public_dataset_catalog.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
        df_inv.to_excel(xw, sheet_name="dataset_inventory", index=False)
        pd.DataFrame(lic_rows).to_excel(xw, sheet_name="license_provenance", index=False)
        pd.DataFrame(qual_rows).to_excel(xw, sheet_name="data_quality", index=False)
        df_inv[["dataset_id", "records_or_patches", "unique_events_or_scenes", "train", "val", "test"]].to_excel(xw, sheet_name="event_counts", index=False)
        df_inv[["dataset_id", "train", "val", "test", "target_type"]].to_excel(xw, sheet_name="split_statistics", index=False)
        pd.DataFrame(tr_rows).to_excel(xw, sheet_name="training_runs", index=False)
        pd.DataFrame(mm_rows).to_excel(xw, sheet_name="model_metrics", index=False)
        pd.DataFrame(dep_rows).to_excel(xw, sheet_name="deployment_status", index=False)

    print(f"Generated {len(list(CARDS_DIR.glob('*.md')))} model cards + updated {xlsx} (8 sheets)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

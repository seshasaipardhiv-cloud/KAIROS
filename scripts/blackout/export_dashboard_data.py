"""Export compact dashboard data bundle for m4-platform/dist/blackout.html.

Converts raw CSV grid (row=0 South, y_m=row*100) into North-up display arrays
(`np.flipud`, display_row=0 North) so both Canvas 2D and Google Maps OverlayView
render true North-up orientation while preserving exact cell IDs and coordinates.
Quantizes probabilities to uint8 [0..255] (exact ~0.004 step) encoded compactly
so all 3 scenarios x 5 checkpoints fit cleanly in ~1 MB JSON for instant loading.
"""

from __future__ import annotations

import base64
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROC_DIR = ROOT / "data" / "blackout" / "processed"
EXP_DIR = ROOT / "experiments" / "blackout"
PRED_DIR = EXP_DIR / "predictions"
METRICS_DIR = EXP_DIR / "metrics"
DIST_OUT = ROOT / "m4-platform" / "dist" / "blackout_data.json"

CUTOFFS = [18, 30, 42, 54, 66]
GRID_N = 64


def _u8_b64(arr: np.ndarray, vmax: float = 1.0) -> str:
    """Flip vertically to North-up, scale [0, vmax] -> uint8 [0, 255], base64 encode."""
    flipped = np.flipud(np.nan_to_num(arr, nan=0.0))
    q = np.clip(np.round((flipped / vmax) * 255.0), 0, 255).astype(np.uint8)
    return base64.b64encode(q.tobytes()).decode("ascii")


def main() -> None:
    terrain_df = pd.read_csv(PROC_DIR / "terrain_clean.csv").sort_values("cell_idx")
    cal_df = pd.read_csv(PROC_DIR / "calibration_truth_clean.csv")
    thermal_df = pd.read_csv(PROC_DIR / "thermal_packets_clean.csv")
    metrics = json.loads((METRICS_DIR / "blackout_training_metrics.json").read_text(encoding="utf-8"))
    leak = json.loads((METRICS_DIR / "blackout_leakage_verification.json").read_text(encoding="utf-8"))
    inf = json.loads((METRICS_DIR / "blackout_inference_summary.json").read_text(encoding="utf-8"))

    elev = terrain_df["elevation_m"].to_numpy(dtype=np.float32).reshape(GRID_N, GRID_N)
    e_min, e_max = float(elev.min()), float(elev.max())
    lc_map = {"forest": 0, "grass": 1, "shrub": 2, "rock": 3}
    lc_arr = np.array([lc_map.get(str(x), 0) for x in terrain_df["land_cover"]], dtype=np.float32).reshape(GRID_N, GRID_N)
    fuel_d = np.nan_to_num(terrain_df["fuel_density_clean"].to_numpy(dtype=np.float32), nan=0.5).reshape(GRID_N, GRID_N)

    # Static North-up layers
    static_b64 = {
        "elevation_norm": _u8_b64(elev - e_min, max(1.0, e_max - e_min)),
        "elevation_min_m": round(e_min, 1),
        "elevation_max_m": round(e_max, 1),
        "land_cover_idx": _u8_b64(lc_arr, 255.0 / 255.0 * 255.0),  # raw 0..3 encoded directly
        "fuel_density": _u8_b64(fuel_d, 1.0),
    }
    # Fix land_cover encoding directly as raw uint8 values 0..3
    static_b64["land_cover_idx"] = base64.b64encode(np.flipud(lc_arr.astype(np.uint8)).tobytes()).decode("ascii")

    scenarios: dict[str, Any] = {}
    for scen in ("CAL01", "BLIND01", "BLIND02"):
        ckpts: dict[str, Any] = {}
        # Delayed packet histogram (event_step vs available_step)
        th_s = thermal_df[thermal_df["scenario_id"] == scen]
        delay_pairs = []
        sample_df = th_s[th_s["delay_steps"] > 0].sample(n=min(240, int((th_s["delay_steps"] > 0).sum())), random_state=42)
        for _, r in sample_df.iterrows():
            delay_pairs.append([int(r["event_step"]), int(r["available_step"]), str(r["source_id"])])

        # Packet rate by step for blackout curve
        pkt_by_step = [int((th_s["event_step"] == s).sum()) for s in range(73)]

        for c in CUTOFFS:
            npz = np.load(PRED_DIR / scen / f"checkpoint_{c:02d}_probs.npz")
            dec = json.loads((PRED_DIR / scen / f"checkpoint_{c:02d}_decisions.json").read_text(encoding="utf-8"))
            aud = json.loads((PRED_DIR / scen / f"checkpoint_{c:02d}_audit.json").read_text(encoding="utf-8"))

            # Flip unit display coords (display_row = 63 - data_row)
            disp_units = []
            for u in dec["units"]:
                sr, sc = u["start_rc"]
                tr, tc = u["target_rc"]
                disp_units.append({
                    **u,
                    "start_disp_rc": [GRID_N - 1 - sr, sc],
                    "target_disp_rc": [GRID_N - 1 - tr, tc],
                    "allocated_disp_cells": [[GRID_N - 1 - nr, nc] for nr, nc in u["allocated_cells"]],
                })

            layers = {
                "burning_now": _u8_b64(npz["burning_now_probability"], 1.0),
                "affected_now": _u8_b64(npz["affected_now_probability"], 1.0),
                "new_30m": _u8_b64(npz["newly_affected_30m_probability"], 1.0),
                "new_60m": _u8_b64(npz["newly_affected_60m_probability"], 1.0),
                "uncertainty": _u8_b64(npz["posterior_uncertainty"], 1.0),
                "reliability": _u8_b64(npz["sensor_reliability"], 1.0),
                "conflict": _u8_b64(npz["sensor_conflict"], 1.0),
                "blackout": _u8_b64(npz["blackout_mask"], 1.0),
            }
            # Include truth overlay strictly on CAL01 ONLY!
            if scen == "CAL01":
                gt = cal_df[cal_df["cutoff_step"] == c].sort_values("cell_idx")
                layers["truth_burning"] = _u8_b64(gt["burning_now"].to_numpy(dtype=np.float32).reshape(GRID_N, GRID_N), 1.0)
                layers["truth_affected"] = _u8_b64(gt["affected_now"].to_numpy(dtype=np.float32).reshape(GRID_N, GRID_N), 1.0)
                layers["truth_new_30m"] = _u8_b64(gt["new_affected_3"].to_numpy(dtype=np.float32).reshape(GRID_N, GRID_N), 1.0)
                layers["truth_new_60m"] = _u8_b64(gt["new_affected_6"].to_numpy(dtype=np.float32).reshape(GRID_N, GRID_N), 1.0)

            ckpts[str(c)] = {
                "cutoff_step": c,
                "cutoff_min": c * 10,
                "layers_u8_b64": layers,
                "wind_to_u_mean": round(float(npz["wind_to_u_ms"].mean()), 2),
                "wind_to_v_mean": round(float(npz["wind_to_v_ms"].mean()), 2),
                "wind_timeline": [[round(float(x[0]), 2), round(float(x[1]), 2)] for x in npz["wind_timeline"]],
                "decisions": {**dec, "units": disp_units},
                "audit": aud,
            }

        scenarios[scen] = {
            "scenario_id": scen,
            "is_blind": scen != "CAL01",
            "truth_available": scen == "CAL01",
            "ignition_disp_rc": [GRID_N - 1 - 31, 31],
            "packet_rate_by_step": pkt_by_step,
            "delay_sample": delay_pairs,
            "checkpoints": ckpts,
        }

    bundle = {
        "mission": "KAIROS — THE BLACKOUT",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "provenance_tag": "simulated",
        "grid": {"rows": GRID_N, "cols": GRID_N, "cell_m": 100.0, "dt_min": 10.0, "width_m": 6400.0, "height_m": 6400.0},
        "cutoffs": CUTOFFS,
        "coordinate_note": "Displayed North-up (flipped vertically from raw CSV row=y_m/100 South->North). Synthetic 6.4x6.4 km grid has NO real lat/lng; Google Maps anchor is illustrative.",
        "static_layers_u8_b64": static_b64,
        "scenarios": scenarios,
        "evaluation_summary": {
            "burnability": metrics["burnability"]["lightgbm_oof"],
            "model1_selected": metrics["model1_transition_hazard"]["selected_model"],
            "model1_oof": metrics["model1_transition_hazard"]["models_oof"][metrics["model1_transition_hazard"]["selected_model"]],
            "locked_test_66": metrics["models_2_and_3"]["temporal_holdout"]["locked_test_66"],
            "spatial_block_cv": metrics["models_2_and_3"]["spatial_block_cv"]["all_cells"],
            "leakage_all_passed": leak["all_passed"],
            "leakage_n_checks": leak["n_checks"],
            "device": metrics["device"],
            "torch_version": metrics["torch_version"],
        },
    }
    DIST_OUT.parent.mkdir(parents=True, exist_ok=True)
    DIST_OUT.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")
    print(f"OK: exported dashboard bundle -> {DIST_OUT} ({DIST_OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()

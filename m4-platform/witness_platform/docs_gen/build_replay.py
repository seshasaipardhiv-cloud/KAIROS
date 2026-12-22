"""S8: Single-file offline dist/replay.html bundler."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def _extract_sample_trace(mock_dir: Path, baseline: str = "B0", optimised: str = "O-full") -> dict[str, Any] | None:
    manifest_path = mock_dir / "manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest.get("scenarios") or not manifest.get("seeds"):
        return None
    scn_id = manifest["scenarios"][0]
    seed = int(manifest["seeds"][0])
    scn_dir = mock_dir / "scenarios" / scn_id
    base_dir = mock_dir / "runs" / scn_id / baseline / f"seed_{seed}"
    opt_dir = mock_dir / "runs" / scn_id / optimised / f"seed_{seed}"
    if not (base_dir / "Trace.npz").is_file() or not (opt_dir / "Trace.npz").is_file():
        return None

    with np.load(scn_dir / "Landscape.npz", allow_pickle=False) as l_npz:
        elevation = np.round(l_npz["elevation_m"], 2).tolist()
        fuel_load = np.round(l_npz["fuel_load_kgm2"], 3).tolist()
        m_dead = np.round(l_npz["m_dead"], 4).tolist()
        trust = np.round(l_npz["trust"], 3).tolist()
        road_mask = l_npz["road_mask"].tolist()
        water_mask = l_npz["water_mask"].tolist()
    with np.load(scn_dir / "Weather.npz", allow_pickle=False) as w_npz:
        wind_speed_ms = np.round(w_npz["wind_speed_ms"], 3).tolist()
        wind_to_deg = np.round(w_npz["wind_to_deg"], 2).tolist()
    with np.load(scn_dir / "ArrivalFields.npz", allow_pickle=False) as a_npz:
        burn_prob = np.round(a_npz["burn_prob"], 3).tolist()
    with np.load(base_dir / "Trace.npz", allow_pickle=False) as bt:
        base_state_t = bt["state_t"].tolist()
        base_units = np.round(bt["units"], 3).tolist()
    with np.load(opt_dir / "Trace.npz", allow_pickle=False) as ot:
        opt_state_t = ot["state_t"].tolist()
        opt_units = np.round(ot["units"], 3).tolist()

    return {
        "scenario_id": scn_id,
        "seed": seed,
        "grid": manifest["grid"],
        "baseline_name": baseline,
        "optimised_name": optimised,
        "baseline_state_t": base_state_t,
        "optimised_state_t": opt_state_t,
        "baseline_units": base_units,
        "optimised_units": opt_units,
        "elevation": elevation,
        "fuel_load": fuel_load,
        "m_dead": m_dead,
        "trust": trust,
        "road_mask": road_mask,
        "water_mask": water_mask,
        "burn_prob": burn_prob,
        "wind_speed_ms": wind_speed_ms,
        "wind_to_deg": wind_to_deg,
        "baseline_metrics": json.loads((base_dir / "Metrics.json").read_text(encoding="utf-8")),
        "optimised_metrics": json.loads((opt_dir / "Metrics.json").read_text(encoding="utf-8")),
    }


def build_replay_html(
    results_dir: Path,
    mock_dir: Path,
    ui_bundle_path: Path,
    ui_html_path: Path,
    out_path: Path,
) -> Path:
    eval_summary = json.loads((results_dir / "eval_summary.json").read_text(encoding="utf-8"))
    exp_path = results_dir / "experiments.json"
    experiments = json.loads(exp_path.read_text(encoding="utf-8")) if exp_path.is_file() else {}
    sample_trace = _extract_sample_trace(mock_dir)

    manifest_path = mock_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}

    payload = {
        "provenance": "simulated",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "grid": manifest.get("grid", experiments.get("grid", {"rows": 24, "cols": 32, "cell_m": 45.0, "dt_min": 5.0})),
        "strategies": manifest.get("strategies", [r["strategy"] for r in eval_summary.get("summary", [])]),
        "scenarios": manifest.get("scenarios", [sample_trace["scenario_id"]] if sample_trace else []),
        "eval_summary": eval_summary,
        "experiments": experiments,
        "sample_trace": sample_trace,
    }

    template = ui_html_path.read_text(encoding="utf-8")
    js_bundle = ui_bundle_path.read_text(encoding="utf-8")
    # Escape closing script tags (case-insensitive) and JS line separators safely
    payload_json = re.sub(r"</script", r"<\/script", json.dumps(payload, separators=(",", ":")), flags=re.IGNORECASE)
    payload_json = payload_json.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    js_safe = re.sub(r"</script", r"<\/script", js_bundle, flags=re.IGNORECASE)

    inline_tag = (
        f"<script>window.__WITNESS_REPLAY__ = {payload_json};</script>\n"
        f"<script>{js_safe}</script>"
    )
    html = re.sub(r'<script\s+src="dist/app\.js"\s*></script>', lambda _: inline_tag, template)
    if inline_tag not in html:
        raise ValueError("Could not locate <script src=\"dist/app.js\"></script> placeholder in ui/index.html")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path

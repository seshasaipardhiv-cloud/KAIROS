"""Offline quality report (report.json + report.html) and dataset traceability CSV (S6)."""

from __future__ import annotations

import csv
import html
from pathlib import Path
from typing import Any

import numpy as np

from .hashing import write_json_canonical

TRACEABILITY_ROWS: list[dict[str, str]] = [
    {"core_dataset": "DEM (elevation)", "array_name": "elevation_m", "artifact_file": "Landscape.npz", "consuming_module": "m2-physics", "tag": "derived"},
    {"core_dataset": "DEM (elevation)", "array_name": "slope_rad", "artifact_file": "Landscape.npz", "consuming_module": "m2-physics", "tag": "derived"},
    {"core_dataset": "DEM (elevation)", "array_name": "aspect_rad", "artifact_file": "Landscape.npz", "consuming_module": "m2-physics", "tag": "derived"},
    {"core_dataset": "Fuel & Land Cover", "array_name": "fuel_id", "artifact_file": "Landscape.npz", "consuming_module": "m2-physics", "tag": "derived"},
    {"core_dataset": "Fuel & Land Cover", "array_name": "fuel_load_kgm2", "artifact_file": "Landscape.npz", "consuming_module": "m2-physics", "tag": "derived"},
    {"core_dataset": "Fuel & Land Cover", "array_name": "canopy_cover", "artifact_file": "Landscape.npz", "consuming_module": "m2-physics", "tag": "derived"},
    {"core_dataset": "Fuel Moisture", "array_name": "m_dead", "artifact_file": "Landscape.npz", "consuming_module": "m2-physics", "tag": "derived"},
    {"core_dataset": "Infrastructure & Hydro", "array_name": "road_mask", "artifact_file": "Landscape.npz", "consuming_module": "m2-physics,m3-decision", "tag": "derived"},
    {"core_dataset": "Infrastructure & Hydro", "array_name": "water_mask", "artifact_file": "Landscape.npz", "consuming_module": "m2-physics,m3-decision", "tag": "derived"},
    {"core_dataset": "Exposure / WUI", "array_name": "asset_value", "artifact_file": "Landscape.npz", "consuming_module": "m3-decision", "tag": "derived"},
    {"core_dataset": "Domain Validity", "array_name": "valid_mask", "artifact_file": "Landscape.npz", "consuming_module": "m2-physics,m3-decision", "tag": "derived"},
    {"core_dataset": "Multi-Source Disagreement", "array_name": "trust", "artifact_file": "Landscape.npz", "consuming_module": "m2-physics,m3-decision,m4-platform", "tag": "derived"},
    {"core_dataset": "Meteorology Time Series", "array_name": "t_min", "artifact_file": "Weather.npz", "consuming_module": "m2-physics", "tag": "derived"},
    {"core_dataset": "Meteorology Time Series", "array_name": "wind_speed_ms", "artifact_file": "Weather.npz", "consuming_module": "m2-physics", "tag": "derived"},
    {"core_dataset": "Meteorology Time Series", "array_name": "wind_to_deg", "artifact_file": "Weather.npz", "consuming_module": "m2-physics", "tag": "derived"},
    {"core_dataset": "Meteorology Time Series", "array_name": "temp_c", "artifact_file": "Weather.npz", "consuming_module": "m2-physics", "tag": "derived"},
    {"core_dataset": "Meteorology Time Series", "array_name": "rh_pct", "artifact_file": "Weather.npz", "consuming_module": "m2-physics", "tag": "derived"},
    {"core_dataset": "Meteorology Time Series", "array_name": "precip_mm", "artifact_file": "Weather.npz", "consuming_module": "m2-physics", "tag": "derived"},
    {"core_dataset": "Satellite Fire Products", "array_name": "Observation", "artifact_file": "Observation.json", "consuming_module": "m4-platform", "tag": "simulated"},
    {"core_dataset": "Risk / Static Hazard Model", "array_name": "burn_prob", "artifact_file": "RiskArrivalFields.npz", "consuming_module": "m3-decision", "tag": "derived"},
    {"core_dataset": "Arrival Quantiles", "array_name": "p20_min,p50_min,p80_min", "artifact_file": "ArrivalFields.npz", "consuming_module": "m3-decision", "tag": "derived"},
]


def compute_histogram(arr: np.ndarray, bins: int = 12) -> dict[str, Any]:
    if isinstance(bins, bool) or int(bins) <= 0:
        raise ValueError(f"bins must be positive int, got {bins!r}")
    a = np.asarray(arr, dtype=np.float64)
    finite = a[np.isfinite(a)]
    if finite.size == 0:
        return {"counts": [], "edges": []}
    counts, edges = np.histogram(finite, bins=int(bins))
    return {
        "counts": [int(c) for c in counts],
        "edges": [round(float(e), 6) for e in edges],
    }


def compute_dq_score(
    after_missing_pct: float,
    interpolated_fraction: float,
    outliers_clipped: int,
    long_gap_steps: int,
) -> float:
    """Simple bounded Data Quality score in [0, 1] [ASSUMPTION: illustrative composite weights]."""
    am = float(after_missing_pct)
    it = float(interpolated_fraction)
    if not np.isfinite(am) or not np.isfinite(it):
        raise ValueError(f"DQ score inputs must be finite, got after_missing_pct={after_missing_pct}, interpolated_fraction={interpolated_fraction}")
    miss_pen = min(max(am, 0.0) / 100.0, 1.0)
    interp_pen = min(max(it, 0.0), 1.0) * 0.7
    out_pen = min(max(int(outliers_clipped), 0) * 0.01, 0.35)
    long_pen = min(max(int(long_gap_steps), 0) * 0.015, 0.45)
    return round(float(np.clip(1.0 - (miss_pen + interp_pen + out_pen + long_pen), 0.0, 1.0)), 4)


def _render_svg_histogram(name: str, hist: dict[str, Any]) -> str:
    counts = hist.get("counts", [])
    edges = hist.get("edges", [])
    if not counts:
        return f"<div class='card'><h3>{html.escape(name)}</h3><p>No finite data</p></div>"
    w, h = 420, 150
    pad_l, pad_b, pad_t, pad_r = 28, 26, 12, 12
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    max_c = max(max(counts), 1)
    bar_w = plot_w / len(counts)
    bars = []
    for i, c in enumerate(counts):
        bh = (c / max_c) * plot_h
        x = pad_l + i * bar_w + 1
        y = pad_t + plot_h - bh
        bars.append(
            f"<rect x='{x:.1f}' y='{y:.1f}' width='{max(bar_w - 2, 1):.1f}' height='{bh:.1f}' fill='#2b6cb0'/>"
        )
    lo_lbl = f"{edges[0]:.3g}" if edges else ""
    hi_lbl = f"{edges[-1]:.3g}" if edges else ""
    return (
        f"<div class='card'><h3>{html.escape(name)}</h3>"
        f"<svg width='{w}' height='{h}' viewBox='0 0 {w} {h}' role='img' aria-label='{html.escape(name)} histogram'>"
        f"<line x1='{pad_l}' y1='{pad_t + plot_h}' x2='{w - pad_r}' y2='{pad_t + plot_h}' stroke='#4a5568' stroke-width='1'/>"
        f"{''.join(bars)}"
        f"<text x='{pad_l}' y='{h - 6}' font-size='10' fill='#2d3748'>{html.escape(lo_lbl)}</text>"
        f"<text x='{w - pad_r}' y='{h - 6}' font-size='10' text-anchor='end' fill='#2d3748'>{html.escape(hi_lbl)}</text>"
        f"<text x='{pad_l - 4}' y='{pad_t + 8}' font-size='10' text-anchor='end' fill='#2d3748'>{max_c}</text>"
        f"</svg></div>"
    )


def emit_quality_report(out_dir: str | Path, metrics: dict[str, Any]) -> dict[str, Path]:
    """Emit deterministic offline report.json and self-contained report.html (zero external assets)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    arrays_for_hist = metrics.get("arrays_for_hist", {})
    histograms = {
        name: compute_histogram(arr, bins=12)
        for name, arr in sorted(arrays_for_hist.items())
    }
    before_missing = float(metrics.get("before_missing_pct", 0.0))
    after_missing = float(metrics.get("after_missing_pct", 0.0))
    exact_dups = int(metrics.get("exact_duplicates_dropped", 0))
    keyed_dups = int(metrics.get("keyed_conflicts_resolved", 0))
    outliers = int(metrics.get("outliers_clipped", 0))
    unit_fixes = list(metrics.get("unit_fixes", []))
    unit_ambiguities = list(metrics.get("unit_ambiguities", []))
    interp_frac = float(metrics.get("interpolated_fraction", 0.0))
    long_gaps = int(metrics.get("long_gap_steps", 0))
    precip_long_gaps = int(metrics.get("precip_long_gap_steps", 0))
    off_grid_dropped = int(metrics.get("off_grid_rows_dropped", 0))
    dq_score = compute_dq_score(after_missing, interp_frac, outliers, long_gaps)

    report_payload = {
        "schema": "witness_m1_quality_report_v1",
        "before_missing_pct": round(before_missing, 4),
        "after_missing_pct": round(after_missing, 4),
        "exact_duplicates_dropped": exact_dups,
        "keyed_conflicts_resolved": keyed_dups,
        "outliers_clipped": outliers,
        "unit_fixes": unit_fixes,
        "unit_ambiguities": unit_ambiguities,
        "interpolated_fraction": round(interp_frac, 4),
        "long_gap_steps": long_gaps,
        "precip_long_gap_steps": precip_long_gaps,
        "off_grid_rows_dropped": off_grid_dropped,
        "dq_score": dq_score,
        "dq_note": "[ASSUMPTION] Composite heuristic in [0, 1]; see src/witness_data/report.py",
        "histograms": histograms,
    }
    json_path = write_json_canonical(out / "report.json", report_payload)

    hist_html = "\n".join(_render_svg_histogram(k, v) for k, v in histograms.items())
    fixes_html = "".join(f"<li><code>{html.escape(str(fx))}</code></li>" for fx in unit_fixes) or "<li>None</li>"
    ambig_html = "".join(f"<li><code>{html.escape(str(a))}</code></li>" for a in unit_ambiguities) or "<li>None</li>"
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>WITNESS M1 Data Quality Report</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px; color: #1a202c; background: #f7fafc; }}
  h1, h2 {{ margin: 0 0 12px 0; }}
  table {{ border-collapse: collapse; width: 100%; max-width: 680px; background: #fff; margin-bottom: 20px; }}
  th, td {{ border: 1px solid #cbd5e0; padding: 8px 12px; text-align: left; }}
  th {{ background: #edf2f7; }}
  .grid {{ display: flex; flex-wrap: wrap; gap: 16px; }}
  .card {{ background: #fff; border: 1px solid #cbd5e0; border-radius: 6px; padding: 12px; }}
  .note {{ font-size: 0.9em; color: #4a5568; }}
</style>
</head>
<body>
<h1>WITNESS M1 Data Quality Report</h1>
<p class="note">Offline self-contained report. Zero network calls. DQ Score: <strong>{dq_score:.4f}</strong> [ASSUMPTION composite metric].</p>
<table>
  <tr><th>Metric</th><th>Value</th></tr>
  <tr><td>Missing % (before)</td><td>{before_missing:.4f}%</td></tr>
  <tr><td>Missing % (after)</td><td>{after_missing:.4f}%</td></tr>
  <tr><td>Exact duplicates dropped</td><td>{exact_dups}</td></tr>
  <tr><td>Keyed conflicts resolved</td><td>{keyed_dups}</td></tr>
  <tr><td>Outliers clipped</td><td>{outliers}</td></tr>
  <tr><td>Interpolated fraction</td><td>{interp_frac:.4f}</td></tr>
  <tr><td>Long-gap steps (&gt;6h)</td><td>{long_gaps}</td></tr>
  <tr><td>Precip long-gap steps (&gt;6h)</td><td>{precip_long_gaps}</td></tr>
  <tr><td>Off-grid rows dropped</td><td>{off_grid_dropped}</td></tr>
  <tr><td>DQ Score</td><td>{dq_score:.4f}</td></tr>
</table>
<h2>Unit &amp; Convention Fixes</h2>
<ul>{fixes_html}</ul>
<h2>Unit Ambiguities</h2>
<ul>{ambig_html}</ul>
<h2>Distributions</h2>
<div class="grid">{hist_html}</div>
</body>
</html>
"""
    html_path = out / "report.html"
    html_path.write_text(page, encoding="utf-8", newline="\n")
    return {"report_json": json_path, "report_html": html_path}


def emit_dataset_traceability(
    out_dir: str | Path,
    rows: list[dict[str, str]] | None = None,
    default_tag: str | None = None,
) -> Path:
    """Emit dataset_traceability.csv mapping core dataset -> array -> consuming module."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "dataset_traceability.csv"
    if rows is not None:
        data = rows
    elif default_tag is not None:
        data = [
            {**r, "tag": default_tag if r["artifact_file"] in ("Landscape.npz", "Weather.npz") else r["tag"]}
            for r in TRACEABILITY_ROWS
        ]
    else:
        data = TRACEABILITY_ROWS
    cols = ["core_dataset", "array_name", "artifact_file", "consuming_module", "tag"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(data)
    return path

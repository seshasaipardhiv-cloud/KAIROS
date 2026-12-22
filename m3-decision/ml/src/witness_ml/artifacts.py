"""ML Rule v2 #10 per-model artifact bundler:
model_card.md, train_manifest.json, metrics.json, calibration.png, ablation.csv,
scaling_curve.json, and scaling_curve.png (100% offline matplotlib Agg).
"""

from __future__ import annotations

import csv
import json
import textwrap
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _write_json(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, sort_keys=True, indent=2, ensure_ascii=True) + "\n", encoding="utf-8", newline="\n")
    return path


def save_calibration_plot(
    out_path: Path,
    title: str,
    xs: list[float],
    ys: list[float],
    xlabel: str = "Predicted / Expected",
    ylabel: str = "Observed",
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.0, 4.0))
    if xs and ys:
        if len(xs) != len(ys):
            raise ValueError(f"Calibration plot xs/ys length mismatch: {len(xs)} vs {len(ys)}")
        if any(not (x == x and y == y and abs(x) != float("inf") and abs(y) != float("inf")) for x, y in zip(xs, ys)):
            raise ValueError("Calibration plot requires finite xs and ys")
        lo = float(min(min(xs), min(ys)))
        hi = float(max(max(xs), max(ys)))
        if hi <= lo:
            hi = lo + 1.0
        ax.plot([lo, hi], [lo, hi], "--", color="#718096", label="Ideal diagonal")
        ax.plot(xs, ys, "o-", color="#2b6cb0", label="Measured")
    ax.set_title(textwrap.fill(title, width=48), fontsize=9)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def save_scaling_plot(
    out_path: Path,
    title: str,
    sizes: list[int],
    values: list[float],
    xlabel: str = "Training scenarios",
    ylabel: str = "Held-out metric",
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    if sizes and values:
        ax.plot(sizes, values, "s-", color="#2f855a", linewidth=2)
    ax.set_title(textwrap.fill(title, width=48), fontsize=9)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def write_model_bundle(
    bundle_dir: str | Path,
    model_name: str,
    tag: str,
    manifest: dict[str, Any],
    metrics: dict[str, Any],
    ablation_rows: list[dict[str, Any]],
    scaling_data: dict[str, Any],
    calibration_xy: tuple[list[float], list[float], str, str],
    notes: str = "",
) -> Path:
    """Write all required Rule #10 artifacts for one model."""
    out = Path(bundle_dir)
    out.mkdir(parents=True, exist_ok=True)

    _write_json(out / "train_manifest.json", manifest)
    _write_json(out / "metrics.json", metrics)
    _write_json(out / "scaling_curve.json", scaling_data)

    # Ablation CSV (remove stale file if ablation_rows is empty)
    ab_path = out / "ablation.csv"
    if ablation_rows:
        cols = list(ablation_rows[0].keys())
        with ab_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cols)
            writer.writeheader()
            writer.writerows(ablation_rows)
    elif ab_path.exists():
        ab_path.unlink()

    cx, cy, cxl, cyl = calibration_xy
    save_calibration_plot(out / "calibration.png", f"{model_name} Calibration ({tag})", cx, cy, xlabel=cxl, ylabel=cyl)

    s_sizes = list(scaling_data.get("sizes", []))
    s_vals = list(scaling_data.get("values", []))
    save_scaling_plot(
        out / "scaling_curve.png",
        f"{model_name} Scaling Curve",
        s_sizes,
        s_vals,
        xlabel=str(scaling_data.get("xlabel", "Training scenarios")),
        ylabel=str(scaling_data.get("ylabel", "Metric")),
    )

    ab_md_lines = []
    if ablation_rows:
        headers = list(ablation_rows[0].keys())
        ab_md_lines.append("| " + " | ".join(headers) + " |")
        ab_md_lines.append("| " + " | ".join("---" for _ in headers) + " |")
        for row in ablation_rows:
            ab_md_lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")

    lines = [
        f"# Model Card: {model_name}",
        "",
        f"- **Provenance tag:** `{tag}`",
        f"- **Compute tier:** `{manifest.get('compute_tier')}` (`device={manifest.get('device')}`)",
        f"- **Git SHA:** `{manifest.get('git_sha')}`",
        f"- **Config hash:** `{manifest.get('config_hash')}`",
        f"- **Params:** `{manifest.get('params')}` | **Forward FLOPs:** `{manifest.get('flops')}` | **Wall time (s):** `{manifest.get('wall_time_s')}`",
        f"- **ONNX parity max abs diff:** `{(manifest.get('onnx_parity') or {}).get('max_abs_diff')}` (`runtime={(manifest.get('onnx_parity') or {}).get('runtime')}`)",
        "- **Safety gate bypass:** Never (all actions pass `safety.enforce_safety_gates`)",
        "- **OOD fallback:** Deterministic `tuned_heuristic_actions`",
        "",
        "## Metrics",
        "",
        "| Metric | Value |",
        "| --- | --- |",
    ]
    for k, v in sorted(metrics.items()):
        if isinstance(v, (dict, list)):
            continue
        lines.append(f"| `{k}` | `{v}` |")

    if ab_md_lines:
        lines.extend(["", "## Ablation Table", "", *ab_md_lines])

    artifact_items = [
        "- `train_manifest.json`",
        "- `metrics.json`",
        "- `calibration.png`",
        "- `scaling_curve.json` & `scaling_curve.png`",
    ]
    if ablation_rows:
        artifact_items.insert(3, "- `ablation.csv`")
    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            *artifact_items,
            "",
            "## Limitations & Assumptions",
            "",
            "- Trained strictly on the deterministic stub wildfire engine (`tag=simulated-trained`).",
            "- Performance on real-world wildfire physics (`m2-physics` integration / real events) is unverified.",
            "- Offline prototype; no absolute operational bounds claimed.",
        ]
    )
    if notes:
        lines.extend(["", "## Notes", "", notes])
    lines.append("")
    (out / "model_card.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return out

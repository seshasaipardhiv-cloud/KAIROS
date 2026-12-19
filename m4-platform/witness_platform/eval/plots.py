"""Offline matplotlib Agg forest plot generator."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_forest_plot(report: Mapping[str, Any], out_path: Path) -> Path:
    deltas = list(report.get("deltas", []))
    fig, ax = plt.subplots(figsize=(8, max(3.2, 0.55 * max(1, len(deltas)) + 1.4)))
    if not deltas:
        ax.text(0.5, 0.5, "No strategy deltas available", ha="center", va="center")
    else:
        y_pos = list(range(len(deltas)))
        labels = [d["strategy"] for d in deltas]
        means = [d["mean_delta"] for d in deltas]
        lo_err = [d["mean_delta"] - d["ci95_low"] for d in deltas]
        hi_err = [d["ci95_high"] - d["mean_delta"] for d in deltas]
        colors = ["#1f7a5c" if d["significant_0_05"] and d["mean_delta"] < 0 else "#4f6272" for d in deltas]

        ax.axvline(0.0, color="#c0392b", linestyle="--", linewidth=1.2, label="No effect (0)")
        for y, m, le, he, col in zip(y_pos, means, lo_err, hi_err, colors):
            ax.errorbar(m, y, xerr=[[le], [he]], fmt="o", color=col, capsize=4, markersize=6, linewidth=1.6)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlabel(f"Mean Δ {report['metric']} ({report['strategy'] if 'strategy' in report else 'strategy'} - {report['baseline']}) [95% bootstrap CI]")
        ax.set_title("WITNESS Paired Strategy Deltas [SIMULATED MOCK DATA]")
        ax.grid(axis="x", alpha=0.3)
        ax.legend(loc="best", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path

"""Paired Common-Random-Numbers (CRN) evaluation statistics harness (S4).

Key properties:
- Unit of analysis = scenario (mean across seeds within each scenario).
- Paired bootstrap 95% CIs over scenario-level deltas (strategy - baseline).
- Wilcoxon signed-rank test with Holm-Bonferroni correction across comparisons.
- Effect sizes: paired Cohen's d_z and rank-biserial correlation.
- Right-censored containment time statistics (censoring rate, fraction contained, RMST).
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats

from witness_platform.mocks.mock_runs import simulate_mock_run

from .plots import save_forest_plot


def paired_runner(
    strategy: str,
    scenario_id: str,
    seed: int,
    grid: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Default mock paired runner interface: (strategy, scenario, seed) -> Metrics."""
    return simulate_mock_run(scenario_id=scenario_id, strategy=strategy, seed=seed, grid=grid, **kwargs)["metrics"]


def holm_correction(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values (preserves original order)."""
    m = len(p_values)
    if m == 0:
        return []
    for i, p in enumerate(p_values):
        pf = float(p)
        if not math.isfinite(pf) or pf < 0.0 or pf > 1.0:
            raise ValueError(f"p_values[{i}] must be finite and in [0, 1], got {p!r}")
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        factor = m - rank
        val = min(1.0, max(running_max, float(p) * factor))
        running_max = val
        adjusted[orig_idx] = val
    return adjusted


def censoring_stats(values: Sequence[float | None], horizon_min: float) -> dict[str, float]:
    """Right-censored containment time summary up to horizon_min."""
    n = len(values)
    if n == 0:
        return {
            "n": 0,
            "fraction_contained": 0.0,
            "censoring_rate": 0.0,
            "restricted_mean_min": 0.0,
            "median_contained_min": 0.0,
            "horizon_min": float(horizon_min),
        }
    contained = [float(v) for v in values if v is not None and math.isfinite(float(v)) and float(v) <= horizon_min]
    censored = n - len(contained)
    restricted = [
        float(v) if (v is not None and math.isfinite(float(v)) and float(v) <= horizon_min) else float(horizon_min)
        for v in values
    ]
    return {
        "n": int(n),
        "fraction_contained": float(len(contained) / n),
        "censoring_rate": float(censored / n),
        "restricted_mean_min": float(np.mean(restricted)),
        "median_contained_min": float(np.median(contained)) if contained else float("nan"),
        "horizon_min": float(horizon_min),
    }


def _bootstrap_mean_ci(
    diffs: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    n = diffs.size
    if n == 0:
        return (0.0, 0.0)
    if n == 1 or np.allclose(diffs, diffs[0]):
        v = float(diffs[0])
        return (v, v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diffs[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return (lo, hi)


def _rank_biserial(diffs: np.ndarray) -> float:
    nonzero = diffs[np.abs(diffs) > 1e-12]
    if nonzero.size == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(nonzero))
    w_pos = float(np.sum(ranks[nonzero > 0]))
    w_neg = float(np.sum(ranks[nonzero < 0]))
    denom = w_pos + w_neg
    return float((w_pos - w_neg) / denom) if denom > 0 else 0.0


def evaluate_paired_runs(
    records: Sequence[Mapping[str, Any]],
    baseline: str = "B0",
    metric: str = "J",
    n_boot: int = 2000,
    seed: int = 42,
    horizon_min: float | None = None,
) -> dict[str, Any]:
    """Evaluate paired runs grouped by scenario (mean over seeds per scenario)."""
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    horizons: list[float] = []
    for rec in records:
        grouped[str(rec["strategy"])][str(rec["scenario_id"])].append(dict(rec["metrics"]))
        if "horizon_min" in rec and rec["horizon_min"] is not None:
            horizons.append(float(rec["horizon_min"]))
    if horizon_min is not None:
        resolved_horizon = float(horizon_min)
    elif horizons:
        resolved_horizon = float(max(horizons))
    else:
        raise ValueError("Missing horizon_min in records and no explicit horizon_min provided")
    horizon_min = resolved_horizon

    if baseline not in grouped:
        raise ValueError(f"Baseline strategy '{baseline}' not found in records")

    strategies = sorted(grouped.keys(), key=lambda s: (0 if s == baseline else 1, s))
    summary_rows: list[dict[str, Any]] = []
    scenario_means: dict[str, dict[str, float]] = {}

    for strat in strategies:
        scn_vals: dict[str, float] = {}
        scn_burned: list[float] = []
        scn_assets: list[float] = []
        all_tcontain: list[float | None] = []
        for scn_id, m_list in sorted(grouped[strat].items()):
            vals = [float(m[metric]) for m in m_list]
            scn_vals[scn_id] = float(np.mean(vals))
            scn_burned.append(float(np.mean([float(m["burned_ha"]) for m in m_list])))
            scn_assets.append(float(np.mean([float(m["assets_lost"]) for m in m_list])))
            all_tcontain.extend(m.get("t_contain_min") for m in m_list)
        scenario_means[strat] = scn_vals
        arr = np.asarray(list(scn_vals.values()), dtype=np.float64)
        c_stats = censoring_stats(all_tcontain, horizon_min=horizon_min)
        summary_rows.append(
            {
                "strategy": strat,
                "n_scenarios": int(arr.size),
                "metric": metric,
                "mean": round(float(np.mean(arr)), 6),
                "median": round(float(np.median(arr)), 6),
                "std": round(float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0, 6),
                "worst10_p90": round(float(np.quantile(arr, 0.90)), 6),
                "mean_burned_ha": round(float(np.mean(scn_burned)), 6),
                "mean_assets_lost": round(float(np.mean(scn_assets)), 6),
                "fraction_contained": round(c_stats["fraction_contained"], 6),
                "censoring_rate": round(c_stats["censoring_rate"], 6),
                "rmst_contain_min": round(c_stats["restricted_mean_min"], 6),
            }
        )

    base_scns = scenario_means[baseline]
    delta_rows: list[dict[str, Any]] = []
    raw_ps: list[float] = []

    for i, strat in enumerate(strategies):
        if strat == baseline:
            continue
        common = sorted(set(base_scns.keys()) & set(scenario_means[strat].keys()))
        if not common:
            raise ValueError(f"No common scenarios between baseline '{baseline}' and strategy '{strat}'")
        diffs = np.asarray([scenario_means[strat][s] - base_scns[s] for s in common], dtype=np.float64)
        mean_d = float(np.mean(diffs))
        median_d = float(np.median(diffs))
        std_d = float(np.std(diffs, ddof=1)) if diffs.size > 1 else 0.0
        cohen_dz = float(mean_d / std_d) if std_d > 1e-12 else 0.0
        r_rb = _rank_biserial(diffs)
        ci_lo, ci_hi = _bootstrap_mean_ci(diffs, n_boot=n_boot, seed=seed + i)
        wilcoxon_note: str | None = None
        if np.allclose(diffs, 0.0):
            p_raw = 1.0
            wilcoxon_note = "all_zero_diffs"
        else:
            try:
                p_raw = float(stats.wilcoxon(diffs, zero_method="wilcox", alternative="two-sided").pvalue)
            except ValueError as exc:
                p_raw = 1.0
                wilcoxon_note = f"wilcoxon_value_error: {exc}"
        raw_ps.append(p_raw)
        delta_rows.append(
            {
                "strategy": strat,
                "baseline": baseline,
                "metric": metric,
                "n_scenarios": len(common),
                "mean_delta": round(mean_d, 6),
                "median_delta": round(median_d, 6),
                "ci95_low": round(ci_lo, 6),
                "ci95_high": round(ci_hi, 6),
                "cohen_dz": round(cohen_dz, 6),
                "rank_biserial": round(r_rb, 6),
                "worst10_delta_p90": round(float(np.quantile(diffs, 0.90)), 6),
                "p_raw": round(p_raw, 8),
                "p_holm": 1.0,  # filled below
                "significant_0_05": False,
                "wilcoxon_note": wilcoxon_note,
            }
        )

    adj_ps = holm_correction(raw_ps)
    for row, p_adj in zip(delta_rows, adj_ps):
        row["p_holm"] = round(p_adj, 8)
        row["significant_0_05"] = bool(p_adj < 0.05)

    return {
        "provenance": "simulated",
        "baseline": baseline,
        "metric": metric,
        "unit_of_analysis": "scenario (mean over seeds)",
        "horizon_min": horizon_min,
        "n_boot": n_boot,
        "summary": summary_rows,
        "deltas": delta_rows,
    }


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _render_results_md(report: Mapping[str, Any]) -> str:
    lines = [
        "# Evaluation Results (SIMULATED MOCK DATA)",
        "",
        "> **Provenance:** `simulated` — generated from M4 deterministic mock runs for harness verification.",
        f"> **Baseline:** `{report['baseline']}` | **Metric:** `{report['metric']}` (lower is better `[ASSUMPTION]`) | **Unit of analysis:** {report['unit_of_analysis']}",
        f"> **Horizon:** `{report['horizon_min']}` min | **Bootstrap resamples:** `{report['n_boot']}`",
        "",
        "## Strategy Summary",
        "",
        "| Strategy | Scenarios | Mean | Median | Worst-10% (p90) | Burned (ha) | Assets Lost | Contained | Censored | RMST Contain (min) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in report["summary"]:
        lines.append(
            f"| `{r['strategy']}` | {r['n_scenarios']} | {r['mean']:.3f} | {r['median']:.3f} | "
            f"{r['worst10_p90']:.3f} | {r['mean_burned_ha']:.3f} | {r['mean_assets_lost']:.3f} | "
            f"{r['fraction_contained']:.2f} | {r['censoring_rate']:.2f} | {r['rmst_contain_min']:.2f} |"
        )
    lines.extend(
        [
            "",
            f"## Paired Deltas vs `{report['baseline']}` (Wilcoxon + Holm)",
            "",
            "| Strategy | Mean Δ | Median Δ | 95% CI Low | 95% CI High | Cohen d_z | Rank-biserial | p_raw | p_holm | Sig (0.05) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        ]
    )
    for d in report["deltas"]:
        lines.append(
            f"| `{d['strategy']}` | {d['mean_delta']:.3f} | {d['median_delta']:.3f} | "
            f"{d['ci95_low']:.3f} | {d['ci95_high']:.3f} | {d['cohen_dz']:.3f} | "
            f"{d['rank_biserial']:.3f} | {d['p_raw']:.4g} | {d['p_holm']:.4g} | "
            f"{'YES' if d['significant_0_05'] else 'NO'} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_eval_outputs(report: Mapping[str, Any], out_dir: str | Path) -> dict[str, Path]:
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    summary_csv = dest / "summary.csv"
    deltas_csv = dest / "deltas.csv"
    eval_json = dest / "eval_summary.json"
    results_md = dest / "results.md"
    forest_png = dest / "forest_plot.png"

    _write_csv(summary_csv, report["summary"])
    _write_csv(deltas_csv, report["deltas"])
    eval_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    results_md.write_text(_render_results_md(report), encoding="utf-8")
    save_forest_plot(report, forest_png)
    return {
        "summary_csv": summary_csv,
        "deltas_csv": deltas_csv,
        "eval_json": eval_json,
        "results_md": results_md,
        "forest_plot": forest_png,
    }

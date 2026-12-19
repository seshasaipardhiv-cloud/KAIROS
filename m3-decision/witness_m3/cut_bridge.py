"""S4/S5 Python bridge to the offline Rust containment-line planner (`witness-cut`)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from .contract import ArrivalFields, CellState

RUST_BIN = Path(__file__).resolve().parents[1] / "rust" / "target" / "release" / "witness-cut"


def build_cut_instance(
    *,
    instance_id: str,
    state: np.ndarray,
    arrival: ArrivalFields,
    assets: list[dict[str, Any]],
    cell_build_time_s: float = 60.0,
    travel_s: float = 60.0,
    egress_s: float = 60.0,
    boundary_is_anchor: bool = True,
    safety_margin_fraction: float = 0.0,
) -> dict[str, Any]:
    """Build a JSON-serializable CutInstance from grid state and ArrivalFields."""
    h, w = state.shape
    fires = [list(map(int, p)) for p in np.argwhere(state == CellState.BURNING)]
    barriers = [list(map(int, p)) for p in np.argwhere(state == CellState.BARRIER)]
    asset_cells = [[int(a["cell"][0]), int(a["cell"][1])] for a in assets]
    # Exclude any asset that is already burning to keep the cut problem well-posed
    burning_set = {tuple(f) for f in fires}
    asset_cells = [a for a in asset_cells if tuple(a) not in burning_set]

    p20_flat: list[float | None] = [
        float(v) if np.isfinite(v) else None for v in arrival.p20.reshape(-1)
    ]
    return {
        "instance_id": instance_id,
        "rows": int(h),
        "cols": int(w),
        "fires": fires,
        "assets": asset_cells,
        "barriers": barriers,
        "cell_build_time_s": [float(cell_build_time_s)] * (h * w),
        "p20_s": p20_flat,
        "travel_s": float(travel_s),
        "egress_s": float(egress_s),
        "boundary_is_anchor": bool(boundary_is_anchor),
        "safety_margin_fraction": float(safety_margin_fraction),
    }


def solve_cut_with_rust(instance: dict[str, Any], *, binary: Path | None = None) -> dict[str, Any]:
    """Invoke the compiled offline `witness-cut` binary via stdin/stdout JSON."""
    bin_path = binary if binary is not None else RUST_BIN
    if not bin_path.is_file():
        raise FileNotFoundError(
            f"Rust binary not found at {bin_path}. Build with `cargo build --release` in m3-decision/rust."
        )
    proc = subprocess.run(
        [str(bin_path), "-"],
        input=json.dumps(instance),
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(proc.stdout)


def extract_line_target_cells(solution: dict[str, Any], state: np.ndarray) -> list[tuple[int, int]]:
    """Extract ordered unburned primal cells adjacent to non-anchor cut edges for dispatch."""
    h, w = state.shape
    edges = solution.get("feasible_edges") if solution.get("is_partial") else solution.get("cut_edges", [])
    seen: set[tuple[int, int]] = set()
    targets: list[tuple[int, int]] = []
    enclosed = {tuple(c) for c in solution.get("enclosed_cells", [])}
    for e in edges:
        if e.get("is_anchor"):
            continue
        # Prefer building line on the outside unburned cell
        for key in ("primal_b", "primal_a"):
            rc = e.get(key)
            if rc is None:
                continue
            r, c = int(rc[0]), int(rc[1])
            if not (0 <= r < h and 0 <= c < w):
                continue
            if (r, c) in enclosed or (r, c) in seen:
                continue
            if state[r, c] == CellState.UNBURNED:
                seen.add((r, c))
                targets.append((r, c))
                break
    return targets

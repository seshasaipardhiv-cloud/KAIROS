"""S4/S5 Python bridge to the offline Rust containment-line planner (`witness-cut`)."""

from __future__ import annotations

import json
import math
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
    if arrival.p20.shape != (h, w):
        raise ValueError(f"arrival.p20 shape {arrival.p20.shape} != state shape {(h, w)}")
    if not (math.isfinite(cell_build_time_s) and cell_build_time_s >= 0.0):
        raise ValueError(f"cell_build_time_s must be finite >= 0, got {cell_build_time_s}")
    if not (math.isfinite(travel_s) and travel_s >= 0.0):
        raise ValueError(f"travel_s must be finite >= 0, got {travel_s}")
    if not (math.isfinite(egress_s) and egress_s >= 0.0):
        raise ValueError(f"egress_s must be finite >= 0, got {egress_s}")
    if not (math.isfinite(safety_margin_fraction) and 0.0 <= safety_margin_fraction < 1.0):
        raise ValueError(f"safety_margin_fraction must be in [0, 1), got {safety_margin_fraction}")

    fires = [list(map(int, p)) for p in np.argwhere(state == CellState.BURNING)]
    barriers = [list(map(int, p)) for p in np.argwhere(state == CellState.BARRIER)]
    asset_cells = [[int(a["cell"][0]), int(a["cell"][1])] for a in assets]
    # Exclude any asset that is already burning to keep the cut problem well-posed
    burning_set = {tuple(f) for f in fires}
    asset_cells = [a for a in asset_cells if tuple(a) not in burning_set]

    # Fail closed on NaN (treat as 0.0 immediate arrival) and keep +inf as None (never arrives)
    p20_flat: list[float | None] = []
    for v in arrival.p20.reshape(-1):
        fv = float(v)
        if math.isnan(fv) or (math.isinf(fv) and fv < 0.0):
            p20_flat.append(0.0)
        elif math.isinf(fv):
            p20_flat.append(None)
        else:
            p20_flat.append(max(0.0, fv))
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


def solve_cut_with_rust(
    instance: dict[str, Any],
    *,
    binary: Path | None = None,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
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
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"witness-cut failed (rc={proc.returncode}): {proc.stderr.strip()}")
    return json.loads(proc.stdout)


def extract_line_target_cells(
    solution: dict[str, Any],
    state: np.ndarray,
    *,
    protected_assets: set[tuple[int, int]] | None = None,
    close_diagonals: bool = True,
) -> list[tuple[int, int]]:
    """Extract ordered unburned primal cells adjacent to non-anchor cut edges for dispatch.

    When `close_diagonals=True` (default, matching 8-connected fire spread in StubEngine),
    adds diagonal corner-closure cells at L-bends of the cut so fire cannot leap diagonally
    between two orthogonally adjacent barrier cells. Protected asset cells are never targeted
    for line construction (avoiding bulldozing assets).
    """
    h, w = state.shape
    assets = protected_assets or set()
    edges = solution.get("feasible_edges") if solution.get("is_partial") else solution.get("cut_edges", [])
    seen: set[tuple[int, int]] = set()
    targets: list[tuple[int, int]] = []
    enclosed = {(int(c[0]), int(c[1])) for c in solution.get("enclosed_cells", [])}
    for e in edges:
        if e.get("is_anchor"):
            continue
        pa = e.get("primal_a")
        pb = e.get("primal_b")
        picked = False
        # Prefer building line on the outside unburned non-asset cell
        for rc in (pb, pa):
            if rc is None:
                continue
            r, c = int(rc[0]), int(rc[1])
            if not (0 <= r < h and 0 <= c < w):
                continue
            if (r, c) in enclosed or (r, c) in seen or (r, c) in assets:
                continue
            if state[r, c] == CellState.UNBURNED:
                seen.add((r, c))
                targets.append((r, c))
                picked = True
                break
        # Non-anchor exterior boundary edge: keep the in-bounds unburned non-asset cell
        if not picked and (pa is None or pb is None):
            rc = pa if pb is None else pb
            if rc is not None:
                r, c = int(rc[0]), int(rc[1])
                if (
                    0 <= r < h
                    and 0 <= c < w
                    and (r, c) not in seen
                    and (r, c) not in assets
                    and state[r, c] == CellState.UNBURNED
                ):
                    seen.add((r, c))
                    targets.append((r, c))

    if close_diagonals and targets and enclosed:
        # Seal every diagonal corner around an enclosed cell whose two orthogonal neighbors
        # are both blocked (built line or pre-existing barrier).
        existing_barriers = {
            (int(p[0]), int(p[1])) for p in np.argwhere(state == CellState.BARRIER)
        }
        blocked = existing_barriers | seen
        corners_to_add: list[tuple[int, int]] = []
        for er, ec in sorted(enclosed):
            for dr in (-1, 1):
                for dc in (-1, 1):
                    nr, nc = er + dr, ec + dc
                    if not (0 <= nr < h and 0 <= nc < w):
                        continue
                    diag = (nr, nc)
                    if diag in enclosed or diag in blocked or diag in assets:
                        continue
                    orth_a = (er + dr, ec)
                    orth_b = (er, ec + dc)
                    if orth_a in blocked and orth_b in blocked and state[nr, nc] == CellState.UNBURNED:
                        blocked.add(diag)
                        corners_to_add.append(diag)
        targets.extend(corners_to_add)
    return targets

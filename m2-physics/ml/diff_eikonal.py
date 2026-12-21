"""Model 6: DiffEikonal — differentiable anisotropic arrival-time solver (PyTorch autograd).

Physics solver (NOT ML-trained): soft-min Bellman-Ford relaxation over 8-connected
anisotropic travel times, matching toy_planner.directional_ros().
Supports:
- forward(ros_field, wind_xy, slope_xy, barrier_s, ign_mask, cell_m) -> arrival_min
- calibrate_ros_grad() vs black-box random-search/CMA-style baseline at equal wall-clock
- optimize_fireline_relaxed() with rounding to discrete feasible line + relaxation gap
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from toy_planner import NEIGHBORS_8, mtt_dijkstra


class DiffEikonal(nn.Module):
    """Differentiable anisotropic soft-min Bellman-Ford eikonal solver."""

    def __init__(self, n_iters: int = 36, tau: float = 0.15, max_time: float = 200.0) -> None:
        super().__init__()
        self.n_iters = int(n_iters)
        self.tau = float(tau)
        self.max_time = float(max_time)

    def _dir_ros_tensor(
        self,
        ros_base: torch.Tensor,
        wind_xy: tuple[float, float],
        slope_xy: torch.Tensor | None,
        dr: int,
        dc: int,
        wind_gain: float = 0.65,
        slope_gain: float = 0.45,
    ) -> torch.Tensor:
        norm = math.hypot(dr, dc)
        ux, uy = dc / norm, -dr / norm
        wx, wy = float(wind_xy[0]), float(wind_xy[1])
        w_mag = math.hypot(wx, wy)
        w_align = (ux * wx + uy * wy) / w_mag if w_mag > 1e-8 else 0.0
        w_fac = 1.0 + wind_gain * min(2.0, w_mag) * (0.5 + 0.5 * w_align) ** 2
        if slope_xy is not None:
            sx, sy = slope_xy[0], slope_xy[1]
            s_mag = torch.sqrt(sx * sx + sy * sy + 1e-12)
            s_align = (ux * sx + uy * sy) / s_mag.clamp_min(1e-6)
            s_fac = 1.0 + slope_gain * s_mag.clamp_max(1.5) * F.relu(s_align)
        else:
            s_fac = 1.0
        return (ros_base * w_fac * s_fac).clamp_min(0.05)

    def forward(
        self,
        ros_base: torch.Tensor,  # (R, C) positive
        ign_rc: tuple[int, int],
        wind_xy: tuple[float, float] = (0.0, 0.0),
        slope_xy: torch.Tensor | None = None,
        suppression_s: torch.Tensor | None = None,  # (R, C) in [0, 1]; 1 = firebreak
        cell_m: float = 50.0,
    ) -> torch.Tensor:
        rows, cols = ros_base.shape
        device, dtype = ros_base.device, ros_base.dtype
        # Soft barrier penalty: s=1 increases step travel time dramatically (differentiable!)
        if suppression_s is not None:
            slow_fac = 1.0 + 18.0 * suppression_s.clamp(0.0, 1.0)
        else:
            slow_fac = torch.ones_like(ros_base)

        # Precompute 8 directional step travel-time tensors (source -> target)
        # Pad helper via shifted tensors
        step_costs: list[tuple[int, int, torch.Tensor]] = []
        for dr, dc, dmult in NEIGHBORS_8:
            r_dir = self._dir_ros_tensor(ros_base, wind_xy, slope_xy, dr, dc)
            # Symmetric average along edge (dr, dc)
            r_eff = 0.5 * (r_dir + r_dir)  # base edge speed; refined with shift below
            if dr != 0 or dc != 0:
                padded_r = F.pad(r_dir.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="replicate")[0, 0]
                src_r = padded_r[1 - dr : 1 - dr + rows, 1 - dc : 1 - dc + cols]
                r_eff = 0.5 * (r_dir + src_r)
            cost = ((cell_m * dmult) / r_eff.clamp_min(0.05)) * slow_fac
            step_costs.append((dr, dc, cost))

        T = torch.full((rows, cols), self.max_time, device=device, dtype=dtype)
        ign_mask = torch.zeros((rows, cols), device=device, dtype=torch.bool)
        ign_mask[ign_rc[0], ign_rc[1]] = True
        T = torch.where(ign_mask, torch.zeros_like(T), T)

        for _ in range(self.n_iters):
            T_pad = F.pad(T.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="constant", value=self.max_time)[0, 0]
            cands = [T]
            for dr, dc, cost in step_costs:
                nbr_t = T_pad[1 - dr : 1 - dr + rows, 1 - dc : 1 - dc + cols]
                cands.append(nbr_t + cost)
            stack = torch.stack(cands, dim=0)
            if self.tau <= 1e-4:
                T_new = stack.min(dim=0).values
            else:
                T_new = -self.tau * torch.logsumexp(-stack / self.tau, dim=0)
            T = torch.where(ign_mask, torch.zeros_like(T_new), T_new.clamp(0.0, self.max_time))
        return T


def calibrate_ros_vs_blackbox(
    rows: int = 14,
    cols: int = 14,
    cell_m: float = 50.0,
    wall_budget_s: float = 0.8,
    seed: int = 7,
) -> dict[str, Any]:
    """S3(a): Calibrate a scalar/field ROS multiplier by DiffEikonal gradient descent vs black-box random search at equal wall-clock."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    true_mult = 1.45
    base_ros_np = np.full((rows, cols), 4.0, dtype=np.float32)
    wind_xy = (0.8, 0.4)
    ign = (rows // 2, cols // 4)
    obs_arrival = mtt_dijkstra(base_ros_np * true_mult, wind_xy=wind_xy, ignitions=[ign], cell_m=cell_m)
    # Observe 16 sparse cells
    obs_idx = [(int(r), int(c)) for r, c in zip(rng.integers(1, rows - 1, 16), rng.integers(1, cols - 1, 16))]
    obs_y = torch.tensor([float(obs_arrival[r, c]) for r, c in obs_idx], dtype=torch.float32)
    obs_r = torch.tensor([p[0] for p in obs_idx])
    obs_c = torch.tensor([p[1] for p in obs_idx])

    solver = DiffEikonal(n_iters=28, tau=0.05)
    base_ros_t = torch.from_numpy(base_ros_np)

    # Gradient descent
    log_m = torch.tensor(0.0, requires_grad=True)  # starts at mult=1.0
    opt = torch.optim.Adam([log_m], lr=0.12)
    t0 = time.perf_counter()
    gd_steps = 0
    while (time.perf_counter() - t0) < wall_budget_s and gd_steps < 40:
        opt.zero_grad()
        pred = solver(base_ros_t * torch.exp(log_m), ign, wind_xy=wind_xy, cell_m=cell_m)
        loss = F.mse_loss(pred[obs_r, obs_c], obs_y)
        loss.backward()
        opt.step()
        gd_steps += 1
    gd_time = time.perf_counter() - t0
    gd_mult = float(torch.exp(log_m).item())
    gd_err = abs(gd_mult - true_mult)

    # Black-box evolutionary/random search baseline at equal wall-clock
    t1 = time.perf_counter()
    best_m = 1.0
    best_l = float("inf")
    bb_evals = 0
    while (time.perf_counter() - t1) < max(0.05, gd_time):
        cand = float(rng.uniform(0.4, 2.8))
        arr = mtt_dijkstra(base_ros_np * cand, wind_xy=wind_xy, ignitions=[ign], cell_m=cell_m)
        l_val = float(np.mean([(arr[r, c] - float(obs_arrival[r, c])) ** 2 for r, c in obs_idx]))
        if l_val < best_l:
            best_l = l_val
            best_m = cand
        bb_evals += 1
    bb_time = time.perf_counter() - t1
    bb_err = abs(best_m - true_mult)

    return {
        "true_mult": true_mult,
        "gd_mult": round(gd_mult, 4),
        "gd_abs_err": round(gd_err, 4),
        "gd_steps": gd_steps,
        "gd_time_s": round(gd_time, 3),
        "bb_mult": round(best_m, 4),
        "bb_abs_err": round(bb_err, 4),
        "bb_evals": bb_evals,
        "bb_time_s": round(bb_time, 3),
    }


def optimize_fireline_relaxed(
    rows: int = 12,
    cols: int = 12,
    cell_m: float = 50.0,
    budget_cells: int = 6,
    seed: int = 11,
) -> dict[str, Any]:
    """S3(b): Relax suppression mask s in [0,1], optimize expected asset loss, round to discrete feasible line, verify with Dijkstra."""
    torch.manual_seed(seed)
    ros_np = np.full((rows, cols), 4.0, dtype=np.float32)
    wind_xy = (1.0, 0.0)
    ign = (rows // 2, 2)
    asset = np.zeros((rows, cols), dtype=np.float32)
    asset[rows // 2 - 2 : rows // 2 + 3, cols - 3 :] = 1.0
    asset_t = torch.from_numpy(asset)
    horizon = 65.0

    solver = DiffEikonal(n_iters=22, tau=0.10)
    logits = torch.full((rows, cols), -2.5, requires_grad=True)
    opt = torch.optim.Adam([logits], lr=0.25)
    ros_t = torch.from_numpy(ros_np)

    for _ in range(30):
        opt.zero_grad()
        s = torch.sigmoid(logits)
        s = s.clone()
        s[ign[0], ign[1]] = 0.0
        T = solver(ros_t, ign, wind_xy=wind_xy, suppression_s=s, cell_m=cell_m)
        # Differentiable asset loss: burned if T < horizon
        p_burn = torch.sigmoid((horizon - T) / 4.0)
        budget_pen = 0.6 * F.relu(s.sum() - float(budget_cells)) ** 2
        loss = (p_burn * asset_t).sum() + budget_pen
        loss.backward()
        opt.step()

    with torch.no_grad():
        s_rel = torch.sigmoid(logits)
        s_rel[ign[0], ign[1]] = 0.0
        T_rel = solver(ros_t, ign, wind_xy=wind_xy, suppression_s=s_rel, cell_m=cell_m)
        rel_loss = float((torch.sigmoid((horizon - T_rel) / 4.0) * asset_t).sum().item())

        # Round top-k cells to discrete feasible firebreak
        flat = s_rel.view(-1).numpy()
        top_idx = np.argsort(flat)[::-1][:budget_cells]
        bar = np.zeros((rows, cols), dtype=np.float32)
        for idx in top_idx:
            bar[idx // cols, idx % cols] = 1.0
        bar[ign[0], ign[1]] = 0.0

    arr_none = mtt_dijkstra(ros_np, wind_xy=wind_xy, ignitions=[ign], cell_m=cell_m)
    arr_disc = mtt_dijkstra(ros_np, wind_xy=wind_xy, barrier_mask=bar, ignitions=[ign], cell_m=cell_m)
    loss_none = float(np.sum((arr_none < horizon) * asset))
    loss_disc = float(np.sum((arr_disc < horizon) * asset))
    return {
        "budget_cells": int(budget_cells),
        "no_line_assets_burned": round(loss_none, 3),
        "relaxed_proxy_loss": round(rel_loss, 3),
        "discrete_assets_burned": round(loss_disc, 3),
        "relaxation_gap": round(loss_disc - rel_loss, 3),
        "assets_saved_vs_none": round(loss_none - loss_disc, 3),
    }

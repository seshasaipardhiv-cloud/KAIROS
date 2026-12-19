"""Phase 3: Improved EikonalOperator v2 (isolated — preserves v1 checkpoint untouched!).

Key scientifically motivated improvements over v1 (MAE 8.853m):
1. Closed-form anisotropic physics baseline T_base(x) = dist(x, ign) / R_dir_approx(x)
   passed as an explicit input channel AND used as the residual anchor:
     T_pred = relu(T_base + delta_T_theta)
2. Expanded training corpus (480 train / 64 val / 32 locked test — SAME 32 test scenarios
   as v1 for strictly paired apples-to-apples comparison!).
3. 3-level receptive field + cosine LR schedule + validation-only checkpoint selection.
4. Evaluates against: Constant mean, Physics baseline T_base alone, v1 checkpoint, and Dijkstra.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ML2_ROOT = Path(__file__).resolve().parents[1]
if str(ML2_ROOT) not in sys.path:
    sys.path.insert(0, str(ML2_ROOT))

from models.eikonal_operator import EikonalOperator, eikonal_operator_loss, pack_operator_inputs
from toy_planner import make_eikonal_scenario, mtt_dijkstra


def _approx_aniso_baseline(
    ros_base: np.ndarray,
    wind_xy: tuple[float, float],
    slope_xy: np.ndarray,
    ign: tuple[int, int],
    cell_m: float = 50.0,
    wind_gain: float = 0.65,
    slope_gain: float = 0.45,
) -> np.ndarray:
    """Fast vectorized analytical anisotropic straight-ray travel-time prior (no barrier)."""
    rows, cols = ros_base.shape
    yy, xx = np.mgrid[0:rows, 0:cols].astype(np.float32)
    dy_row = yy - float(ign[0])
    dx_col = xx - float(ign[1])
    dist_m = np.hypot(dy_row, dx_col) * float(cell_m)
    norm = np.maximum(np.hypot(dy_row, dx_col), 1e-6)
    ux = dx_col / norm
    uy = -dy_row / norm  # row 0 = north
    wx, wy = float(wind_xy[0]), float(wind_xy[1])
    w_mag = math.hypot(wx, wy)
    w_align = (ux * wx + uy * wy) / w_mag if w_mag > 1e-8 else 0.0
    s_mag = np.hypot(slope_xy[0], slope_xy[1])
    s_align = np.where(s_mag > 1e-8, (ux * slope_xy[0] + uy * slope_xy[1]) / np.maximum(s_mag, 1e-8), 0.0)
    w_fac = 1.0 + wind_gain * min(2.0, w_mag) * (0.5 + 0.5 * w_align) ** 2
    s_fac = 1.0 + slope_gain * np.minimum(1.5, s_mag) * np.maximum(0.0, s_align)
    # Blend local & ignition ROS for smoother heterogeneous prior
    r_eff = np.maximum(0.05, 0.5 * (ros_base + float(ros_base[ign[0], ign[1]])) * w_fac * s_fac)
    out = np.where(dist_m < 1e-4, 0.0, dist_m / r_eff)
    return np.ascontiguousarray(out, dtype=np.float32)


class _CB(nn.Module):
    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1),
            nn.GroupNorm(min(4, c_out), c_out),
            nn.GELU(),
            nn.Conv2d(c_out, c_out, 3, padding=1),
            nn.GroupNorm(min(4, c_out), c_out),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EikonalOperatorV2(nn.Module):
    """Physics-residual U-Net operator: arrival = relu(T_base + delta_T_theta)."""

    def __init__(self, in_chans: int = 8, base_ch: int = 24) -> None:
        super().__init__()
        self.enc1 = _CB(in_chans, base_ch)
        self.enc2 = _CB(base_ch, base_ch * 2)
        self.bot = _CB(base_ch * 2, base_ch * 4)
        self.dec2 = _CB(base_ch * 4 + base_ch * 2, base_ch * 2)
        self.dec1 = _CB(base_ch * 2 + base_ch, base_ch)
        self.head = nn.Conv2d(base_ch, 1, kernel_size=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor, t_base: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        b = self.bot(F.avg_pool2d(e2, 2))
        d2 = self.dec2(torch.cat([F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))
        delta = self.head(d1).squeeze(1) * 10.0
        return F.relu(t_base + delta)


def _build_set(n: int, base: int, rows: int = 16, cols: int = 16, cell_m: float = 50.0):
    xs, tbs, ys, rs, bs, igs, raws = [], [], [], [], [], [], []
    for i in range(n):
        sc = make_eikonal_scenario(base + i * 17, rows=rows, cols=cols, cell_m=cell_m)
        x7 = pack_operator_inputs(sc["ros_base"], sc["wind_xy"], sc["slope_xy"], sc["barrier"], sc["ign"], cell_m)
        tb = _approx_aniso_baseline(sc["ros_base"], sc["wind_xy"], sc["slope_xy"], sc["ign"], cell_m)
        xs.append(np.concatenate([x7, (tb / 50.0)[None, :, :]], axis=0))
        tbs.append(tb)
        ys.append(np.minimum(sc["arrival"], 200.0).astype(np.float32))
        rs.append(sc["ros_base"])
        bs.append(sc["barrier"])
        im = np.zeros((rows, cols), dtype=bool)
        im[sc["ign"][0], sc["ign"][1]] = True
        igs.append(im)
        raws.append(sc)
    return np.stack(xs), np.stack(tbs), np.stack(ys), np.stack(rs), np.stack(bs), np.stack(igs), raws


def main() -> int:
    t0 = time.perf_counter()
    torch.manual_seed(707)
    np.random.seed(707)
    rows, cols, cell_m = 16, 16, 50.0

    # Strictly disjoint splits; test matches v1 EXACTLY (32 scenarios, base 30_000)
    x_tr, tb_tr, y_tr, r_tr, b_tr, ig_tr, _ = _build_set(480, 10_000, rows, cols, cell_m)
    x_va, tb_va, y_va, r_va, b_va, ig_va, _ = _build_set(64, 20_000, rows, cols, cell_m)
    x_te, tb_te, y_te, r_te, b_te, ig_te, raws_te = _build_set(32, 30_000, rows, cols, cell_m)

    model = EikonalOperatorV2(in_chans=8, base_ch=24)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    epochs = 45
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    xt, tbt, yt, rt, bt, igt = map(torch.from_numpy, (x_tr, tb_tr, y_tr, r_tr, b_tr, ig_tr))
    xvt, tbvt, yvt, rvt, bvt, igvt = map(torch.from_numpy, (x_va, tb_va, y_va, r_va, b_va, ig_va))

    best_val = float("inf")
    best_sd = None
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), 24):
            idx = perm[i : i + 24]
            pred = model(xt[idx], tbt[idx])
            out = eikonal_operator_loss(pred, yt[idx], rt[idx], bt[idx], igt[idx], cell_m=cell_m, res_weight=0.02)
            opt.zero_grad()
            out["loss"].backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = float(eikonal_operator_loss(model(xvt, tbvt), yvt, rvt, bvt, igvt, cell_m=cell_m)["sup_l1"].item())
        if vl < best_val:
            best_val = vl
            best_sd = {k: v.clone() for k, v in model.state_dict().items()}
    assert best_sd is not None
    model.load_state_dict(best_sd)
    model.eval()

    xtt, tbtt, ytt, rtt, btt, igtt = map(torch.from_numpy, (x_te, tb_te, y_te, r_te, b_te, ig_te))
    valid_te = (b_te < 0.5) & (y_te < 199.0)
    base_mae = float(np.mean(np.abs(tb_te[valid_te] - y_te[valid_te])))
    const_mae = float(np.mean(np.abs(y_te[valid_te] - float(np.mean(y_tr[(b_tr < 0.5) & (y_tr < 199.0)])))))

    # Load v1 on exact same 32 test scenarios
    v1 = EikonalOperator(in_chans=7, base_ch=20)
    v1.load_state_dict(torch.load(ML2_ROOT / "artifacts/eikonal_operator/weights.pt", map_location="cpu", weights_only=True))
    v1.eval()
    with torch.no_grad():
        pred_v2 = model(xtt, tbtt)
        out_v2 = eikonal_operator_loss(pred_v2, ytt, rtt, btt, igtt, cell_m=cell_m)
        v2_mae = float(out_v2["sup_l1"].item())
        v2_rmse = float(torch.sqrt(out_v2["sup_mse"]).item())
        v2_res = float(out_v2["eik_res"].item())
        # Separate barrier vs no-barrier error
        has_bar = np.array([bool(np.any(b_te[i] > 0.5)) for i in range(len(b_te))])
        p_np = pred_v2.numpy()
        mae_nobar = float(np.mean(np.abs(p_np[~has_bar][valid_te[~has_bar]] - y_te[~has_bar][valid_te[~has_bar]]))) if np.any(~has_bar) else 0.0
        mae_bar = float(np.mean(np.abs(p_np[has_bar][valid_te[has_bar]] - y_te[has_bar][valid_te[has_bar]]))) if np.any(has_bar) else 0.0

        pred_v1 = v1(xtt[:, :7])
        v1_mae = float(eikonal_operator_loss(pred_v1, ytt, rtt, btt, igtt, cell_m=cell_m)["sup_l1"].item())

    # Batched CPU throughput vs Dijkstra
    t_op0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(5):
            _ = model(xtt, tbtt)
    op_fps = (5 * len(x_te)) / max(1e-6, time.perf_counter() - t_op0)
    t_dj0 = time.perf_counter()
    for sc in raws_te:
        _ = mtt_dijkstra(sc["ros_base"], wind_xy=sc["wind_xy"], slope_xy=sc["slope_xy"], barrier_mask=sc["barrier"], ignitions=[sc["ign"]], cell_m=cell_m)
    dj_fps = len(raws_te) / max(1e-6, time.perf_counter() - t_dj0)
    speedup = op_fps / max(1e-6, dj_fps)

    # Save v2 separately (preserving v1 untouched!)
    art = ML2_ROOT / "artifacts/eikonal_operator_v2"
    art.mkdir(parents=True, exist_ok=True)
    wp = art / "weights.pt"
    tp = art / "model.pt"
    torch.save(model.state_dict(), wp)
    with torch.no_grad():
        traced = torch.jit.trace(model, (xtt[:2], tbtt[:2]), strict=False, check_trace=False)
        traced.save(str(tp))
        rel = torch.jit.load(str(tp), map_location="cpu")
        ts_diff = float((model(xtt[:2], tbtt[:2]) - rel(xtt[:2], tbtt[:2])).abs().max().item())

    verdict = "KEPT" if (v2_mae <= 2.5 and speedup > 1.0) else ("PARTIAL" if v2_mae < min(v1_mae, base_mae) else "DROPPED")
    metrics = {
        "params": int(sum(p.numel() for p in model.parameters())),
        "wall_time_s": round(time.perf_counter() - t0, 3),
        "n_train": 480,
        "n_val": 64,
        "n_test": 32,
        "val_mae_min": round(best_val, 4),
        "test_mae_min": round(v2_mae, 4),
        "test_rmse_min": round(v2_rmse, 4),
        "test_mae_no_barrier": round(mae_nobar, 4),
        "test_mae_with_barrier": round(mae_bar, 4),
        "v1_test_mae_min": round(v1_mae, 4),
        "aniso_baseline_mae_min": round(base_mae, 4),
        "const_baseline_mae_min": round(const_mae, 4),
        "weak_eikonal_residual": round(v2_res, 4),
        "operator_cpu_fields_per_s": round(op_fps, 2),
        "dijkstra_cpu_fields_per_s": round(dj_fps, 2),
        "batched_cpu_speedup_vs_dijkstra": round(speedup, 3),
        "torchscript_max_abs_diff": ts_diff,
        "onnx_exported": False,
        "verdict": verdict,
        "tag": "simulated-trained",
    }
    (art / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (art / "model_card.md").write_text(
        f"# Model 5 v2 — `EikonalOperatorV2` (Physics-Residual U-Net)\n\n"
        f"- **Provenance:** `simulated-trained` (`480` train / `64` val / `32` locked test; v1 preserved untouched)\n"
        f"- **Parameters:** `{metrics['params']}`\n"
        f"- **Verdict:** **`{verdict}`** (target `<= 2.5` min MAE)\n"
        f"- **Test MAE:** **`{v2_mae:.3f}` min** (`RMSE {v2_rmse:.3f}`) vs v1 `{v1_mae:.3f}` vs aniso prior `{base_mae:.3f}` vs const `{const_mae:.3f}`\n"
        f"- **Breakdown:** no-barrier `{mae_nobar:.3f}` min | with-barrier `{mae_bar:.3f}` min\n"
        f"- **Batched CPU speedup vs Dijkstra:** **`{speedup:.2f}×`** (`{op_fps:.1f}` vs `{dj_fps:.1f}` fields/s)\n",
        encoding="utf-8",
    )
    cs = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(art.iterdir()) if p.is_file() and p.name != "checksums.sha256"]
    (art / "checksums.sha256").write_text("\n".join(cs) + "\n", encoding="utf-8")
    print(f"EikonalOperatorV2 -> {verdict} | MAE={v2_mae:.3f} (no_bar={mae_nobar:.3f}, bar={mae_bar:.3f}) vs v1={v1_mae:.3f} vs aniso_base={base_mae:.3f} | speedup={speedup:.2f}x | ts_diff={ts_diff:.2e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

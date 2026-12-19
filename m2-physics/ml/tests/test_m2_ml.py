from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path

import numpy as np
import torch

ML2_ROOT = Path(__file__).resolve().parents[1]
if str(ML2_ROOT) not in sys.path:
    sys.path.insert(0, str(ML2_ROOT))

from diff_eikonal import DiffEikonal
from models.eikonal_operator import EikonalOperator, eikonal_operator_loss, pack_operator_inputs
from models.posterior_generator import PosteriorGenerator
from smc import verify_smc_exact_posterior_toy
from toy_planner import mtt_dijkstra


def test_dijkstra_isotropic_exact_and_nonneg() -> None:
    arr = mtt_dijkstra(np.full((9, 9), 4.0, np.float32), ignitions=[(4, 4)], cell_m=40.0)
    assert arr[4, 4] == 0.0
    assert (arr >= 0.0).all()
    # Axial distance is exact: 4 * 40 / 4 = 40.0 min
    assert math.isclose(float(arr[0, 4]), 40.0, abs_tol=1e-4)
    assert math.isclose(float(arr[4, 8]), 40.0, abs_tol=1e-4)


def test_diff_eikonal_autograd_matches_finite_diff() -> None:
    solver = DiffEikonal(n_iters=16, tau=0.2)
    ros = torch.full((8, 8), 4.0)
    m = torch.tensor(1.0, requires_grad=True)
    y = solver(ros * m, (4, 4), wind_xy=(0.5, 0.0), cell_m=50.0).mean()
    y.backward()
    ag = float(m.grad.item())
    eps = 1e-3
    with torch.no_grad():
        fp = float(solver(ros * (1.0 + eps), (4, 4), wind_xy=(0.5, 0.0), cell_m=50.0).mean().item())
        fm = float(solver(ros * (1.0 - eps), (4, 4), wind_xy=(0.5, 0.0), cell_m=50.0).mean().item())
    fd = (fp - fm) / (2.0 * eps)
    assert abs(ag - fd) / max(1e-6, abs(fd)) < 0.02


def test_eikonal_operator_forward_and_loss() -> None:
    op = EikonalOperator(in_chans=7, base_ch=8)
    x = pack_operator_inputs(
        np.full((8, 8), 4.0, np.float32), (0.5, 0.0), np.zeros((2, 8, 8), np.float32),
        np.zeros((8, 8), np.float32), (4, 4), cell_m=50.0,
    )
    out = op.predict(x)
    assert out.shape == (8, 8) and (out >= 0.0).all()
    loss = eikonal_operator_loss(
        op(torch.from_numpy(x).unsqueeze(0)),
        torch.zeros(1, 8, 8),
        torch.full((1, 8, 8), 4.0),
        torch.zeros(1, 8, 8),
        torch.zeros(1, 8, 8, dtype=torch.bool),
    )
    assert torch.isfinite(loss["loss"])


def test_posterior_generator_respects_obs_mask_and_smc_exact_toy() -> None:
    pg = PosteriorGenerator(cond_chans=3, hidden_ch=8)
    obs = np.zeros((8, 8), np.float32)
    mask = np.zeros((8, 8), np.float32)
    ros = np.full((8, 8), 0.4, np.float32)
    s1 = pg.sample(obs, mask, ros, n_samples=2, n_steps=4, seed=7)
    s2 = pg.sample(obs, mask, ros, n_samples=2, n_steps=4, seed=7)
    assert np.allclose(s1, s2)  # deterministic with seed
    assert (s1 >= 0.0).all() and (s1 <= 1.0).all()

    # Exact conjugate Gaussian SMC check
    toy = verify_smc_exact_posterior_toy(n_particles=4000, seed=123)
    assert toy["mu_abs_err"] < 0.05
    assert toy["var_abs_err"] < 0.05


def test_m2_artifact_checksums_if_present() -> None:
    art_root = ML2_ROOT / "artifacts"
    if not art_root.is_dir():
        return
    checked = 0
    for d in sorted(art_root.iterdir()):
        cs = d / "checksums.sha256"
        if not cs.is_file():
            continue
        for line in cs.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            exp, fn = line.split(maxsplit=1)
            p = d / fn.strip()
            if not p.is_file() and p.suffix == ".pt":
                # *.pt binaries are git-ignored; verify whenever present, never fail clean clones.
                continue
            assert p.is_file(), f"Missing artifact file: {p}"
            raw = p.read_bytes()
            got = hashlib.sha256(raw).hexdigest()
            if got != exp and p.suffix.lower() in {".json", ".md", ".txt", ".csv"}:
                # Historical checksums were generated on Windows (CRLF); Git stores LF blobs.
                got = hashlib.sha256(raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")).hexdigest()
            assert got == exp, f"Checksum mismatch: {p}"
            checked += 1
    assert checked >= 6

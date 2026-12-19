from __future__ import annotations

import sys
from pathlib import Path

import torch

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from export import export_and_verify_parity
from models.fire_np import FireNP


def test_export_and_cpu_parity(tmp_path: Path) -> None:
    m = FireNP(feat_dim=4, hidden_dim=16, num_heads=4)
    cx = torch.randn(2, 6, 4)
    cy = torch.randn(2, 6, 1)
    qx = torch.randn(2, 8, 4)
    info = export_and_verify_parity(m, (cx, cy, qx), tmp_path / "exp")
    assert info["torchscript_parity_ok"] is True
    assert info["torchscript_max_abs_diff"] < 1e-4
    assert (tmp_path / "exp" / "weights.pt").is_file()
    assert (tmp_path / "exp" / "model.pt").is_file()

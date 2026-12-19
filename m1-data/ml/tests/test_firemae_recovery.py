"""Regression tests for isolated FireMAE recovery experiment (experiments/firemae_recovery/)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch

ML_ROOT = Path(__file__).resolve().parents[1]
REC_DIR = ML_ROOT / "experiments" / "firemae_recovery"
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))
if str(REC_DIR) not in sys.path:
    sys.path.insert(0, str(REC_DIR))

from corpus_factory import build_split_arrays
from firemae_v2 import FireMAEV2, FireMAEV2Config


def test_firemae_v2_visible_only_encoder_zero_leakage() -> None:
    """Changing masked input patches must produce identical visible-token encoder output."""
    torch.manual_seed(0)
    cfg = FireMAEV2Config(
        in_chans=8, patch_t=3, patch_h=8, patch_w=8,
        embed_dim=32, depth=2, num_heads=4, decoder_dim=32, decoder_depth=1,
    )
    m = FireMAEV2(cfg)
    m.eval()
    x1 = torch.rand(2, 6, 8, 16, 16)
    m.set_train_norm(x1)
    x2 = x1.clone()
    # Grid = (2, 2, 2) -> 8 patches. Mask patch 0 and patch 7.
    mask = torch.zeros((2, 8), dtype=torch.bool)
    mask[:, 0] = True
    mask[:, 7] = True
    x2[:, 0:3, :, 0:8, 0:8] = 9999.0
    x2[:, 3:6, :, 8:16, 8:16] = -9999.0

    with torch.no_grad():
        v1, _ = m.encode_visible(x1, mask)
        v2, _ = m.encode_visible(x2, mask)
    assert v1.shape == (2, 6, 32)
    assert torch.allclose(v1, v2, atol=1e-6), "Masked patch leaked into visible-only encoder!"


def test_firemae_v2_train_norm_and_cpu_forward() -> None:
    torch.manual_seed(1)
    cfg = FireMAEV2Config(
        in_chans=8, patch_t=2, patch_h=8, patch_w=8,
        embed_dim=32, depth=1, num_heads=4, decoder_dim=32, decoder_depth=1,
        loss_mode="normalized", obs_channel_weight=0.0,
    )
    m = FireMAEV2(cfg)
    x_tr = torch.randn(4, 6, 8, 16, 16) * 5.0 + 2.0
    m.set_train_norm(x_tr)
    assert torch.allclose(m.chan_mean, x_tr.mean(dim=(0, 1, 3, 4)), atol=1e-5)
    out = m.forward_mae(x_tr[:2], mask_ratio=0.6)
    assert torch.isfinite(out["loss"]) and torch.isfinite(out["raw_mse"])
    emb = m(x_tr[:2])
    assert emb.shape == (2, 32) and torch.isfinite(emb).all()


def test_firemae_recovery_splits_disjoint() -> None:
    tr = build_split_arrays("train", 160, 100_000, rows=32, cols=32, t_steps=6)
    va = build_split_arrays("val", 40, 200_000, rows=32, cols=32, t_steps=6)
    te = build_split_arrays("test", 48, 300_000, rows=32, cols=32, t_steps=6)
    for a, b in ((tr, va), (tr, te), (va, te)):
        assert len(set(a["scenario_ids"].tolist()) & set(b["scenario_ids"].tolist())) == 0
        assert len(set(a["seeds"].tolist()) & set(b["seeds"].tolist())) == 0


def test_firemae_recovery_artifacts_and_checksums() -> None:
    art = REC_DIR / "artifacts"
    assert art.is_dir(), "Run experiments/firemae_recovery/run_recovery.py first"
    cs = art / "checksums.sha256"
    assert cs.is_file()
    checked = 0
    for line in cs.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        exp, fn = line.split(maxsplit=1)
        p = art / fn.strip()
        if not p.is_file() and p.suffix == ".pt":
            # *.pt binaries are git-ignored; verify whenever present, never fail clean clones.
            continue
        assert p.is_file(), f"Missing {p}"
        raw = p.read_bytes()
        got = hashlib.sha256(raw).hexdigest()
        if got != exp and p.suffix.lower() in {".json", ".md", ".txt", ".csv"}:
            # Historical checksums were generated on Windows (CRLF); Git stores LF blobs.
            got = hashlib.sha256(raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")).hexdigest()
        assert got == exp, f"Checksum mismatch {p}"
        checked += 1
    assert checked >= 6

    # Original FireMAE verdict remains untouched in artifacts/firemae/metrics.json
    orig_m = json.loads((ML_ROOT / "artifacts" / "firemae" / "metrics.json").read_text(encoding="utf-8"))
    assert orig_m["verdict"] == "DROPPED"

"""Phase 7 regression tests covering every bug discovered in the WITNESS-ML scientific audit."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from baselines import (
    fit_kmeans_regime_baseline,
    ridge_ros_baseline,
    rule_based_defect_audit,
)
from corpus_factory import build_split_arrays
from export import export_and_verify_parity
from models.defect_model import DataDefectModel, modulate_trust
from models.fire_np import FireNP
from models.firemae_model import FireMAE, FireMAEConfig
from models.regime_encoder import RegimeEncoder
from utils import (
    save_reliability_diagram,
    split_conformal_scale,
    task_cluster_ci,
    task_level_conformal_scale,
    wilson_ci,
)


def test_firemae_encoder_has_no_masked_target_leakage() -> None:
    """Changing masked input patches must NOT change unmasked encoder outputs."""
    torch.manual_seed(0)
    cfg = FireMAEConfig(
        in_chans=8, patch_t=3, patch_h=8, patch_w=8,
        embed_dim=32, depth=2, num_heads=4, decoder_dim=24, decoder_depth=1,
    )
    m = FireMAE(cfg)
    m.eval()
    x1 = torch.zeros(1, 6, 8, 16, 16)
    x2 = x1.clone()
    # Grid has (tp=2, hp=2, wp=2) -> 8 patches. Mask patch index 0 (t=0..2, h=0..7, w=0..7).
    mask = torch.zeros((1, 8), dtype=torch.bool)
    mask[0, 0] = True
    x2[:, 0:3, :, 0:8, 0:8] = 999.0

    with torch.no_grad():
        t1, _ = m.encode_tokens(x1, mask=mask)
        t2, _ = m.encode_tokens(x2, mask=mask)
    assert torch.allclose(t1, t2, atol=1e-6), "Masked patch leaked into encoder tokens!"


def test_splits_are_scenario_and_seed_disjoint() -> None:
    tr = build_split_arrays("train", 16, 100_000, rows=12, cols=12, t_steps=4)
    va = build_split_arrays("val", 8, 200_000, rows=12, cols=12, t_steps=4)
    te = build_split_arrays("test", 8, 300_000, rows=12, cols=12, t_steps=4)
    for a, b in ((tr, va), (tr, te), (va, te)):
        assert len(set(a["scenario_ids"].tolist()) & set(b["scenario_ids"].tolist())) == 0
        assert len(set(a["seeds"].tolist()) & set(b["seeds"].tolist())) == 0


def test_defect_sentinel_nan_inf_and_k3_non_deletion() -> None:
    m = DataDefectModel(in_chans=4, base_ch=8, num_kinds=7)
    arr = np.zeros((4, 16, 16), dtype=np.float32)
    arr[0, 2:4, 2:6] = -9999.0
    arr[1, 0, 0] = np.nan
    arr[2, 1, 1] = np.inf
    det = m.detect(arr)
    assert np.isfinite(det["defect_prob"]).all()
    assert np.isfinite(det["kind_logits"]).all()
    assert (det["defect_prob"] >= 0.0).all() and (det["defect_prob"] <= 1.0).all()
    trust = np.ones((16, 16), dtype=np.float32)
    mod = modulate_trust(trust, det["defect_prob"])
    assert mod.shape == trust.shape and np.isfinite(mod).all()


def test_fair_rule_audit_catches_all_deterministic_defects() -> None:
    base = np.random.default_rng(7).normal(0, 1, size=(4, 16, 16)).astype(np.float32)
    # clean (kind 0)
    assert rule_based_defect_audit(base)["pred_kind"] == 0
    # unit_swap (kind 1)
    u = base.copy()
    u[0] = u[0] * 3.28 + 1200.0
    assert rule_based_defect_audit(u, unit_swap_threshold=500.0)["pred_kind"] == 1
    # sentinel_run (kind 2)
    s = base.copy()
    s[0, 2:4, 2:6] = -9999.0
    assert rule_based_defect_audit(s)["pred_kind"] == 2
    # duplicate_row (kind 3)
    d = base.copy()
    d[0, 3, :] = d[0, 2, :]
    assert rule_based_defect_audit(d)["pred_kind"] == 3
    # spatial_shift (kind 4) — not flagged by simple raster-only rules without reference layer
    sh = base.copy()
    sh[1] = np.roll(sh[1], shift=3, axis=1)
    assert rule_based_defect_audit(sh)["pred_kind"] == 0
    # res_mismatch (kind 5: 2x2 blocky repeat)
    r = base.copy()
    sub = r[0, ::2, ::2]
    r[0] = np.repeat(np.repeat(sub, 2, axis=0), 2, axis=1)
    assert rule_based_defect_audit(r)["pred_kind"] == 5
    # wind_flip WITHOUT hidden metadata flag must NOT leak oracle knowledge
    wf_raster = base.copy()
    wf_raster[3] = -wf_raster[3]
    assert rule_based_defect_audit(wf_raster, wind_meta_flipped=False)["pred_kind"] == 0
    # Oracle flag works only when explicitly passed
    assert rule_based_defect_audit(wf_raster, wind_meta_flipped=True)["pred_kind"] == 6


def test_kmeans_baseline_exposes_onehot_and_unseen_regime_safe() -> None:
    tr = build_split_arrays("train", 24, 410_000, rows=12, cols=12, t_steps=6)
    te = build_split_arrays("test", 12, 510_000, rows=12, cols=12, t_steps=6)
    km = fit_kmeans_regime_baseline(tr["weather_windows"], te["weather_windows"], n_clusters=4, seed=1)
    assert km["train_ohe"].shape == (24, 4)
    assert km["test_ohe"].shape == (12, 4)
    # Unseen shifted regime window stays finite on RegimeEncoder CPU inference
    enc = RegimeEncoder(in_chans=6, hidden_dim=16, embed_dim=12, n_regimes=4)
    shifted = te["weather_windows"][0].copy()
    shifted[:, 0] += 15.0
    emb = enc.encode(shifted)
    assert np.isfinite(emb).all() and 0 <= enc.regime(shifted) < 4


def test_calibration_edge_cases_and_small_cal_sets() -> None:
    assert wilson_ci(0, 0) == (0.0, 1.0)
    lo, hi = wilson_ci(87, 100)
    assert 0.0 <= lo < 0.87 < hi <= 1.0

    # Empty returns fallback; rank > n_tasks returns +inf (exact finite-sample rule)
    assert split_conformal_scale(np.array([]), np.array([]), alpha=0.1) > 1.0
    assert math.isinf(split_conformal_scale(np.array([0.5]), np.array([0.25]), alpha=0.1))
    # n=9, alpha=0.1 -> rank=ceil(10*0.9)=9 -> max score
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.2])
    assert split_conformal_scale(scores, np.ones(9), alpha=0.1) == 1.2


def test_task_level_conformal_correlated_and_edge_cases() -> None:
    # Rank > n_tasks -> infinite interval
    small = task_level_conformal_scale([np.array([0.1, 0.2])], [np.ones(2)], alpha=0.10)
    assert small["infinite"] is True and math.isinf(small["q_hat"]) and small["rank"] == 2

    # Correlated within-task residuals: each task contributes ONLY its max score
    # 9 tasks -> rank = ceil(10 * 0.9) = 9 -> selects largest task-max score (3.0)
    resids = [np.full(10, float(i + 1) * 0.1) for i in range(8)] + [np.full(10, 3.0)]
    sigmas = [np.ones(10) for _ in range(9)]
    out1 = task_level_conformal_scale(resids, sigmas, alpha=0.10)
    out2 = task_level_conformal_scale(resids, sigmas, alpha=0.10)
    assert out1 == out2  # deterministic reproducibility
    assert out1["rank"] == 9 and out1["infinite"] is False
    assert out1["q_hat"] == 3.0
    # Simultaneous coverage holds on an independent task with max |r|/s <= 3.0
    test_err = np.array([0.5, 2.9, 1.1])
    test_sig = np.ones(3)
    assert bool(np.all(test_err <= out1["q_hat"] * test_sig))

    # Cluster-robust CI handles edge cases and widens under variance
    assert task_cluster_ci([]) == (0.0, 1.0)
    assert task_cluster_ci([0.8]) == (0.8, 0.8)
    clo, chi = task_cluster_ci([0.5, 0.7, 0.9, 1.0, 0.6])
    assert 0.0 <= clo < 0.74 < chi <= 1.0


def test_cross_artifact_verdict_consistency() -> None:
    st_json = json.loads((ML_ROOT / "results" / "survival_table.json").read_text(encoding="utf-8"))
    st_md = (ML_ROOT / "SURVIVAL_TABLE.md").read_text(encoding="utf-8")
    rep_md = (ML_ROOT / "REPORT.md").read_text(encoding="utf-8")
    dir_map = {
        "FireMAE": "firemae",
        "DataDefectModel": "data_defect",
        "RegimeEncoder": "regime_encoder",
        "FireNP": "fire_np",
    }
    for entry in st_json["models"]:
        name = entry["model"]
        art = ML_ROOT / "artifacts" / dir_map[name]
        metrics = json.loads((art / "metrics.json").read_text(encoding="utf-8"))
        manifest = json.loads((art / "train_manifest.json").read_text(encoding="utf-8"))
        card = (art / "model_card.md").read_text(encoding="utf-8")
        assert metrics["verdict"] == entry["verdict"], f"{name} metrics/survival mismatch"
        assert entry["verdict"] in st_md, f"{name} missing from SURVIVAL_TABLE.md"
        assert entry["verdict"] in rep_md, f"{name} missing from REPORT.md"
        assert entry["verdict"] in card, f"{name} missing from model_card.md"
        assert manifest["export"]["onnx_exported"] is False


def test_ridge_baseline_handles_tiny_context() -> None:
    qx = np.zeros((5, 4), dtype=np.float32)
    out = ridge_ros_baseline(np.zeros((1, 4), dtype=np.float32), np.array([1.2], dtype=np.float32), qx)
    assert out["mult_mean"].shape == (5,) and np.isfinite(out["mult_mean"]).all()


def test_reliability_diagram_ece_brier(tmp_path: Path) -> None:
    stats = save_reliability_diagram(
        np.array([0, 0, 1, 1]),
        np.array([0.1, 0.2, 0.8, 0.9]),
        "Test Reliability",
        tmp_path / "rel.png",
    )
    assert 0.0 <= stats["ece"] <= 1.0
    assert 0.0 <= stats["brier"] <= 1.0
    assert (tmp_path / "rel.png").is_file()


def test_export_parity_with_edge_inputs(tmp_path: Path) -> None:
    m = FireNP(feat_dim=4, hidden_dim=16, num_heads=4)
    inp = (torch.randn(1, 8, 4), torch.ones(1, 8, 1), torch.randn(1, 12, 4))
    edge = (torch.zeros(1, 4, 4), torch.full((1, 4, 1), 2.5), torch.full((1, 6, 4), -3.0))
    info = export_and_verify_parity(m, inp, tmp_path / "exp", edge_inputs=edge)
    assert info["torchscript_parity_ok"] is True
    assert info["edge_parity_ok"] is True
    assert info["cpu_latency_ms"] >= 0.0
    assert info["torchscript_size_bytes"] > 0


def test_all_shipped_artifact_checksums_match() -> None:
    art_root = ML_ROOT / "artifacts"
    assert art_root.is_dir()
    checked = 0
    skipped_ignored_pt = 0
    for model_dir in sorted(art_root.iterdir()):
        if not model_dir.is_dir():
            continue
        cs = model_dir / "checksums.sha256"
        assert cs.is_file(), f"Missing checksums for {model_dir.name}"
        for line in cs.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            expected, fname = line.split(maxsplit=1)
            fpath = model_dir / fname.strip()
            if not fpath.is_file() and fpath.suffix == ".pt":
                # *.pt binaries are git-ignored; verify whenever present, never fail clean clones.
                skipped_ignored_pt += 1
                continue
            assert fpath.is_file(), f"Missing artifact file {fpath}"
            raw = fpath.read_bytes()
            got = hashlib.sha256(raw).hexdigest()
            if got != expected and fpath.suffix.lower() in {".json", ".md", ".txt", ".csv"}:
                # Historical checksums were generated on Windows (CRLF); Git stores LF blobs.
                crlf_raw = raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
                got = hashlib.sha256(crlf_raw).hexdigest()
            assert got == expected, f"Checksum mismatch: {fpath}"
            checked += 1
    assert checked >= 15, f"Expected >= 15 committed artifact checksums checked, got {checked} (skipped_pt={skipped_ignored_pt})"

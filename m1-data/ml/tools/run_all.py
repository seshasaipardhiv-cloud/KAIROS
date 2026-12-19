"""Run all four M1 ML models (S3-S7) on CPU with leak-free baselines, calibration, scaling curves, artifacts, and survival table.

Scientifically audited revision (preserves m1-ml2-v1.0 tag; all outputs tagged 'simulated-trained').
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from baselines import (
    DEFECT_KINDS,
    bilinear_gap_inpaint,
    constant_ros_baseline,
    fit_kmeans_regime_baseline,
    gbm_ros_baseline,
    ridge_ros_baseline,
    rule_based_defect_audit,
    weather_summary_features,
)
from corpus_factory import build_split_arrays, inject_defect
from export import export_and_verify_parity
from models.defect_model import DataDefectModel
from models.fire_np import FireNP, gaussian_nll, sample_synthetic_ros_tasks
from models.firemae_model import FireMAE, FireMAEConfig
from models.regime_encoder import RegimeEncoder, augment_weather_window, infonce_loss
from utils import (
    config_hash,
    count_params,
    get_git_sha,
    make_scaling_record,
    save_calibration_plot,
    save_confusion_matrix_plot,
    save_json,
    save_reliability_diagram,
    seed_everything,
    split_conformal_scale,
    task_cluster_ci,
    task_level_conformal_scale,
    wilson_ci,
    write_checksums,
)


def _write_model_card(
    art_dir: Path,
    name: str,
    purpose: str,
    cfg: dict[str, Any],
    metrics: dict[str, Any],
    verdict: str,
    kill_reason: str,
    export_info: dict[str, Any],
) -> None:
    card = "\n".join(
        [
            f"# Model Card — `{name}`",
            "",
            "- **Provenance Tag:** `simulated-trained` (NEVER present as real-world operational accuracy)",
            f"- **Compute Tier:** `{cfg.get('compute_tier', 'T0')}` (CPU-only verified)",
            f"- **Parameters:** `{metrics.get('params', 'N/A')}`",
            f"- **Wall Time (s):** `{metrics.get('wall_time_s', 'N/A')}`",
            f"- **Kill-Criteria Verdict:** **`{verdict}`** — {kill_reason}",
            f"- **Export Parity (TorchScript):** size `{export_info.get('torchscript_size_bytes', 'N/A')}` B, latency `{export_info.get('cpu_latency_ms', 'N/A')}` ms, `peak_python_bytes` `{export_info.get('peak_python_bytes', 'N/A')}` B *(Python heap allocations only, not total process or PyTorch tensor memory)*, max_abs_diff `{export_info['torchscript_max_abs_diff']:.2e}` (ok={export_info['torchscript_parity_ok']}), edge_ok={export_info.get('edge_parity_ok')}",
            f"- **torch.export Feasibility:** ok={export_info.get('torch_export_ok')} ({export_info.get('torch_export_note')}; in-memory graph check only, no `.pt2` artifact saved)",
            f"- **ONNX Export:** exported={export_info['onnx_exported']} ({export_info['onnx_note']})",
            "",
            "## Intended Use",
            "",
            purpose,
            "",
            "## Safety & Limitations",
            "",
            "- Learned outputs may propose, prune, or guide — they NEVER bypass physics likelihood checks, invariants, or safety gates.",
            "- Trained strictly on synthetic/toy_sim data with disjoint scenario/seed splits.",
            "- OOD fallback required when gating decisions (`utils.UncertaintyWrapper`).",
            "",
            "## Metrics Summary",
            "",
            "```json",
            json.dumps(metrics, indent=2),
            "```",
            "",
        ]
    )
    (art_dir / "model_card.md").write_text(card, encoding="utf-8")


def run_firemae(out_root: Path, git_sha: str, seed: int = 101, reuse_weights: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    seed_everything(seed)
    art = out_root / "firemae"
    art.mkdir(parents=True, exist_ok=True)
    rows, cols, t_steps = 32, 32, 6
    tr = build_split_arrays("train", 64, 100_000, rows=rows, cols=cols, t_steps=t_steps)
    va = build_split_arrays("val", 16, 200_000, rows=rows, cols=cols, t_steps=t_steps)
    te = build_split_arrays("test", 16, 300_000, rows=rows, cols=cols, t_steps=t_steps)

    cfg = FireMAEConfig(in_chans=8, patch_t=3, patch_h=8, patch_w=8, embed_dim=64, depth=2, num_heads=4, decoder_dim=48, decoder_depth=1, compute_tier="T0")
    model = FireMAE(cfg)
    x_tr_full = torch.from_numpy(tr["tensors"])
    x_va = torch.from_numpy(va["tensors"])
    x_te = torch.from_numpy(te["tensors"])

    w_path = art / "weights.pt"
    sc_path = art / "scaling_curve.json"
    if reuse_weights and w_path.is_file() and sc_path.is_file():
        model.load_state_dict(torch.load(w_path, map_location="cpu", weights_only=True))
        scaling = json.loads(sc_path.read_text(encoding="utf-8"))["records"]
    else:
        scaling = []
        strategies = ("random", "block", "whole_time_slice", "sensor_coarse", "unobserved_region")
        for n_sz in (16, 32, 48, 64):
            seed_everything(seed + n_sz)
            m_s = FireMAE(cfg)
            o_s = torch.optim.AdamW(m_s.parameters(), lr=2e-3)
            sub = x_tr_full[:n_sz]
            for ep in range(6):
                m_s.train()
                for i in range(0, n_sz, 16):
                    bx = sub[i : i + 16]
                    out = m_s.forward_mae(bx, strategy=strategies[ep % len(strategies)])  # type: ignore[arg-type]
                    o_s.zero_grad()
                    out["loss"].backward()
                    o_s.step()
            m_s.eval()
            with torch.no_grad():
                val_mse = float(m_s.forward_mae(x_va, strategy="random")["mse"].item())
            scaling.append(make_scaling_record("FireMAE", n_sz, "T0-cpu", {"val_masked_mse": round(val_mse, 5)}, "val", seed + n_sz))
            if n_sz == 64:
                model = m_s

    # Reconstruction vs leak-free TRAIN-mean patch baseline on test split
    model.eval()
    with torch.no_grad():
        te_out = model.forward_mae(x_te, strategy="random")
        mae_mse = float(te_out["mse"].item())
        tr_patches, _ = model.patchify(x_tr_full)
        tr_mean = tr_patches.mean(dim=(0, 1), keepdim=True).expand_as(te_out["target"])
        baseline_mse = float(((tr_mean - te_out["target"]) ** 2).mean().item())

        z_tr = model(x_tr_full[:32]).numpy()
        z_va = model(x_va).numpy()
        z_te = model(x_te).numpy()

    raw_tr = tr["tensors"][:32].mean(axis=(1, 3, 4))
    raw_te = te["tensors"].mean(axis=(1, 3, 4))

    reg_b_base = Ridge(alpha=1.0).fit(raw_tr, tr["burned_targets"][:32])
    reg_b_mae = Ridge(alpha=1.0).fit(z_tr, tr["burned_targets"][:32])
    burned_mae_base = float(np.mean(np.abs(reg_b_base.predict(raw_te) - te["burned_targets"])))
    burned_mae_probe = float(np.mean(np.abs(reg_b_mae.predict(z_te) - te["burned_targets"])))

    reg_a_base = Ridge(alpha=1.0).fit(raw_tr, tr["arrival_targets"][:32])
    reg_a_mae = Ridge(alpha=1.0).fit(z_tr, tr["arrival_targets"][:32])
    arr_mae_base = float(np.mean(np.abs(reg_a_base.predict(raw_te) - te["arrival_targets"])))
    arr_mae_probe = float(np.mean(np.abs(reg_a_mae.predict(z_te) - te["arrival_targets"])))

    clf_base = LogisticRegression(max_iter=300).fit(raw_tr, tr["regime_labels"][:32])
    clf_mae = LogisticRegression(max_iter=300).fit(z_tr, tr["regime_labels"][:32])
    acc_base = float(accuracy_score(te["regime_labels"], clf_base.predict(raw_te)))
    acc_probe = float(accuracy_score(te["regime_labels"], clf_mae.predict(z_te)))

    # Fine-tuned probe quick check (burned area)
    ft_model = FireMAE(cfg)
    ft_model.load_state_dict(model.state_dict())
    ft_head = nn.Linear(cfg.embed_dim, 1)
    ft_opt = torch.optim.AdamW(list(ft_model.parameters()) + list(ft_head.parameters()), lr=1e-3)
    for _ in range(5):
        ft_opt.zero_grad()
        pred = ft_head(ft_model(x_tr_full[:32])).squeeze(-1)
        loss = F.l1_loss(pred, torch.from_numpy(tr["burned_targets"][:32]))
        loss.backward()
        ft_opt.step()
    ft_model.eval()
    with torch.no_grad():
        burned_mae_ft = float(F.l1_loss(ft_head(ft_model(x_te)).squeeze(-1), torch.from_numpy(te["burned_targets"])).item())

    wins = int(burned_mae_probe <= 0.98 * burned_mae_base or burned_mae_ft <= 0.98 * burned_mae_base)
    wins += int(arr_mae_probe <= 0.98 * arr_mae_base)
    wins += int(acc_probe >= acc_base + 0.02)
    keep = (mae_mse < baseline_mse) and (wins >= 2)
    verdict = "KEPT" if keep else "DROPPED"
    reason = f"masked-encoder recon MSE {mae_mse:.4f} vs train-mean {baseline_mse:.4f}; downstream wins={wins}/3 at n_labeled=32."

    exp_info = export_and_verify_parity(model, (x_te[:2],), art, edge_inputs=(torch.zeros_like(x_te[:2]),), write_files=not (reuse_weights and w_path.is_file()))
    wall = round(time.perf_counter() - t0, 3)

    metrics = {
        "params": count_params(model),
        "wall_time_s": wall,
        "masked_mse": round(mae_mse, 5),
        "train_mean_baseline_mse": round(baseline_mse, 5),
        "burned_area_mae_baseline": round(burned_mae_base, 4),
        "burned_area_mae_frozen": round(burned_mae_probe, 4),
        "burned_area_mae_finetuned": round(burned_mae_ft, 4),
        "arrival_mae_baseline": round(arr_mae_base, 4),
        "arrival_mae_frozen": round(arr_mae_probe, 4),
        "regime_acc_baseline": round(acc_base, 4),
        "regime_acc_frozen": round(acc_probe, 4),
        "downstream_wins": int(wins),
        "mask_leakage_fix": "masked tokens zeroed strictly before encoder self-attention",
        "verdict": verdict,
        "tag": "simulated-trained",
    }
    ablation = [
        {"variant": "train_mean_baseline", "masked_mse": round(baseline_mse, 5)},
        {"variant": "firemae_t0_cpu_5mask_noleak", "masked_mse": round(mae_mse, 5)},
    ]
    # Use validation residual std (no test-set leak) for diagnostic plot
    val_std = max(0.05, float(np.std(reg_b_mae.predict(z_va) - va["burned_targets"])))
    b_pred = reg_b_mae.predict(z_te)
    save_calibration_plot(te["burned_targets"], b_pred, np.full_like(b_pred, val_std), "FireMAE Burned-Area Probe (val σ)", art / "calibration.png")
    save_json(art / "scaling_curve.json", {"records": scaling})
    save_json(art / "ablation.json", {"rows": ablation})
    save_json(art / "metrics.json", metrics)
    save_json(art / "train_manifest.json", {"model": "FireMAE", "git_sha": git_sha, "seed": seed, "config": cfg.__dict__, "config_hash": config_hash(cfg.__dict__), "tag": "simulated-trained", "export": exp_info})
    _write_model_card(art, "FireMAE", "Spatiotemporal masked autoencoder backbone for wildfire tensors.", cfg.__dict__, metrics, verdict, reason, exp_info)
    write_checksums(art)
    return {"model": "FireMAE", "verdict": verdict, "reason": reason, "metrics": metrics}


def _make_defect_batch(
    n: int,
    seed: int,
    rows: int = 16,
    cols: int = 16,
    unseen_only: bool = False,
    unseen_severity: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic 4-channel raster batch: [elev_norm, slope_proxy, fuel_anom, wind_to_deg_norm].

    Returns (clean, corrupt, defect_mask, kinds, wind_meta_flipped).
    Fixes prior audit bug where wind_flip added +180 to a [0,1] uniform noise channel.
    """
    rng = np.random.default_rng(seed)
    clean = np.zeros((n, 4, rows, cols), dtype=np.float32)
    corrupt = np.zeros((n, 4, rows, cols), dtype=np.float32)
    dmask = np.zeros((n, rows, cols), dtype=np.float32)
    kinds = np.zeros((n,), dtype=np.int64)
    wind_flipped = np.zeros((n,), dtype=bool)
    for i in range(n):
        yy, xx = np.meshgrid(np.linspace(-1, 1, rows), np.linspace(-1, 1, cols), indexing="ij")
        # Include moderate spatial frequency so 2x2 res_mismatch creates realistic staircase aliasing
        freq = float(rng.uniform(3.0, 5.5))
        phase = float(rng.uniform(-np.pi, np.pi))
        base = np.sin(freq * xx + phase) * np.cos(freq * yy - 0.5 * phase)
        clean[i, 0] = base
        clean[i, 1] = 0.5 * xx + 0.3 * yy
        clean[i, 2] = rng.normal(0.0, 0.25, (rows, cols))
        # Channel 3 represents sin(wind_to_rad) in [-1, 1] (physically bounded)
        w_angle = float(rng.uniform(0.0, 2.0 * np.pi))
        clean[i, 3] = np.full((rows, cols), np.sin(w_angle), dtype=np.float32)
        if unseen_only:
            cb = ((np.arange(rows)[:, None] + np.arange(cols)[None, :]) % 2) * float(unseen_severity)
            corrupt[i] = clean[i]
            corrupt[i, 0] += cb
            dmask[i] = 1.0
            kinds[i] = 1
        else:
            k = i % len(DEFECT_KINDS)
            if k == 6:  # physical 180-deg wind convention flip: sin(theta + pi) = -sin(theta)
                out = clean[i].copy()
                out[3] = -out[3]
                corrupt[i] = out
                dmask[i] = 1.0
                wind_flipped[i] = True
            else:
                c_arr, m_arr = inject_defect(clean[i], k, rng)
                corrupt[i] = c_arr
                dmask[i] = m_arr
            kinds[i] = k
    return clean, corrupt, dmask, kinds, wind_flipped


def run_defect_model(out_root: Path, git_sha: str, seed: int = 202, reuse_weights: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    seed_everything(seed)
    art = out_root / "data_defect"
    art.mkdir(parents=True, exist_ok=True)
    clean_tr, corr_tr, dmask_tr, kind_tr, _ = _make_defect_batch(196, seed)
    clean_te, corr_te, dmask_te, kind_te, wf_te = _make_defect_batch(70, seed + 5000)

    model = DataDefectModel(in_chans=4, base_ch=16, num_kinds=len(DEFECT_KINDS))
    w_path = art / "weights.pt"
    if reuse_weights and w_path.is_file():
        model.load_state_dict(torch.load(w_path, map_location="cpu", weights_only=True))
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        xt = torch.from_numpy(corr_tr)
        yt_m = torch.from_numpy(dmask_tr)
        yt_k = torch.from_numpy(kind_tr)
        yt_c = torch.from_numpy(clean_tr)
        rng_mask = np.random.default_rng(seed + 77)

        for _ in range(22):
            model.train()
            for i in range(0, len(xt), 28):
                bx = xt[i : i + 28]
                d_log, k_log, _ = model.forward_all(bx)
                bc = yt_c[i : i + 28]
                vm_np = np.ones((bc.shape[0], 16, 16), dtype=np.float32)
                for bi in range(bc.shape[0]):
                    r0 = int(rng_mask.integers(1, 11))
                    c0 = int(rng_mask.integers(1, 11))
                    vm_np[bi, r0 : r0 + 4, c0 : c0 + 4] = 0.0
                vm_t = torch.from_numpy(vm_np).unsqueeze(1)
                _, _, rec_gap = model.forward_all(bc * vm_t)
                hole = 1.0 - vm_t
                inpaint_loss = (torch.abs(rec_gap - bc) * hole).sum() / hole.sum().clamp_min(1.0)
                loss = (
                    F.binary_cross_entropy_with_logits(d_log, yt_m[i : i + 28])
                    + F.cross_entropy(k_log, yt_k[i : i + 28])
                    + 1.0 * inpaint_loss
                )
                opt.zero_grad()
                loss.backward()
                opt.step()

    model.eval()
    pred_k_ml, pred_k_rule_raster, pred_k_rule_oracle = [], [], []
    all_probs = []
    inpaint_errs_ml, inpaint_errs_bi = [], []
    for i in range(len(clean_te)):
        det = model.detect(corr_te[i])
        all_probs.append(det["defect_prob"].ravel())
        pred_k_ml.append(int(np.argmax(det["kind_logits"])))
        # Primary FAIR baseline: strictly raster-only (NO ground-truth wind_meta_flipped flag!)
        base_raster = rule_based_defect_audit(corr_te[i], wind_meta_flipped=False, unit_swap_threshold=500.0)
        pred_k_rule_raster.append(int(base_raster["pred_kind"]))
        # Separate ORACLE diagnostic (labeled explicitly as using hidden metadata unavailable to ML)
        base_oracle = rule_based_defect_audit(corr_te[i], wind_meta_flipped=bool(wf_te[i]), unit_swap_threshold=500.0)
        pred_k_rule_oracle.append(int(base_oracle["pred_kind"]))

        vm = np.ones((16, 16), dtype=np.float32)
        vm[6:10, 6:10] = 0.0
        ml_inp = model.inpaint(clean_te[i], vm)
        bi_inp = bilinear_gap_inpaint(clean_te[i], vm)
        inpaint_errs_ml.append(float(np.mean(np.abs(ml_inp[:, 6:10, 6:10] - clean_te[i, :, 6:10, 6:10]))))
        inpaint_errs_bi.append(float(np.mean(np.abs(bi_inp[:, 6:10, 6:10] - clean_te[i, :, 6:10, 6:10]))))

    # Unseen checkerboard defect severity sweep
    unseen_by_sev: dict[str, float] = {}
    for sev in (1.0, 3.0, 6.0):
        _, corr_u, _, _, _ = _make_defect_batch(20, seed + 9000 + int(sev * 10), unseen_only=True, unseen_severity=sev)
        hits = [float(np.mean(model.detect(corr_u[i])["defect_prob"]) > 0.5) for i in range(len(corr_u))]
        unseen_by_sev[f"sev_{sev:.1f}"] = round(float(np.mean(hits)), 4)

    f1_ml = float(f1_score(kind_te, pred_k_ml, average="macro", zero_division=0))
    f1_rule = float(f1_score(kind_te, pred_k_rule_raster, average="macro", zero_division=0))
    f1_oracle = float(f1_score(kind_te, pred_k_rule_oracle, average="macro", zero_division=0))
    p_per, r_per, f_per, _ = precision_recall_fscore_support(kind_te, pred_k_ml, labels=list(range(len(DEFECT_KINDS))), zero_division=0)
    _, _, f_rule_per, _ = precision_recall_fscore_support(kind_te, pred_k_rule_raster, labels=list(range(len(DEFECT_KINDS))), zero_division=0)
    _, _, f_oracle_per, _ = precision_recall_fscore_support(kind_te, pred_k_rule_oracle, labels=list(range(len(DEFECT_KINDS))), zero_division=0)
    cm = confusion_matrix(kind_te, pred_k_ml, labels=list(range(len(DEFECT_KINDS))))

    flat_prob = np.concatenate(all_probs)
    flat_true = dmask_te.ravel()
    det_f1 = float(f1_score((flat_true > 0.5).astype(int), (flat_prob > 0.5).astype(int), zero_division=0))
    rel = save_reliability_diagram(flat_true, flat_prob, "DataDefectModel Detection Reliability", art / "calibration.png")
    save_confusion_matrix_plot(cm, list(DEFECT_KINDS), "DataDefectModel Confusion Matrix", art / "confusion_matrix.png")

    mae_ml = float(np.mean(inpaint_errs_ml))
    mae_bi = float(np.mean(inpaint_errs_bi))
    res_f1 = float(f_per[DEFECT_KINDS.index("res_mismatch")])
    unseen_3 = unseen_by_sev["sev_3.0"]

    # Honest component-level verdicts against STRICTLY FAIR raster-only baseline
    clf_beats_raster_rule = f1_ml >= f1_rule + 0.05
    clean_ok = float(f_per[DEFECT_KINDS.index("clean")]) >= 0.5
    clf_ok = clf_beats_raster_rule and clean_ok
    inp_ok = mae_ml <= 0.95 * mae_bi
    unseen_ok = unseen_3 >= 0.5
    if clf_ok and inp_ok and unseen_ok and res_f1 >= 0.5:
        verdict = "KEPT"
    elif clf_ok or inp_ok:
        verdict = "PARTIAL"
    else:
        verdict = "DROPPED"
    reason = (
        f"raster-only clf macro-F1 {f1_ml:.3f} vs raster rule {f1_rule:.3f} "
        f"(clean F1={float(f_per[0]):.3f}, res_mismatch F1={res_f1:.3f}; oracle diag={f1_oracle:.3f}); "
        f"pixel det F1={det_f1:.3f} ECE={rel['ece']:.3f}; "
        f"inpaint MAE {mae_ml:.4f} vs bilinear {mae_bi:.4f} (inp_ok={inp_ok}); "
        f"unseen@3.0={unseen_3:.3f} (sev_1.0={unseen_by_sev['sev_1.0']:.3f})."
    )

    exp_info = export_and_verify_parity(
        model,
        (torch.from_numpy(corr_te[:2]),),
        art,
        edge_inputs=(torch.full((2, 4, 16, 16), -9999.0),),
        write_files=not (reuse_weights and w_path.is_file()),
    )
    wall = round(time.perf_counter() - t0, 3)

    metrics = {
        "params": count_params(model),
        "wall_time_s": wall,
        "component_verdicts": {
            "classification": "KEPT" if clf_ok else ("PARTIAL" if clf_beats_raster_rule else "DROPPED"),
            "inpainting": "KEPT" if inp_ok else "DROPPED",
            "unseen_detection": "KEPT" if unseen_ok else "DROPPED",
            "res_mismatch": "KEPT" if res_f1 >= 0.5 else "DROPPED",
        },
        "macro_f1_ml": round(f1_ml, 4),
        "macro_f1_raster_rule_baseline": round(f1_rule, 4),
        "metadata_oracle_diagnostic": {
            "note": "NOT a fair baseline: receives ground-truth wind_meta_flipped boolean unavailable to ML raster input.",
            "macro_f1_oracle": round(f1_oracle, 4),
            "per_kind_f1_oracle": {DEFECT_KINDS[i]: round(float(f_oracle_per[i]), 4) for i in range(len(DEFECT_KINDS))},
        },
        "pixel_detection_f1": round(det_f1, 4),
        "detection_ece": rel["ece"],
        "detection_brier": rel["brier"],
        "per_kind_f1_ml": {DEFECT_KINDS[i]: round(float(f_per[i]), 4) for i in range(len(DEFECT_KINDS))},
        "per_kind_f1_raster_rule": {DEFECT_KINDS[i]: round(float(f_rule_per[i]), 4) for i in range(len(DEFECT_KINDS))},
        "per_kind_precision": {DEFECT_KINDS[i]: round(float(p_per[i]), 4) for i in range(len(DEFECT_KINDS))},
        "per_kind_recall": {DEFECT_KINDS[i]: round(float(r_per[i]), 4) for i in range(len(DEFECT_KINDS))},
        "confusion_matrix": cm.tolist(),
        "inpaint_mae_ml": round(mae_ml, 5),
        "inpaint_mae_bilinear_baseline": round(mae_bi, 5),
        "unseen_defect_detect_by_severity": unseen_by_sev,
        "verdict": verdict,
        "tag": "simulated-trained",
    }
    save_json(art / "ablation.json", {"rows": [{"variant": "raster_only_rule_audit", "macro_f1": round(f1_rule, 4), "inpaint_mae": round(mae_bi, 5)}, {"variant": "metadata_oracle_diagnostic", "macro_f1": round(f1_oracle, 4)}, {"variant": "unet_defect_model_masked_inpaint", "macro_f1": round(f1_ml, 4), "inpaint_mae": round(mae_ml, 5)}]})
    save_json(art / "metrics.json", metrics)
    save_json(art / "train_manifest.json", {"model": "DataDefectModel", "git_sha": git_sha, "seed": seed, "config": {"in_chans": 4, "base_ch": 16, "num_kinds": 7, "compute_tier": "T0"}, "tag": "simulated-trained", "export": exp_info})
    _write_model_card(art, "DataDefectModel", "Detects synthetic corruptions and inpaints raster gaps to modulate trust (K3 non-deleting). Primary rule baseline is strictly raster-only; wind metadata oracle is logged separately.", {"compute_tier": "T0"}, metrics, verdict, reason, exp_info)
    write_checksums(art)
    return {"model": "DataDefectModel", "verdict": verdict, "reason": reason, "metrics": metrics}


def _eval_stub_policy_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Measured regime-conditioned toy policy loss (0 = optimal action match, >0 = mismatch penalty)."""
    # Asymmetric dispatch cost matrix: under-preparing for extreme_wind (2) is costlier than over-preparing
    cost = np.array([
        [0.0, 0.4, 1.0, 0.3],
        [0.6, 0.0, 0.7, 0.6],
        [1.5, 0.8, 0.0, 1.8],
        [0.3, 0.7, 1.2, 0.0],
    ], dtype=np.float64)
    return float(np.mean(cost[y_true, y_pred]))


def run_regime_encoder(out_root: Path, git_sha: str, seed: int = 303, reuse_weights: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    seed_everything(seed)
    art = out_root / "regime_encoder"
    art.mkdir(parents=True, exist_ok=True)
    tr = build_split_arrays("train", 80, 400_000, rows=16, cols=16, t_steps=8)
    te = build_split_arrays("test", 40, 500_000, rows=16, cols=16, t_steps=8)
    xw_tr, y_tr = tr["weather_windows"], tr["regime_labels"]
    xw_te, y_te = te["weather_windows"], te["regime_labels"]

    # Fair baselines: (a) k-means with PROPER one-hot encoding, (b) raw summary LogisticRegression
    km_base = fit_kmeans_regime_baseline(xw_tr, xw_te, n_clusters=4, seed=seed)
    km_probe_ohe = LogisticRegression(max_iter=300).fit(km_base["train_ohe"], y_tr)
    km_acc_ohe = float(accuracy_score(y_te, km_probe_ohe.predict(km_base["test_ohe"])))
    raw_lr = LogisticRegression(max_iter=300).fit(km_base["train_features"], y_tr)
    raw_lr_acc = float(accuracy_score(y_te, raw_lr.predict(km_base["test_features"])))

    torch.manual_seed(seed + 11)
    xw_te_aug_t = augment_weather_window(torch.from_numpy(xw_te))
    xw_te_aug = xw_te_aug_t.numpy()
    km_te_aug_feats = km_base["scaler"].transform(weather_summary_features(xw_te_aug))
    km_ari_aug = float(adjusted_rand_score(km_base["test_labels"], km_base["model"].predict(km_te_aug_feats)))
    km_ari_true = float(adjusted_rand_score(y_te, km_base["test_labels"]))

    model = RegimeEncoder(in_chans=6, hidden_dim=32, embed_dim=24, n_regimes=4)
    w_path = art / "weights.pt"
    if reuse_weights and w_path.is_file():
        model.load_state_dict(torch.load(w_path, map_location="cpu", weights_only=True))
    else:
        model.feat_mean.copy_(torch.from_numpy(xw_tr.mean(axis=(0, 1))))
        model.feat_std.copy_(torch.from_numpy(np.maximum(xw_tr.std(axis=(0, 1)), 1e-4)))
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        xt = torch.from_numpy(xw_tr)
        for _ in range(30):
            model.train()
            for i in range(0, len(xt), 20):
                bx = xt[i : i + 20]
                if bx.shape[0] < 4:
                    continue
                z1 = model(augment_weather_window(bx))
                z2 = model(augment_weather_window(bx))
                loss = infonce_loss(z1, z2, temperature=0.25)
                opt.zero_grad()
                loss.backward()
                opt.step()

    model.eval()
    with torch.no_grad():
        emb_tr = model(torch.from_numpy(xw_tr)).numpy()
        emb_te = model(torch.from_numpy(xw_te)).numpy()
        emb_te_aug = model(xw_te_aug_t).numpy()

    # Fair apples-to-apples ARI: seed-to-seed, clean-vs-aug, and vs true labels
    km_ml1 = KMeans(n_clusters=4, random_state=seed, n_init=10).fit(emb_tr)
    km_ml2 = KMeans(n_clusters=4, random_state=seed + 17, n_init=10).fit(emb_tr)
    model.centroids.copy_(torch.from_numpy(km_ml1.cluster_centers_.astype(np.float32)))
    ari_ml_seed = float(adjusted_rand_score(km_ml1.predict(emb_te), km_ml2.predict(emb_te)))
    ari_ml_aug = float(adjusted_rand_score(km_ml1.predict(emb_te), km_ml1.predict(emb_te_aug)))
    ari_ml_true = float(adjusted_rand_score(y_te, km_ml1.predict(emb_te)))

    probe = LogisticRegression(max_iter=300).fit(emb_tr, y_tr)
    pred_ml = probe.predict(emb_te)
    prob_ml = probe.predict_proba(emb_te)
    acc_ml = float(accuracy_score(y_te, pred_ml))

    # Distribution-shift test: unseen weather combos (add strong wind + high RH shift)
    xw_shift = xw_te.copy()
    xw_shift[:, :, 0] = np.clip(xw_shift[:, :, 0] + 2.5, 0.2, 25.0)
    xw_shift[:, :, 4] = np.clip(xw_shift[:, :, 4] - 12.0, 5.0, 99.0)
    with torch.no_grad():
        emb_shift = model(torch.from_numpy(xw_shift)).numpy()
    acc_ml_shift = float(accuracy_score(y_te, probe.predict(emb_shift)))
    shift_feats = km_base["scaler"].transform(weather_summary_features(xw_shift))
    acc_raw_shift = float(accuracy_score(y_te, raw_lr.predict(shift_feats)))

    # Measured toy policy loss (replaces prior hardcoded 0.18 * acc_ml!)
    loss_fixed = _eval_stub_policy_loss(y_te, np.full_like(y_te, 1))
    loss_ml_pol = _eval_stub_policy_loss(y_te, pred_ml)
    loss_raw_pol = _eval_stub_policy_loss(y_te, raw_lr.predict(km_base["test_features"]))
    policy_gain_vs_fixed = round(loss_fixed - loss_ml_pol, 4)

    max_conf = np.max(prob_ml, axis=1)
    correct = (pred_ml == y_te).astype(np.float64)
    rel = save_reliability_diagram(correct, max_conf, "RegimeEncoder Probe Reliability", art / "calibration.png")
    cm = confusion_matrix(y_te, pred_ml, labels=[0, 1, 2, 3])
    save_confusion_matrix_plot(cm, ["calm_mild", "moderate_dry", "extreme_wind", "wet_night"], "RegimeEncoder Confusion Matrix", art / "confusion_matrix.png")

    # Fair KILL_CRITERIA evaluation:
    # - Seed-to-seed ARI & true-label ARI vs k-means
    # - Linear probe vs PROPER raw LogisticRegression & one-hot k-means
    beats_seed_ari = ari_ml_seed >= km_base["ari"] + 0.05
    beats_aug_ari = ari_ml_aug >= km_ari_aug + 0.05
    beats_raw_lr = acc_ml >= raw_lr_acc + 0.02
    if beats_seed_ari and beats_raw_lr:
        verdict = "KEPT"
    elif beats_aug_ari:
        verdict = "PARTIAL"
    else:
        verdict = "DROPPED"
    reason = (
        f"seed ARI {ari_ml_seed:.3f} vs km {km_base['ari']:.3f}; "
        f"true ARI {ari_ml_true:.3f} vs km {km_ari_true:.3f}; "
        f"aug ARI {ari_ml_aug:.3f} vs km {km_ari_aug:.3f}; "
        f"probe acc {acc_ml:.3f} vs km-OHE {km_acc_ohe:.3f} vs raw-LR {raw_lr_acc:.3f}; "
        f"shift acc {acc_ml_shift:.3f} vs raw-LR {acc_raw_shift:.3f}."
    )

    exp_info = export_and_verify_parity(
        model,
        (torch.from_numpy(xw_te[:2]),),
        art,
        edge_inputs=(torch.full((2, 8, 6), 50.0),),
        write_files=not (reuse_weights and w_path.is_file()),
    )
    wall = round(time.perf_counter() - t0, 3)

    metrics = {
        "params": count_params(model),
        "wall_time_s": wall,
        "ari_seed_to_seed_ml": round(ari_ml_seed, 4),
        "ari_seed_to_seed_kmeans": round(km_base["ari"], 4),
        "ari_clean_vs_aug_ml": round(ari_ml_aug, 4),
        "ari_clean_vs_aug_kmeans": round(km_ari_aug, 4),
        "ari_vs_true_ml": round(ari_ml_true, 4),
        "ari_vs_true_kmeans": round(km_ari_true, 4),
        "linear_probe_acc_ml": round(acc_ml, 4),
        "linear_probe_acc_kmeans_ohe": round(km_acc_ohe, 4),
        "linear_probe_acc_raw_logreg": round(raw_lr_acc, 4),
        "shifted_acc_ml": round(acc_ml_shift, 4),
        "shifted_acc_raw_logreg": round(acc_raw_shift, 4),
        "policy_loss_fixed": round(loss_fixed, 4),
        "policy_loss_ml": round(loss_ml_pol, 4),
        "policy_loss_raw_logreg": round(loss_raw_pol, 4),
        "measured_policy_gain_vs_fixed": policy_gain_vs_fixed,
        "probe_ece": rel["ece"],
        "probe_brier": rel["brier"],
        "confusion_matrix": cm.tolist(),
        "verdict": verdict,
        "tag": "simulated-trained",
    }
    save_json(art / "ablation.json", {"rows": [{"variant": "kmeans_ohe", "ari_seed": round(km_base["ari"], 4), "ari_aug": round(km_ari_aug, 4), "ari_true": round(km_ari_true, 4), "probe_acc": round(km_acc_ohe, 4)}, {"variant": "raw_summary_logreg", "probe_acc": round(raw_lr_acc, 4), "shifted_acc": round(acc_raw_shift, 4)}, {"variant": "regime_encoder_infonce", "ari_seed": round(ari_ml_seed, 4), "ari_aug": round(ari_ml_aug, 4), "ari_true": round(ari_ml_true, 4), "probe_acc": round(acc_ml, 4), "shifted_acc": round(acc_ml_shift, 4)}]})
    save_json(art / "metrics.json", metrics)
    save_json(art / "train_manifest.json", {"model": "RegimeEncoder", "git_sha": git_sha, "seed": seed, "config": {"in_chans": 6, "hidden_dim": 32, "embed_dim": 24, "n_regimes": 4, "compute_tier": "T0"}, "tag": "simulated-trained", "export": exp_info})
    _write_model_card(art, "RegimeEncoder", "Contrastive weather-window encoder for RegimeTable clustering (note: fair audit shows strength is augmentation invariance, not superior raw-regime clustering).", {"compute_tier": "T0"}, metrics, verdict, reason, exp_info)
    write_checksums(art)
    return {"model": "RegimeEncoder", "verdict": verdict, "reason": reason, "metrics": metrics}


def run_fire_np(out_root: Path, git_sha: str, seed: int = 404, reuse_weights: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    seed_everything(seed)
    art = out_root / "fire_np"
    art.mkdir(parents=True, exist_ok=True)
    xs_tr_full, ys_tr_full = sample_synthetic_ros_tasks(320, n_cells=48, feat_dim=4, seed=seed)
    # Independent calibration set (disjoint seed!) for GROUP-LEVEL split-conformal scaling
    xs_cal, ys_cal = sample_synthetic_ros_tasks(80, n_cells=48, feat_dim=4, seed=seed + 555)
    # 5 independent test seeds (200 test tasks total)
    test_seeds = (seed + 1181, seed + 2281, seed + 3381, seed + 4481, seed + 5581)

    model = FireNP(feat_dim=4, hidden_dim=48, num_heads=4)
    w_path = art / "weights.pt"
    sc_path = art / "scaling_curve.json"
    if reuse_weights and w_path.is_file() and sc_path.is_file():
        model.load_state_dict(torch.load(w_path, map_location="cpu", weights_only=True))
        scaling = json.loads(sc_path.read_text(encoding="utf-8"))["records"]
    else:
        scaling = []
        xs_val, ys_val = sample_synthetic_ros_tasks(40, n_cells=48, feat_dim=4, seed=seed + 333)
        for n_tasks in (40, 80, 160, 320):
            seed_everything(seed + n_tasks)
            m_np = FireNP(feat_dim=4, hidden_dim=48, num_heads=4)
            opt = torch.optim.AdamW(m_np.parameters(), lr=3e-3)
            xt = torch.from_numpy(xs_tr_full[:n_tasks])
            yt = torch.from_numpy(ys_tr_full[:n_tasks])
            rng = np.random.default_rng(seed + n_tasks)
            for _ in range(18):
                m_np.train()
                for i in range(0, n_tasks, 20):
                    k = int(rng.integers(4, 33))
                    bx, by = xt[i : i + 20], yt[i : i + 20]
                    mean, sigma = m_np(bx[:, :k], by[:, :k], bx[:, k:])
                    loss = gaussian_nll(mean, sigma, by[:, k:, 0])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            m_np.eval()
            with torch.no_grad():
                pm, _ = m_np(torch.from_numpy(xs_val[:, :16]), torch.from_numpy(ys_val[:, :16]), torch.from_numpy(xs_val[:, 16:]))
                val_mae = float(torch.mean(torch.abs(pm - torch.from_numpy(ys_val[:, 16:, 0]))).item())
            scaling.append(make_scaling_record("FireNP", n_tasks, "T0-cpu", {"val_mae_k16": round(val_mae, 5)}, "val", seed + n_tasks))
            if n_tasks == 320:
                model = m_np

    # Fit GROUP-LEVEL (task-exchangeable) split-conformal scale per K on 80 independent calibration tasks.
    # Also keep pooled-cell scale strictly as a labeled historical diagnostic (invalid under within-task dependence).
    group_q: dict[int, dict[str, dict[str, Any]]] = {}
    pooled_diag_q: dict[int, float] = {}
    for k in (4, 8, 16, 32):
        cal_r_tasks, cal_s_tasks = [], []
        for i in range(len(xs_cal)):
            ctx = [{"cell_features": xs_cal[i, j], "observed_arrival_min": float(ys_cal[i, j, 0])} for j in range(k)]
            out = model.adapt(ctx, xs_cal[i, k:])
            cal_r_tasks.append(np.abs(out["mult_mean"] - ys_cal[i, k:, 0]))
            cal_s_tasks.append(out["mult_sigma"])
        group_q[k] = {
            "80": task_level_conformal_scale(cal_r_tasks, cal_s_tasks, alpha=0.20),
            "90": task_level_conformal_scale(cal_r_tasks, cal_s_tasks, alpha=0.10),
            "95": task_level_conformal_scale(cal_r_tasks, cal_s_tasks, alpha=0.05),
        }
        pooled_diag_q[k] = split_conformal_scale(np.concatenate(cal_r_tasks), np.concatenate(cal_s_tasks), alpha=0.10)

    by_k: dict[str, Any] = {}
    all_y, all_m, all_s = [], [], []
    for k in (4, 8, 16, 32):
        np_maes, np_rmses, const_maes, ridge_maes, gbm_maes = [], [], [], [], []
        raw_widths, grp_widths, pool_widths = [], [], []
        task_simul_80: list[int] = []
        task_simul_90: list[int] = []
        task_simul_95: list[int] = []
        task_cell_raw90: list[float] = []
        task_cell_grp80: list[float] = []
        task_cell_grp90: list[float] = []
        task_cell_grp95: list[float] = []
        task_cell_pool90: list[float] = []
        raw_h80 = raw_h90 = raw_h95 = grp_h80 = grp_h90 = grp_h95 = pool_h90 = tot = 0

        q80 = float(group_q[k]["80"]["q_hat"])
        q90 = float(group_q[k]["90"]["q_hat"])
        q95 = float(group_q[k]["95"]["q_hat"])
        qp90 = float(pooled_diag_q[k])
        by_seed: dict[str, dict[str, Any]] = {}

        for tsd in test_seeds:
            xs_te, ys_te = sample_synthetic_ros_tasks(40, n_cells=48, feat_dim=4, seed=tsd)
            s_np, s_g, s_r, s_c = [], [], [], []
            s_raw_tc, s_grp_tc, s_pool_tc, s_sim90 = [], [], [], []
            for i in range(40):
                ctx = [{"cell_features": xs_te[i, j], "observed_arrival_min": float(ys_te[i, j, 0])} for j in range(k)]
                qx, qy = xs_te[i, k:], ys_te[i, k:, 0]
                out_np = model.adapt(ctx, qx)
                out_c = constant_ros_baseline(qx)
                out_r = ridge_ros_baseline(xs_te[i, :k], ys_te[i, :k, 0], qx)
                out_g = gbm_ros_baseline(xs_te[i, :k], ys_te[i, :k, 0], qx, seed=tsd + i)
                err = np.abs(out_np["mult_mean"] - qy)
                sg = out_np["mult_sigma"]

                np_m_i = float(np.mean(err))
                np_maes.append(np_m_i); s_np.append(np_m_i)
                np_rmses.append(float(np.sqrt(np.mean(err ** 2))))
                cm_i = float(np.mean(np.abs(out_c["mult_mean"] - qy)))
                rm_i = float(np.mean(np.abs(out_r["mult_mean"] - qy)))
                gm_i = float(np.mean(np.abs(out_g["mult_mean"] - qy)))
                const_maes.append(cm_i); s_c.append(cm_i)
                ridge_maes.append(rm_i); s_r.append(rm_i)
                gbm_maes.append(gm_i); s_g.append(gm_i)

                raw_widths.extend((2.0 * 1.6448536269514722 * sg).tolist())
                grp_widths.extend((2.0 * q90 * sg).tolist())
                pool_widths.extend((2.0 * qp90 * sg).tolist())

                c_r80 = err <= 1.2815515655446004 * sg
                c_r90 = err <= 1.6448536269514722 * sg
                c_r95 = err <= 1.959963984540054 * sg
                c_g80 = err <= q80 * sg
                c_g90 = err <= q90 * sg
                c_g95 = err <= q95 * sg
                c_p90 = err <= qp90 * sg

                raw_h80 += int(np.sum(c_r80)); raw_h90 += int(np.sum(c_r90)); raw_h95 += int(np.sum(c_r95))
                grp_h80 += int(np.sum(c_g80)); grp_h90 += int(np.sum(c_g90)); grp_h95 += int(np.sum(c_g95))
                pool_h90 += int(np.sum(c_p90))
                tot += len(qy)

                task_simul_80.append(int(np.all(c_g80)))
                task_simul_90.append(int(np.all(c_g90))); s_sim90.append(int(np.all(c_g90)))
                task_simul_95.append(int(np.all(c_g95)))
                task_cell_raw90.append(float(np.mean(c_r90))); s_raw_tc.append(float(np.mean(c_r90)))
                task_cell_grp80.append(float(np.mean(c_g80)))
                task_cell_grp90.append(float(np.mean(c_g90))); s_grp_tc.append(float(np.mean(c_g90)))
                task_cell_grp95.append(float(np.mean(c_g95)))
                task_cell_pool90.append(float(np.mean(c_p90))); s_pool_tc.append(float(np.mean(c_p90)))

                if k == 16 and tsd == test_seeds[0]:
                    all_y.append(qy)
                    all_m.append(out_np["mult_mean"])
                    all_s.append(sg * (q90 / 1.6448536269514722))

            by_seed[str(tsd)] = {
                "fire_np_mae": round(float(np.mean(s_np)), 4),
                "gbm_mae": round(float(np.mean(s_g)), 4),
                "ridge_mae": round(float(np.mean(s_r)), 4),
                "constant_mae": round(float(np.mean(s_c)), 4),
                "raw_cell_cov90": round(float(np.mean(s_raw_tc)), 4),
                "pooled_diag_cell_cov90": round(float(np.mean(s_pool_tc)), 4),
                "group_cell_cov90": round(float(np.mean(s_grp_tc)), 4),
                "task_simul_cov90": round(float(np.mean(s_sim90)), 4),
            }

        n_t = len(task_simul_90)
        by_k[str(k)] = {
            "n_tasks": n_t,
            "n_points": tot,
            "fire_np_mae": round(float(np.mean(np_maes)), 4),
            "fire_np_rmse": round(float(np.mean(np_rmses)), 4),
            "constant_mae": round(float(np.mean(const_maes)), 4),
            "ridge_mae": round(float(np.mean(ridge_maes)), 4),
            "gbm_mae": round(float(np.mean(gbm_maes)), 4),
            "raw_width_90_mean": round(float(np.mean(raw_widths)), 4),
            "raw_width_90_median": round(float(np.median(raw_widths)), 4),
            "group_conformal_width_90_mean": round(float(np.mean(grp_widths)), 4),
            "group_conformal_width_90_median": round(float(np.median(grp_widths)), 4),
            "pooled_diag_width_90_mean": round(float(np.mean(pool_widths)), 4),
            "pooled_diag_width_90_median": round(float(np.median(pool_widths)), 4),
            "group_q80": round(q80, 4),
            "group_q90": round(q90, 4),
            "group_q95": round(q95, 4),
            "group_rank_90": int(group_q[k]["90"]["rank"]),
            "task_simultaneous_cov80": round(sum(task_simul_80) / n_t, 4),
            "task_simultaneous_cov80_ci95": list(wilson_ci(sum(task_simul_80), n_t)),
            "task_simultaneous_cov90": round(sum(task_simul_90) / n_t, 4),
            "task_simultaneous_cov90_ci95": list(wilson_ci(sum(task_simul_90), n_t)),
            "task_simultaneous_cov95": round(sum(task_simul_95) / n_t, 4),
            "task_simultaneous_cov95_ci95": list(wilson_ci(sum(task_simul_95), n_t)),
            "group_cell_cov80": round(grp_h80 / tot, 4),
            "group_cell_cov80_cluster_ci95": list(task_cluster_ci(task_cell_grp80)),
            "group_cell_cov90": round(grp_h90 / tot, 4),
            "group_cell_cov90_cluster_ci95": list(task_cluster_ci(task_cell_grp90)),
            "group_cell_cov95": round(grp_h95 / tot, 4),
            "group_cell_cov95_cluster_ci95": list(task_cluster_ci(task_cell_grp95)),
            "raw_cell_cov90": round(raw_h90 / tot, 4),
            "raw_cell_cov90_cluster_ci95": list(task_cluster_ci(task_cell_raw90)),
            "pooled_diag_non_independent": {
                "note": "Historical diagnostic ONLY; pooled query cells violate i.i.d. exchangeability under within-task correlation.",
                "q90": round(qp90, 4),
                "cell_cov90": round(pool_h90 / tot, 4),
                "pooled_wilson_ci95": list(wilson_ci(pool_h90, tot)),
                "task_cluster_ci95": list(task_cluster_ci(task_cell_pool90)),
            },
            "by_seed": by_seed,
        }

    # Bias robustness (x0.6, x1.5) & OOD feature shift vs ALL baselines (kept separate from nominal metrics)
    bias_report: dict[str, Any] = {}
    for bf in (0.6, 1.5):
        xs_b, ys_b = sample_synthetic_ros_tasks(60, n_cells=48, feat_dim=4, seed=seed + 9100 + int(bf * 10))
        yb = ys_b * bf
        enp, er, eg, ec = [], [], [], []
        for i in range(60):
            ctx = [{"cell_features": xs_b[i, j], "observed_arrival_min": float(yb[i, j, 0])} for j in range(16)]
            qx, qy = xs_b[i, 16:], yb[i, 16:, 0]
            enp.append(float(np.mean(np.abs(model.adapt(ctx, qx)["mult_mean"] - qy))))
            er.append(float(np.mean(np.abs(ridge_ros_baseline(xs_b[i, :16], yb[i, :16, 0], qx)["mult_mean"] - qy))))
            eg.append(float(np.mean(np.abs(gbm_ros_baseline(xs_b[i, :16], yb[i, :16, 0], qx, seed=i)["mult_mean"] - qy))))
            ec.append(float(np.mean(np.abs(constant_ros_baseline(qx)["mult_mean"] - qy))))
        bias_report[f"x{bf}"] = {
            "fire_np_mae": round(float(np.mean(enp)), 4),
            "ridge_mae": round(float(np.mean(er)), 4),
            "gbm_mae": round(float(np.mean(eg)), 4),
            "constant_mae": round(float(np.mean(ec)), 4),
        }

    xs_ood, ys_ood = sample_synthetic_ros_tasks(60, n_cells=48, feat_dim=4, seed=seed + 9900)
    xs_ood_s = xs_ood.copy()
    xs_ood_s[:, :, 2:] += 0.5
    ood_np, ood_r, ood_g = [], [], []
    for i in range(60):
        ctx = [{"cell_features": xs_ood_s[i, j], "observed_arrival_min": float(ys_ood[i, j, 0])} for j in range(16)]
        qx, qy = xs_ood_s[i, 16:], ys_ood[i, 16:, 0]
        ood_np.append(float(np.mean(np.abs(model.adapt(ctx, qx)["mult_mean"] - qy))))
        ood_r.append(float(np.mean(np.abs(ridge_ros_baseline(xs_ood_s[i, :16], ys_ood[i, :16, 0], qx)["mult_mean"] - qy))))
        ood_g.append(float(np.mean(np.abs(gbm_ros_baseline(xs_ood_s[i, :16], ys_ood[i, :16, 0], qx, seed=i)["mult_mean"] - qy))))
    ood_shift = {
        "fire_np_mae": round(float(np.mean(ood_np)), 4),
        "ridge_mae": round(float(np.mean(ood_r)), 4),
        "gbm_mae": round(float(np.mean(ood_g)), 4),
    }

    k16 = by_k["16"]
    keep = (
        (k16["fire_np_mae"] <= 0.90 * k16["constant_mae"])
        and (k16["fire_np_mae"] <= k16["gbm_mae"] + 0.02)
        and (0.85 <= k16["task_simultaneous_cov90"] <= 1.0)
    )
    verdict = "KEPT" if keep else "DROPPED"
    reason = (
        f"K=16 (200 tasks, 5 seeds): MAE {k16['fire_np_mae']:.3f} vs const {k16['constant_mae']:.3f} "
        f"vs Ridge {k16['ridge_mae']:.3f} vs GBM {k16['gbm_mae']:.3f}; "
        f"group-conformal task-simultaneous cov90={k16['task_simultaneous_cov90']:.3f} {k16['task_simultaneous_cov90_ci95']} "
        f"(mean width={k16['group_conformal_width_90_mean']:.3f}, cell cov90={k16['group_cell_cov90']:.3f}); "
        f"raw cell cov90={k16['raw_cell_cov90']:.3f} {k16['raw_cell_cov90_cluster_ci95']}; "
        f"note: GBM/Ridge beat FireNP at K=32 and x0.6 bias."
    )

    ex_cx = torch.from_numpy(xs_cal[:2, :16])
    ex_cy = torch.from_numpy(ys_cal[:2, :16])
    ex_qx = torch.from_numpy(xs_cal[:2, 16:])
    exp_info = export_and_verify_parity(
        model,
        (ex_cx, ex_cy, ex_qx),
        art,
        edge_inputs=(torch.zeros(2, 4, 4), torch.ones(2, 4, 1), torch.zeros(2, 8, 4)),
        write_files=not (reuse_weights and w_path.is_file()),
    )
    wall = round(time.perf_counter() - t0, 3)

    metrics = {
        "params": count_params(model),
        "wall_time_s": wall,
        "by_context_k": by_k,
        "bias_robustness": bias_report,
        "feature_shift_ood_k16": ood_shift,
        "conformal_calibration": {
            "method": "group-level (task-exchangeable) split conformal: S_i = max_j |r_{i,j}| / sigma_{i,j}",
            "cal_tasks": 80,
            "cal_seed": seed + 555,
            "rank_formula": "ceil((n_tasks + 1) * (1 - alpha))",
            "assumption_note": "Provides marginal finite-sample simultaneous coverage over exchangeable tasks ONLY; does NOT guarantee conditional coverage per regime or per individual task.",
        },
        "verdict": verdict,
        "tag": "simulated-trained",
    }
    save_calibration_plot(np.concatenate(all_y), np.concatenate(all_m), np.concatenate(all_s), "FireNP K=16 (group-conformal)", art / "calibration.png")
    save_json(art / "scaling_curve.json", {"records": scaling})
    save_json(art / "ablation.json", {"rows": [{"variant": "constant_1.0", "mae_k16": k16["constant_mae"]}, {"variant": "ridge_context", "mae_k16": k16["ridge_mae"]}, {"variant": "gbm_context", "mae_k16": k16["gbm_mae"]}, {"variant": "fire_np_attentive", "mae_k16": k16["fire_np_mae"], "raw_cell_cov90": k16["raw_cell_cov90"], "group_task_simul_cov90": k16["task_simultaneous_cov90"], "group_cell_cov90": k16["group_cell_cov90"]}]})
    save_json(art / "metrics.json", metrics)
    save_json(art / "train_manifest.json", {"model": "FireNP", "git_sha": git_sha, "seed": seed, "config": {"feat_dim": 4, "hidden_dim": 48, "num_heads": 4, "compute_tier": "T0"}, "tag": "simulated-trained", "export": exp_info})
    _write_model_card(art, "FireNP", "Attentive conditional neural process for zero-gradient ROS multiplier adaptation. Uses group-level (task-exchangeable) split-conformal calibration; pooled-cell calibration retained strictly as a non-independent diagnostic.", {"compute_tier": "T0"}, metrics, verdict, reason, exp_info)
    write_checksums(art)
    return {"model": "FireNP", "verdict": verdict, "reason": reason, "metrics": metrics}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Train/evaluate all M1 ML models (S3-S7) on CPU.")
    p.add_argument("--out", default=str(ML_ROOT / "artifacts"))
    p.add_argument("--tier", default="T0")
    p.add_argument("--reuse-weights", action="store_true", help="Reuse existing weights.pt and model.pt without retraining.")
    args = p.parse_args(argv)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    git_sha = get_git_sha()

    results = [
        run_firemae(out_root, git_sha, reuse_weights=args.reuse_weights),
        run_defect_model(out_root, git_sha, reuse_weights=args.reuse_weights),
        run_regime_encoder(out_root, git_sha, reuse_weights=args.reuse_weights),
        run_fire_np(out_root, git_sha, reuse_weights=args.reuse_weights),
    ]
    res_dir = ML_ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    save_json(res_dir / "survival_table.json", {"git_sha": git_sha, "tag": "simulated-trained", "audit_revision": "post-audit-uncommitted", "models": results})

    lines = [
        "# SURVIVAL TABLE — `m1-data/ml` (Post-Audit Revision)",
        "",
        "> **Honest Kill-Rule Report:** Every model is graded strictly against `KILL_CRITERIA.md` on disjoint synthetic splits (`simulated-trained`). Tag `m1-ml2-v1.0` preserved at `714771e`.",
        "",
        "| Model | Verdict | Evidence |",
        "| --- | :---: | --- |",
    ]
    for r in results:
        lines.append(f"| `{r['model']}` | **{r['verdict']}** | {r['reason']} |")
    lines.append("")
    (ML_ROOT / "SURVIVAL_TABLE.md").write_text("\n".join(lines), encoding="utf-8")
    for r in results:
        print(f"{r['model']:16s} -> {r['verdict']:7s} | {r['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

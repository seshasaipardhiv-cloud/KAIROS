"""S7: Offline model export (TorchScript + weights + optional ONNX when onnx is installed) and parity check."""

from __future__ import annotations

import importlib.util
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _has_onnx_exporter() -> bool:
    return (
        importlib.util.find_spec("onnx") is not None
        or importlib.util.find_spec("onnxscript") is not None
    )


def export_and_verify_parity(
    model: torch.nn.Module,
    example_inputs: tuple[torch.Tensor, ...],
    out_dir: Path,
    tol: float = 1e-4,
    edge_inputs: tuple[torch.Tensor, ...] | None = None,
    write_files: bool = True,
) -> dict[str, Any]:
    """Export weights.pt + TorchScript model.pt (+ .onnx if exporter available) and check CPU parity, latency, memory.

    When write_files=False and weights.pt/model.pt already exist, reuses them strictly read-only.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()

    weights_path = out_dir / "weights.pt"
    ts_path = out_dir / "model.pt"
    if write_files or not (weights_path.is_file() and ts_path.is_file()):
        torch.save(model.state_dict(), weights_path)

    with torch.no_grad():
        eager_out = model(*example_inputs)
        eager_np = [o.cpu().numpy() for o in eager_out] if isinstance(eager_out, tuple) else [eager_out.cpu().numpy()]

    if write_files or not ts_path.is_file():
        traced = torch.jit.trace(model, example_inputs, strict=False, check_trace=False)
        traced.save(str(ts_path))
    reloaded = torch.jit.load(str(ts_path), map_location="cpu")
    reloaded.eval()

    tracemalloc.start()
    with torch.no_grad():
        t0 = time.perf_counter()
        for _ in range(10):
            ts_out = reloaded(*example_inputs)
        lat_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
    _, peak_py_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    ts_np = [o.cpu().numpy() for o in ts_out] if isinstance(ts_out, tuple) else [ts_out.cpu().numpy()]
    ts_max_diff = float(max(np.max(np.abs(a - b)) for a, b in zip(eager_np, ts_np)))
    ts_finite = bool(all(np.isfinite(x).all() for x in ts_np))

    edge_max_diff: float | None = None
    edge_ok: bool | None = None
    if edge_inputs is not None:
        with torch.no_grad():
            e_out = model(*edge_inputs)
            t_out = reloaded(*edge_inputs)
        e_np = [o.cpu().numpy() for o in e_out] if isinstance(e_out, tuple) else [e_out.cpu().numpy()]
        t_np = [o.cpu().numpy() for o in t_out] if isinstance(t_out, tuple) else [t_out.cpu().numpy()]
        edge_max_diff = float(max(np.max(np.abs(a - b)) for a, b in zip(e_np, t_np)))
        edge_ok = bool(edge_max_diff <= tol and all(np.isfinite(x).all() for x in t_np))

    torch_export_ok = False
    torch_export_note = "not checked"
    try:
        torch.export.export(model, example_inputs)
        torch_export_ok = True
        torch_export_note = "torch.export.export succeeded on CPU"
    except Exception as exc:
        torch_export_note = f"torch.export failed: {type(exc).__name__}: {exc}"

    result: dict[str, Any] = {
        "weights_path": weights_path.name,
        "torchscript_path": ts_path.name,
        "torchscript_size_bytes": int(ts_path.stat().st_size),
        "cpu_latency_ms": round(float(lat_ms), 3),
        "peak_python_bytes": int(peak_py_bytes),
        "torchscript_max_abs_diff": ts_max_diff,
        "torchscript_finite": ts_finite,
        "torchscript_parity_ok": bool(ts_max_diff <= tol and ts_finite),
        "edge_max_abs_diff": edge_max_diff,
        "edge_parity_ok": edge_ok,
        "torch_export_ok": torch_export_ok,
        "torch_export_note": torch_export_note,
        "onnx_exported": False,
        "onnx_parity_ok": False,
        "onnx_max_abs_diff": None,
        "onnx_note": "onnx/onnxscript not installed in offline environment (onnxruntime only); TorchScript CPU parity verified.",
    }

    if _has_onnx_exporter():
        onnx_path = out_dir / "model.onnx"
        try:
            torch.onnx.export(model, example_inputs, str(onnx_path), opset_version=17, dynamo=False)
            import onnxruntime as ort  # type: ignore

            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            feed = {inp.name: t.cpu().numpy() for inp, t in zip(sess.get_inputs(), example_inputs)}
            ort_out = sess.run(None, feed)
            onnx_diff = float(max(np.max(np.abs(a - b)) for a, b in zip(eager_np, ort_out)))
            result.update(
                {
                    "onnx_exported": True,
                    "onnx_path": onnx_path.name,
                    "onnx_max_abs_diff": onnx_diff,
                    "onnx_parity_ok": bool(onnx_diff <= tol),
                    "onnx_note": "ONNX exported and verified with onnxruntime CPUExecutionProvider.",
                }
            )
        except Exception as exc:
            result["onnx_note"] = f"ONNX export attempted but failed: {type(exc).__name__}: {exc}"

    return result

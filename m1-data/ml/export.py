"""S7: Offline model export (TorchScript + weights + optional ONNX when onnx is installed) and parity check."""

from __future__ import annotations

import importlib.util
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
) -> dict[str, Any]:
    """Export weights.pt + TorchScript model.pt (+ .onnx if exporter available) and check CPU parity."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()

    weights_path = out_dir / "weights.pt"
    torch.save(model.state_dict(), weights_path)

    with torch.no_grad():
        eager_out = model(*example_inputs)
        if isinstance(eager_out, tuple):
            eager_np = [o.cpu().numpy() for o in eager_out]
        else:
            eager_np = [eager_out.cpu().numpy()]

    ts_path = out_dir / "model.pt"
    traced = torch.jit.trace(model, example_inputs, strict=False, check_trace=False)
    traced.save(str(ts_path))
    reloaded = torch.jit.load(str(ts_path), map_location="cpu")
    reloaded.eval()
    with torch.no_grad():
        ts_out = reloaded(*example_inputs)
        ts_np = [o.cpu().numpy() for o in ts_out] if isinstance(ts_out, tuple) else [ts_out.cpu().numpy()]
    ts_max_diff = float(max(np.max(np.abs(a - b)) for a, b in zip(eager_np, ts_np)))

    result: dict[str, Any] = {
        "weights_path": weights_path.name,
        "torchscript_path": ts_path.name,
        "torchscript_max_abs_diff": ts_max_diff,
        "torchscript_parity_ok": bool(ts_max_diff <= tol),
        "onnx_exported": False,
        "onnx_parity_ok": False,
        "onnx_max_abs_diff": None,
        "onnx_note": "onnx/onnxscript not installed in offline environment; TorchScript parity verified instead.",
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

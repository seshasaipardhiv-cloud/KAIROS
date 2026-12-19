"""S8 ONNX export, SHA-256 verification, and CPU parity test against PyTorch via onnxruntime."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

from .repro import sha256_file


def export_and_verify_onnx(
    model: nn.Module,
    sample_inputs: tuple[torch.Tensor, ...],
    input_names: list[str],
    output_names: list[str],
    out_path: str | Path,
    parity_tol: float = 1e-4,
    opset_version: int = 17,
) -> dict[str, Any]:
    """Export PyTorch model to self-contained ONNX, validate graph, and verify CPU parity via onnxruntime."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to(torch.device("cpu")).eval()
    inputs_cpu = tuple(t.detach().to(torch.device("cpu")) for t in sample_inputs)

    torch.onnx.export(
        model_cpu,
        inputs_cpu,
        str(out),
        input_names=input_names,
        output_names=output_names,
        opset_version=int(opset_version),
        do_constant_folding=True,
        dynamo=False,
    )

    onnx_model = onnx.load(str(out))
    onnx.checker.check_model(onnx_model)

    with torch.no_grad():
        pt_out = model_cpu(*inputs_cpu)
    pt_tuple = pt_out if isinstance(pt_out, tuple) else (pt_out,)

    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    feed = {name: t.numpy() for name, t in zip(input_names, inputs_cpu)}
    ort_outs = sess.run(output_names, feed)

    max_diff = 0.0
    for pt_t, ort_a in zip(pt_tuple, ort_outs):
        diff = float(np.max(np.abs(pt_t.numpy() - np.asarray(ort_a))))
        max_diff = max(max_diff, diff)

    passed = max_diff <= float(parity_tol)
    if not passed:
        raise AssertionError(
            f"ONNX CPU parity failed for {out.name}: max_abs_diff={max_diff:.3e} > tol={parity_tol:.3e}"
        )

    return {
        "onnx_path": out.name,
        "onnx_sha256": sha256_file(out),
        "size_bytes": int(out.stat().st_size),
        "opset_version": int(opset_version),
        "runtime": "onnxruntime_cpu",
        "max_abs_diff": float(max_diff),
        "parity_tol": float(parity_tol),
        "parity_passed": bool(passed),
    }

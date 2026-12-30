"""Export the chosen model to ONNX (for the API) and to a small binary (for the browser).

    python -m nabda.export --ckpt runs/vit_mae/best.pt --results results/results.json --out models
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .labels import CLASSES, LEADS, NAMES
from .models import build, explain_record


class Deploy(nn.Module):
    """Microvolts (batch, leads, 1000) + lead numbers -> 13 raw scores and the map behind them."""

    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, ecg, leads):
        return explain_record(self.m, ecg, leads)


def main(a):
    out = Path(a.out); out.mkdir(exist_ok=True, parents=True)
    ck = torch.load(a.ckpt, map_location="cpu")
    model = build(ck["model"]).eval(); model.load_state_dict(ck["state"])
    x = torch.randn(2, 5, 1000) * 200
    B, L = torch.export.Dim("batch", min=1, max=512), torch.export.Dim("n_leads", min=1, max=8)
    torch.onnx.export(Deploy(model).eval(), (x, torch.arange(5)), out / "nabda.onnx", input_names=["ecg", "leads"], output_names=["scores", "map"],
                      dynamic_shapes={"ecg": {0: B, 1: L}, "leads": {0: L}}, dynamo=True, external_data=False)
    # Fold constants first. Without this the weights hide behind Transpose nodes
    # and the quantizer silently skips them.
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    o = ort.SessionOptions()
    o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    o.optimized_model_filepath = str(out / "folded.onnx")
    ort.InferenceSession(str(out / "nabda.onnx"), o, providers=["CPUExecutionProvider"])
    quantize_dynamic(out / "folded.onnx", out / "nabda.int8.onnx", weight_type=QuantType.QInt8, per_channel=True)
    (out / "folded.onnx").unlink()

    R = json.loads(Path(a.results).read_text())
    config = {"classes": CLASSES, "names": NAMES, "leads": LEADS,
              "calibration": {c: {k: v[k] for k in ("a", "b", "threshold_prob")} for c, v in R["calibration"].items()}}
    (out / "config.json").write_text(json.dumps(config, indent=1))

    # Browser format: int8 weights, one scale per row, bias and norms as float32.
    blob, index = bytearray(), {}
    for name, t in model.state_dict().items():
        t = t.float().numpy()
        while len(blob) % 4: blob.append(0)
        if t.ndim >= 2 and name.endswith("weight"):
            t = t.reshape(-1, t.shape[-1])
            s = np.abs(t).max(1, keepdims=True) / 127
            index[name] = {"shape": t.shape, "at": len(blob), "q": True}
            blob += s.astype("<f4").tobytes() + np.round(t / s).astype(np.int8).tobytes()
        else:
            index[name] = {"shape": t.shape, "at": len(blob), "q": False}
            blob += t.astype("<f4").tobytes()
    (out / "nabda.bin").write_bytes(blob)
    (out / "nabda.index.json").write_text(json.dumps(index))
    for f in sorted(out.iterdir()):
        print(f.name, round(f.stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--ckpt", required=True); a.add_argument("--results", required=True); a.add_argument("--out", default="models")
    main(a.parse_args())

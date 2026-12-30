"""The web service.   uvicorn nabda.api:app --port 8000"""
import json
import os
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
MODELS = Path(os.environ.get("NABDA_MODELS", ROOT / "models"))
CFG = json.loads((MODELS / "config.json").read_text())
_opt = ort.SessionOptions()
_opt.intra_op_num_threads = int(os.environ.get("NABDA_THREADS", "2"))
SESSION = ort.InferenceSession(str(MODELS / os.environ.get("NABDA_MODEL", "nabda.int8.onnx")), _opt, providers=["CPUExecutionProvider"])

app = FastAPI(title="Nabda ECG", description="Research and teaching only. Not a medical device.")


class ECG(BaseModel):
    signal: list[list[float]] = Field(description="one list of values per lead, at least 10 seconds")
    leads: list[str] = Field(description="lead names in the same order, for example ['I'] or ['I','II','V1',...]")
    fs: int = Field(100, ge=50, le=2000, description="samples per second")
    unit: str = Field("mV", pattern="^(mV|uV)$")


def prepare(e: ECG):
    names = [l.strip().upper() for l in e.leads]
    if len(names) != len(e.signal):
        raise HTTPException(422, "leads and signal must have the same length")
    if len(set(map(len, e.signal))) != 1:
        raise HTTPException(422, "every lead needs the same number of samples")
    if len(set(names)) != len(names):
        raise HTTPException(422, "a lead is given twice")
    use = [(CFG["leads"].index(n), i) for i, n in enumerate(names) if n in CFG["leads"]]
    if not use:
        raise HTTPException(422, f"need at least one of {CFG['leads']}")
    use.sort()
    x = np.asarray([e.signal[i] for _, i in use], np.float32)
    if not np.isfinite(x).all():
        raise HTTPException(422, "signal contains missing values")
    if e.unit == "mV":
        x = x * 1000
    if e.fs != 100:
        r = Fraction(100, e.fs)
        x = resample_poly(x, r.numerator, r.denominator, axis=1).astype(np.float32)
    if x.shape[1] < 1000:
        raise HTTPException(422, "need at least 10 seconds")
    x = x[:, :1000]
    if (x.std(1) < 1).any():
        raise HTTPException(422, "a lead is flat: check the electrode or the unit")
    return x, [k for k, _ in use]


@app.get("/api/health")
def health():
    return {"ok": True, "classes": CFG["classes"]}


@app.post("/api/predict")
def predict(e: ECG):
    x, leads = prepare(e)
    t = time.perf_counter()
    scores, heat = SESSION.run(None, {"ecg": x[None], "leads": np.asarray(leads, np.int64)})
    ms = (time.perf_counter() - t) * 1000
    out = []
    for i, c in enumerate(CFG["classes"]):
        k = CFG["calibration"][c]
        p = float(1 / (1 + np.exp(-(k["a"] * scores[0, i] + k["b"]))))
        out.append({"code": c, "name": CFG["names"][c], "probability": round(p, 4),
                    "threshold": k["threshold_prob"], "flag": p >= k["threshold_prob"]})
    top = max((r for r in out if r["code"] != "NORM"), key=lambda r: r["probability"] / max(r["threshold"], 1e-6))
    c = CFG["classes"].index(top["code"])
    warn = [] if len(leads) == 8 else ["Probabilities and thresholds were calibrated on 12 leads. With fewer leads they are less reliable."]
    return {"findings": out, "explained": top["code"], "map": heat[0, :, :, c].round(3).tolist(),
            "map_leads": [CFG["leads"][i] for i in leads], "ms": round(ms, 1), "warnings": warn,
            "notice": "Research and teaching only. Not a medical device."}


if (ROOT / "web").exists():
    app.mount("/", StaticFiles(directory=ROOT / "web", html=True))

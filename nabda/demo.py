"""Collect everything the browser demo needs into web/.

    python -m nabda.demo --data data --models models --web web
"""
import argparse
import base64
import json
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd

from .labels import CLASSES, NAMES

WANT = ["NORM", "MI", "AFIB", "LBBB", "RBBB", "LVH", "PVC", "AVB1", "BRADY", "TACHY"]


def main(a):
    data, web, models = Path(a.data), Path(a.web), Path(a.models)
    meta = pd.read_csv(data / "ptbxl_meta.csv")
    test = np.where(meta.strat_fold == 10)[0]
    x, y = np.load(data / "ptbxl_x.npy", mmap_mode="r"), np.load(data / "ptbxl_y.npy")
    s = ort.InferenceSession(str(models / "nabda.onnx"))
    cfg = json.loads((models / "config.json").read_text())
    thr = np.array([cfg["calibration"][c]["threshold_prob"] for c in CLASSES])
    A = np.array([cfg["calibration"][c]["a"] for c in CLASSES]); B = np.array([cfg["calibration"][c]["b"] for c in CLASSES])
    rng, out, used = np.random.default_rng(a.seed), [], set()

    def add(i, title, p):
        used.add(i)
        m = meta.iloc[i]
        truth = [NAMES[c] for k, c in enumerate(CLASSES) if y[i, k] == 1]
        who = {"M": "Man", "F": "Woman"}[m.sex] + ("" if pd.isna(m.age) else f", {int(m.age)}")
        out.append({"title": title, "truth": ", ".join(t if j == 0 else (t[0].lower() if t[1].islower() else t[0]) + t[1:] for j, t in enumerate(truth)),
                    "caption": f"{who}. PTB-XL record {m.ecg_id}, a test patient the network never saw.", "signal": np.asarray(x[i]).tolist()})
        print(title, m.ecg_id, truth, [(c, round(float(v), 2)) for c, v in zip(CLASSES, p) if v > .3])

    def prob(i):
        z = s.run(None, {"ecg": np.asarray(x[i], np.float32)[None], "leads": np.arange(8)})[0][0]
        return 1 / (1 + np.exp(-(A * z + B)))

    for c in WANT:                      # one typical recording per finding, chosen at random
        k = CLASSES.index(c)
        for i in rng.permutation(test[y[test, k] == 1]):
            p = prob(i)
            if i not in used and p[k] >= max(thr[k], .5):
                add(i, NAMES[c], p); break
    k = CLASSES.index("MI")             # and one mistake, because every model makes them
    for i in rng.permutation(test[y[test, k] == 1]):
        p = prob(i)
        if p[k] < thr[k]:
            add(i, "A mistake: missed heart attack signs", p); break
    order = [1, 0] + list(range(2, len(out)))
    (web / "samples.json").write_text(json.dumps([out[i] for i in order], separators=(",", ":")))
    shutil.copy(models / "nabda.index.json", web / "nabda.index.json")
    # Base64 inside JSON, because some free hosts refuse to serve .bin files.
    (web / "weights.json").write_text(json.dumps([base64.b64encode((models / "nabda.bin").read_bytes()).decode()]))
    cfg["metrics"] = json.loads(Path(a.metrics).read_text()) if a.metrics else {"title": "", "items": []}
    (web / "config.json").write_text(json.dumps(cfg))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="data"); a.add_argument("--models", default="models"); a.add_argument("--web", default="web")
    a.add_argument("--metrics", default="results/headline.json"); a.add_argument("--seed", type=int, default=0)
    main(a.parse_args())

"""Speed and accuracy of the exported files.   python -m nabda.bench --data data"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd

from .evaluate import mean_auc


def main(a):
    data, out = Path(a.data), {}
    k = pd.read_csv(data / "ptbxl_meta.csv").strat_fold.values == 10
    x, y = np.load(data / "ptbxl_x.npy")[k].astype(np.float32), np.load(data / "ptbxl_y.npy")[k]
    for f in ("nabda.onnx", "nabda.int8.onnx"):
        o = ort.SessionOptions(); o.intra_op_num_threads = a.threads
        s = ort.InferenceSession(str(Path(a.models) / f), o, providers=["CPUExecutionProvider"])
        p, ms = [], []
        for i in range(len(x)):
            t = time.perf_counter()
            p.append(s.run(["scores"], {"ecg": x[i:i + 1], "leads": np.arange(8)})[0][0])
            ms.append((time.perf_counter() - t) * 1000)
        out[f] = {"MB": round((Path(a.models) / f).stat().st_size / 1e6, 2), "super_auroc": round(mean_auc(y, np.array(p), range(5)), 4),
                  "ms_median": round(float(np.median(ms)), 1), "ms_p95": round(float(np.percentile(ms, 95)), 1), "threads": a.threads}
        print(f, out[f], flush=True)
    Path(a.out, "speed.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="data"); a.add_argument("--models", default="models"); a.add_argument("--out", default="results"); a.add_argument("--threads", type=int, default=2)
    main(a.parse_args())

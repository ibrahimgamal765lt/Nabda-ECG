"""Turn the two public zip files into compact arrays.

    python -m nabda.prepare --ptbxl ptbxl.zip --chapman chap.zip --out data

Signals are saved as int16 microvolts, shape (records, 8 leads, 1000 samples).
"""
import argparse
import ast
import io
import re
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from .labels import CLASSES, LEAD_IDX, PTBXL_FINDING, SNOMED

_zip = None


def _open(path):
    global _zip
    _zip = zipfile.ZipFile(path)


def _read_ptbxl(name):
    x = np.frombuffer(_zip.read(name), dtype="<i2").reshape(1000, 12)
    return x[:, LEAD_IDX].T


def _read_chapman(stem):
    """Return (signal or None, header fields)."""
    head = _zip.read(stem + ".hea").decode("latin-1")
    first = head.split("\n")[0].split()
    leads = [ln.split()[-1].upper() for ln in head.split("\n")[1:13]]
    expected = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    if first[1] != "12" or first[2] != "500" or first[3] != "5000" or leads != expected:
        return None, None
    raw = _zip.read(stem + ".mat")
    x = np.frombuffer(raw[24:24 + 12 * 5000 * 2], dtype="<i2")
    if x.size != 60000:
        return None, None
    x = x.reshape(5000, 12)[:, LEAD_IDX].T.astype(np.float32)
    if (x.std(axis=1) < 1).any():       # a dead lead
        return None, None
    x = resample_poly(x, 1, 5, axis=1)  # 500 Hz -> 100 Hz with anti-alias filter
    get = lambda k: (re.search(rf"#\s*{k}:\s*(.*)", head) or [None, ""])[1].strip()
    info = {"id": stem.split("/")[-1], "age": get("Age"), "sex": get("Sex"), "dx": get("Dx")}
    return np.clip(np.round(x), -32768, 32767).astype(np.int16), info


def ptbxl(path, out, workers):
    z = zipfile.ZipFile(path)
    root = next(n for n in z.namelist() if n.endswith("ptbxl_database.csv"))[: -len("ptbxl_database.csv")]
    df = pd.read_csv(io.BytesIO(z.read(root + "ptbxl_database.csv")))
    scp = pd.read_csv(io.BytesIO(z.read(root + "scp_statements.csv")), index_col=0)
    to_super = scp[scp.diagnostic == 1].diagnostic_class.to_dict()
    y = np.zeros((len(df), len(CLASSES)), np.int8)
    for i, s in enumerate(df.scp_codes):
        for code in ast.literal_eval(s):
            if code in to_super:
                y[i, CLASSES.index(to_super[code])] = 1
            if code in PTBXL_FINDING:
                y[i, CLASSES.index(PTBXL_FINDING[code])] = 1
    # Records without any diagnostic statement have unknown superclasses (-1).
    y[y[:, :5].sum(1) == 0, :5] = -1
    with ProcessPoolExecutor(workers, initializer=_open, initargs=(path,)) as ex:
        x = np.stack(list(ex.map(_read_ptbxl, [root + f + ".dat" for f in df.filename_lr], chunksize=200)))
    np.save(out / "ptbxl_x.npy", x)
    np.save(out / "ptbxl_y.npy", y)
    meta = df[["ecg_id", "patient_id", "age", "sex", "strat_fold"]].copy()
    meta["sex"] = meta.sex.map({0: "M", 1: "F"})
    meta["age"] = meta.age.where(meta.age <= 89)  # 300 means "over 89, hidden"
    meta.to_csv(out / "ptbxl_meta.csv", index=False)
    print("PTB-XL", x.shape, dict(zip(CLASSES, (y == 1).sum(0).tolist())))


def chapman(path, out, workers):
    z = zipfile.ZipFile(path)
    stems = sorted(n[:-4] for n in z.namelist() if n.endswith(".mat"))
    xs, rows = [], []
    with ProcessPoolExecutor(workers, initializer=_open, initargs=(path,)) as ex:
        for x, info in ex.map(_read_chapman, stems, chunksize=200):
            if x is not None:
                xs.append(x)
                rows.append(info)
    meta = pd.DataFrame(rows)
    y = np.full((len(meta), len(CLASSES)), -1, np.int8)
    for c in set(SNOMED.values()):
        y[:, CLASSES.index(c)] = 0
    for i, dx in enumerate(meta.dx):
        for code in dx.split(","):
            if code.strip() in SNOMED:
                y[i, CLASSES.index(SNOMED[code.strip()])] = 1
    np.save(out / "chapman_x.npy", np.stack(xs))
    np.save(out / "chapman_y.npy", y)
    meta.to_csv(out / "chapman_meta.csv", index=False)
    print("Chapman", len(xs), "of", len(stems), dict(zip(CLASSES, (y == 1).sum(0).tolist())))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--ptbxl"); a.add_argument("--chapman")
    a.add_argument("--out", default="data"); a.add_argument("--workers", type=int, default=4)
    a = a.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.ptbxl: ptbxl(a.ptbxl, out, a.workers)
    if a.chapman: chapman(a.chapman, out, a.workers)

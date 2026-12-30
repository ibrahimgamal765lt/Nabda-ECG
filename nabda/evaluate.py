"""Test everything on patients the models never saw.

    python -m nabda.evaluate predict --runs runs --data data      # slow part, cached
    python -m nabda.evaluate report  --runs runs --data data --out results
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from .labels import CLASSES

LEAD_SETS = {"12 leads": None, "limb leads (I, II)": [0, 1], "1 lead (I, smartwatch)": [0]}


# ----------------------------------------------------------------- predictions
def predict_all(a):
    import torch
    from .models import build
    from .train import DEV, predict
    if a.threads:
        torch.set_num_threads(a.threads)
    data, cache = Path(a.data), Path(a.runs) / "preds"
    cache.mkdir(exist_ok=True)
    x = torch.from_numpy(np.load(data / "ptbxl_x.npy"))
    fold = pd.read_csv(data / "ptbxl_meta.csv").strat_fold.values
    for run in sorted(Path(a.runs).glob("*/best.pt")):
        name = run.parent.name
        ck = torch.load(run, map_location=DEV)
        model = build(ck["model"]).to(DEV); model.load_state_dict(ck["state"])
        jobs = [("val", x[fold == 9], None), ("test", x[fold == 10], None)]
        if name in ("cnn", "vit_scratch", "vit_mae"):
            jobs.append(("chapman", None, None))
        if name in ("cnn", "cnn_leaddrop", "vit_mae"):
            for s, l in list(LEAD_SETS.items())[1:]:
                jobs.append((f"test-{len(l)}lead", x[fold == 10], l))
        for split, xs, leads in jobs:
            f = cache / f"{name}__{split}.npy"
            if f.exists() and f.stat().st_mtime > run.stat().st_mtime:
                continue
            if xs is None:
                xs = torch.from_numpy(np.load(data / "chapman_x.npy"))
            np.save(f, predict(model, xs, leads))
            print(f.name, flush=True)


# ------------------------------------------------------------------ statistics
def mean_auc(y, p, cols):
    out = []
    for c in cols:
        k = y[:, c] >= 0
        if 0 < y[k, c].sum() < k.sum():
            out.append(roc_auc_score(y[k, c], p[k, c]))
    return float(np.mean(out))


def boot_groups(patients, n, seed=0):
    """Resample whole patients, because two ECGs of one patient are not independent."""
    rng = np.random.default_rng(seed)
    _, g = np.unique(patients, return_inverse=True)
    order = np.argsort(g); starts = np.r_[0, np.cumsum(np.bincount(g))]
    G = len(starts) - 1
    for _ in range(n):
        yield np.concatenate([order[starts[i]:starts[i + 1]] for i in rng.integers(0, G, G)])


def ci(v):
    return [round(float(q), 4) for q in np.percentile(v, [2.5, 97.5])]


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def ece(y, p, bins=15):
    """Expected calibration error with equal-count bins."""
    o = np.argsort(p)
    return float(sum(len(b) / len(p) * abs(y[b].mean() - p[b].mean()) for b in np.array_split(o, bins)))


def platt(y, z):
    m = LogisticRegression(C=1e6).fit(z[:, None], y)
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def conformal_threshold(pos_scores, miss=0.10):
    """Largest threshold whose expected miss rate on new patients is at most `miss`.

    With n sick calibration patients, using the k-th smallest of their scores,
    k = floor((n + 1) * miss), gives P(a new sick patient scores below it) <= miss,
    if new patients come from the same population.
    """
    s = np.sort(pos_scores)
    k = int(np.floor((len(s) + 1) * miss))
    return float(s[k - 1]) if k >= 1 else -np.inf


def sens_spec(y, z, t):
    hit = z >= t
    return round(float(hit[y == 1].mean()), 4), round(float((~hit[y == 0]).mean()), 4)


def report(a):
    data, runs, out = Path(a.data), Path(a.runs), Path(a.out)
    out.mkdir(exist_ok=True, parents=True)
    y = np.load(data / "ptbxl_y.npy"); meta = pd.read_csv(data / "ptbxl_meta.csv")
    fold = meta.strat_fold.values
    yv, yt, mt = y[fold == 9], y[fold == 10], meta[fold == 10]
    yc = np.load(data / "chapman_y.npy")
    P = {f.stem: np.load(f) for f in (runs / "preds").glob("*.npy")}
    for s in ("val", "test", "chapman"):
        P[f"ensemble__{s}"] = (P[f"cnn__{s}"] + P[f"vit_mae__{s}"]) / 2
    R = {"classes": CLASSES, "n": {"val": len(yv), "test": len(yt), "test_patients": int(mt.patient_id.nunique()), "chapman": len(yc)}}
    every, sup = range(len(CLASSES)), range(5)
    mains = ["cnn", "vit_scratch", "vit_mae", "ensemble"]

    # 1. Benchmark on held-out PTB-XL patients, with paired bootstrap
    known = (yt[:, 0] >= 0)
    boots = list(boot_groups(mt.patient_id.values, a.boot))
    dist, R["ptbxl"] = {}, {}
    for m in mains:
        p = P[m + "__test"]
        dist[m] = np.array([mean_auc(yt[b], p[b], sup) for b in boots])
        R["ptbxl"][m] = {
            "super_auroc": round(mean_auc(yt, p, sup), 4), "super_ci": ci(dist[m]),
            "all_auroc": round(mean_auc(yt, p, every), 4),
            "super_auprc": round(float(np.mean([average_precision_score(yt[known, c], p[known, c]) for c in sup])), 4),
            "per_class": {CLASSES[c]: round(mean_auc(yt, p, [c]), 4) for c in every}}
    R["differences"] = {f"{q} minus {r}": {"mean": round(float((dist[q] - dist[r]).mean()), 4), "ci": ci(dist[q] - dist[r])}
                        for q, r in (("vit_mae", "vit_scratch"), ("vit_mae", "cnn"), ("ensemble", "cnn"), ("ensemble", "vit_mae"))}

    # 2. Few labels
    R["few_labels"] = {}
    for f in ("0.01", "0.1"):
        R["few_labels"][f] = {m: round(mean_auc(yt, P[f"{m}_{f}__test"], sup), 4) for m in ("cnn", "scratch", "mae") if f"{m}_{f}__test" in P}
    R["few_labels"]["1.0"] = {"cnn": R["ptbxl"]["cnn"]["super_auroc"], "scratch": R["ptbxl"]["vit_scratch"]["super_auroc"], "mae": R["ptbxl"]["vit_mae"]["super_auroc"]}

    # 3. Fewer leads
    R["fewer_leads"] = {}
    for m in ("cnn", "cnn_leaddrop", "vit_mae"):
        R["fewer_leads"][m] = {"12 leads": {CLASSES[c]: round(mean_auc(yt, P[m + "__test"], [c]), 4) for c in every}}
        for s, l in list(LEAD_SETS.items())[1:]:
            p = P[f"{m}__test-{len(l)}lead"]
            R["fewer_leads"][m][s] = {CLASSES[c]: round(mean_auc(yt, p, [c]), 4) for c in every}

    # 4. Second hospital, never used for training
    ext = [c for c in every if (yc[:, c] == 1).sum() >= 50]
    R["external"] = {m: {CLASSES[c]: round(mean_auc(yc, P[m + "__chapman"], [c]), 4) for c in ext} for m in mains}
    R["external_positives"] = {CLASSES[c]: int((yc[:, c] == 1).sum()) for c in ext}

    # 5. Calibration and thresholds for the deployed model
    D = a.deploy
    zv, zt, zc = P[D + "__val"], P[D + "__test"], P[D + "__chapman"]
    R["deploy"], R["calibration"], R["operating"] = D, {}, {}
    rng = np.random.default_rng(0)
    local = rng.permutation(len(yc)); cal, rest = local[:a.local], local[a.local:]
    for c in every:
        n = CLASSES[c]; kv, kt = yv[:, c] >= 0, yt[:, c] >= 0
        w, b = platt(yv[kv, c], zv[kv, c])
        t = conformal_threshold(zv[yv[:, c] == 1, c])
        R["calibration"][n] = {"a": w, "b": b, "threshold_logit": t, "threshold_prob": round(float(sigmoid(w * t + b)), 4),
                               "ece_before": round(ece(yt[kt, c], sigmoid(zt[kt, c])), 4),
                               "ece_after": round(ece(yt[kt, c], sigmoid(w * zt[kt, c] + b)), 4)}
        s, sp = sens_spec(yt[kt, c], zt[kt, c], t)
        row = {"calibration_positives": int((yv[:, c] == 1).sum()), "test_sens": s, "test_spec": sp}
        if c in ext:
            row["ext_sens"], row["ext_spec"] = sens_spec(yc[rest, c], zc[rest, c], t)
            pos = zc[cal][yc[cal, c] == 1, c]
            row["local_positives"] = len(pos)
            if len(pos) >= 9:       # below 9 positives no 90% promise is possible
                row["ext_sens_recal"], row["ext_spec_recal"] = sens_spec(yc[rest, c], zc[rest, c], conformal_threshold(pos))
        R["operating"][n] = row

    # 6. Fairness: does it work equally well for everyone?
    age = mt.age.fillna(90).values
    groups = {"women": mt.sex.values == "F", "men": mt.sex.values == "M", "under 50": age < 50, "50 to 69": (age >= 50) & (age < 70), "70 and over": age >= 70}
    pt = {c: R["calibration"][CLASSES[c]]["threshold_logit"] for c in sup}
    R["subgroups"] = {g: {"n": int(k.sum()), "super_auroc": round(mean_auc(yt[k], zt[k], sup), 4),
                          "ci": ci([mean_auc(yt[k][b], zt[k][b], sup) for b in boot_groups(mt.patient_id.values[k], a.boot // 2)]),
                          "MI_sensitivity": sens_spec(yt[k & known, 1], zt[k & known, 1], pt[1])[0]} for g, k in groups.items()}
    (out / "results.json").write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["predict", "report"])
    a.add_argument("--data", default="data"); a.add_argument("--runs", default="runs"); a.add_argument("--out", default="results")
    a.add_argument("--boot", type=int, default=1000); a.add_argument("--local", type=int, default=2000)
    a.add_argument("--deploy", default="vit_mae"); a.add_argument("--threads", type=int, default=0)
    a = a.parse_args()
    {"predict": predict_all, "report": report}[a.mode](a)

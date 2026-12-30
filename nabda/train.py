"""Pre-train without labels, then fine-tune with labels.

    python -m nabda.train pretrain --epochs 60 --out runs/mae
    python -m nabda.train fit --model vit --init runs/mae/last.pt --out runs/vit_mae
    python -m nabda.train fit --model cnn --out runs/cnn
"""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from .labels import CLASSES
from .models import Encoder, MaskedAutoencoder, build, predict_record

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def amp():
    return torch.autocast(DEV, dtype=torch.bfloat16)


def load(data):
    data = Path(data)
    x = torch.from_numpy(np.load(data / "ptbxl_x.npy"))
    y = torch.from_numpy(np.load(data / "ptbxl_y.npy")).float()
    return x, y, pd.read_csv(data / "ptbxl_meta.csv")


def augment(x):
    """Random window, wave height, slow baseline drift and noise (in microvolts)."""
    B, L, T = x.shape
    s = int(torch.randint(0, T - 800 + 1, ()))
    x = x[..., s:s + 800].to(DEV).float()
    x = x * (1 + 0.15 * torch.randn(B, 1, 1, device=DEV))
    t = torch.arange(800, device=DEV) / 100
    f, ph = torch.rand(2, B, L, 1, device=DEV)
    x = x + 60 * torch.rand(B, 1, 1, device=DEV) * torch.sin(2 * math.pi * ((0.05 + 0.4 * f) * t + ph))
    return x + 15 * torch.rand(B, 1, 1, device=DEV) * torch.randn_like(x)


def masked_bce(logits, y):
    """Labels of -1 are unknown and do not count."""
    known = (y >= 0).float()
    loss = F.binary_cross_entropy_with_logits(logits.float(), y.clamp(min=0) * 0.96 + 0.02, reduction="none")
    return (loss * known).sum() / known.sum()


@torch.no_grad()
def predict(model, x, leads=None, bs=256):
    model.eval()
    out = []
    li = None if leads is None else torch.tensor(leads, device=DEV)
    for i in range(0, len(x), bs):
        b = x[i:i + bs].to(DEV).float()
        with amp():
            out.append(predict_record(model, b if leads is None else b[:, leads], li).float().cpu())
    return torch.cat(out).numpy()


def auroc(y, p, idx=range(len(CLASSES))):
    r = {}
    for c in idx:
        k = y[:, c] >= 0
        if 0 < y[k, c].sum() < k.sum():
            r[CLASSES[c]] = float(roc_auc_score(y[k, c], p[k, c]))
    return r


def schedule(step, total, warm):
    return step / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / (total - warm)))


def param_groups(model, lr, wd, decay):
    """Layer-wise learning rates: layers near the input change less."""
    groups = []
    depth = len(model.enc.blocks) if hasattr(model, "enc") else 0
    for n, p in model.named_parameters():
        level = depth + 1
        if n.startswith("enc.blocks."):
            level = int(n.split(".")[2]) + 1
        elif n.startswith(("enc.patch", "enc.time")):
            level = 0
        scale = decay ** (depth + 1 - level) if depth else 1.0
        groups.append({"params": [p], "base": lr * scale, "lr": lr * scale, "weight_decay": wd if p.ndim > 1 else 0.0})
    return groups


def pretrain(a):
    x, _, meta = load(a.data)
    x = x[torch.from_numpy((meta.strat_fold <= 8).values)]      # training patients only
    model = MaskedAutoencoder(Encoder()).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.05)
    steps = len(x) // a.bs
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = []
    for ep in range(a.epochs):
        t0, tot = time.time(), 0.0
        model.train()
        perm = torch.randperm(len(x))
        for i in range(steps):
            for g in opt.param_groups:
                g["lr"] = a.lr * schedule(ep * steps + i + 1, a.epochs * steps, 3 * steps)
            s = int(torch.randint(0, 201, ()))
            b = x[perm[i * a.bs:(i + 1) * a.bs]][..., s:s + 800].to(DEV).float()
            b = b * (1 + 0.15 * torch.randn(len(b), 1, 1, device=DEV))
            with amp():
                loss = model(b)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tot += loss.item()
        log.append({"epoch": ep, "loss": tot / steps, "sec": time.time() - t0})
        print(json.dumps(log[-1]), flush=True)
        torch.save({"enc": model.enc.state_dict(), "mae": model.state_dict()}, out / "last.pt")
        (out / "log.json").write_text(json.dumps(log))


def fit(a):
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    x, y, meta = load(a.data)
    fold = meta.strat_fold.values
    tr = np.where(fold <= 8)[0]
    if a.fraction < 1:      # keep whole patients, so the small set is realistic
        pts = np.random.permutation(meta.patient_id.values[tr])
        pts = pd.unique(pts)
        tr = tr[np.isin(meta.patient_id.values[tr], pts[: int(len(pts) * a.fraction)])]
    va = np.where(fold == 9)[0]
    model = build(a.model).to(DEV)
    if a.init:
        model.enc.load_state_dict(torch.load(a.init, map_location=DEV)["enc"])
    ema = copy.deepcopy(model)
    opt = torch.optim.AdamW(param_groups(model, a.lr, a.wd, a.decay if a.init else 1.0), betas=(0.9, 0.999))
    steps = max(len(tr) // a.bs, 1)
    total = a.epochs * steps
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    best, log, n = 0.0, [], 0
    val_every = max(1, a.epochs // a.evals)
    for ep in range(a.epochs):
        t0, tot = time.time(), 0.0
        model.train()
        perm = np.random.permutation(tr)
        for i in range(steps):
            n += 1
            for g in opt.param_groups:
                g["lr"] = g["base"] * schedule(n, total, max(total // 10, 1))
            idx = torch.from_numpy(perm[i * a.bs:(i + 1) * a.bs])
            b, t, leads = augment(x[idx]), y[idx].to(DEV), None
            if a.lead_drop and torch.rand(()) < a.lead_drop:     # practise with missing leads
                k = int(torch.randint(1, 8, ()))
                leads = torch.randperm(8)[:k].sort().values if torch.rand(()) < 0.7 else torch.tensor([0])
                b, leads = b[:, leads], leads.to(DEV)
            with amp():
                logits = model(b, leads)
            loss = masked_bce(logits, t)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tot += loss.item()
            d = min(0.998, (1 + n) / (10 + n))
            with torch.no_grad():
                for e, p in zip(ema.state_dict().values(), model.state_dict().values()):
                    e.lerp_(p, 1 - d) if e.dtype.is_floating_point else e.copy_(p)
        row = {"epoch": ep, "loss": tot / steps, "sec": time.time() - t0}
        if (ep + 1) % val_every == 0 or ep == a.epochs - 1:
            r = auroc(y[va].numpy(), predict(ema, x[va]))
            row["val_super"] = float(np.mean([r[c] for c in CLASSES[:5]]))
            row["val_all"] = float(np.mean(list(r.values())))
            if row["val_all"] > best:       # the validation fold picks the checkpoint, never the test fold
                best = row["val_all"]
                torch.save({"model": a.model, "state": ema.state_dict(), "args": vars(a), "val": row}, out / "best.pt")
        log.append(row)
        print(json.dumps(row), flush=True)
        (out / "log.json").write_text(json.dumps(log))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["pretrain", "fit"])
    a.add_argument("--data", default="data"); a.add_argument("--out", required=True)
    a.add_argument("--model", default="vit"); a.add_argument("--init")
    a.add_argument("--epochs", type=int, default=20); a.add_argument("--bs", type=int, default=64)
    a.add_argument("--lr", type=float, default=1e-3); a.add_argument("--wd", type=float, default=0.05)
    a.add_argument("--decay", type=float, default=0.75); a.add_argument("--fraction", type=float, default=1.0)
    a.add_argument("--lead-drop", type=float, default=0.0); a.add_argument("--seed", type=int, default=0)
    a.add_argument("--evals", type=int, default=15, help="how often to look at the validation fold")
    a.add_argument("--threads", type=int, default=0)
    a = a.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    {"pretrain": pretrain, "fit": fit}[a.mode](a)

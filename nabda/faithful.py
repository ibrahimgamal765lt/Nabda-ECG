"""Is the explanation map honest? Take away the most highlighted 10% of the tokens and
see if the score falls more than when we take away a random 10%.

The tokens are removed, not replaced by a flat line. A flat line is itself abnormal
(it looks like a pause in the heartbeat) and pushed some scores up in a first try.

    python -m nabda.faithful --ckpt runs/vit_mae/best.pt --data data --out results
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .labels import CLASSES
from .models import MAX_T, build, normalize


def token_scores(model, x, keep=None):
    """One 8-second window -> a score per token, using only the tokens in `keep`."""
    h = model.enc.tokens(normalize(x), torch.arange(8))
    when = torch.arange(MAX_T).repeat(8).float().expand(len(x), -1)
    if keep is not None:
        h = h.gather(1, keep[..., None].expand(-1, -1, h.shape[-1])); when = when.gather(1, keep)
    dt = (when[:, :, None] - when[:, None]).abs()[:, None]
    for b in model.enc.blocks:
        h = b(h, dt)
    return model.head(model.enc.norm(h))


@torch.no_grad()
def main(a):
    ck = torch.load(a.ckpt, map_location="cpu")
    model = build(ck["model"]).eval(); model.load_state_dict(ck["state"])
    data = Path(a.data)
    keep = pd.read_csv(data / "ptbxl_meta.csv").strat_fold.values == 10
    x, y = np.load(data / "ptbxl_x.npy")[keep], np.load(data / "ptbxl_y.npy")[keep]
    g, res = torch.Generator().manual_seed(0), {}
    for c, name in enumerate(CLASSES):
        if name == "NORM":
            continue
        b = torch.from_numpy(x[y[:, c] == 1][: a.n, :, 100:900]).float()
        m = token_scores(model, b)[..., c]
        n = m.shape[1]
        drop = {}
        for how, rank in (("highlighted", m), ("random", torch.rand(m.shape, generator=g))):
            keep = rank.argsort(1)[:, : n - n // 10]        # drop the top 10%
            drop[how] = round(float((m.mean(1) - token_scores(model, b, keep)[..., c].mean(1)).mean()), 3)
            if how == "highlighted":        # the part that is only "removing the biggest numbers from an average"
                drop["arithmetic only"] = round(float((m.mean(1) - m.gather(1, keep).mean(1)).mean()), 3)
        res[name] = drop
        print(name, drop, flush=True)
    Path(a.out, "faithfulness.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--ckpt", required=True); a.add_argument("--data", default="data")
    a.add_argument("--out", default="results"); a.add_argument("--n", type=int, default=150)
    main(a.parse_args())

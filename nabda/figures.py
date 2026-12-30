"""Draw the README figures.   python -m nabda.figures --results results"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {"cnn": "#257de0", "scratch": "#f47230", "mae": "#00b894"}
LABEL = {"cnn": "CNN", "scratch": "Transformer, no pre-training", "mae": "Transformer, pre-trained"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": SOFT,
                     "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT})


def main(out):
    R = json.loads((out / "results.json").read_text())

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    names = ["1% of patients", "10%", "100%"]
    for m in COLOR:
        v = [R["few_labels"][f][m] for f in ("0.01", "0.1", "1.0")]
        ax.plot(names, v, color=COLOR[m], lw=2, marker="o", ms=8, label=LABEL[m])
        ax.annotate(f"{v[0]:.3f}", (0, v[0]), xytext=(-8, {"mae": 6, "cnn": -6}.get(m, 0)), textcoords="offset points", ha="right", va="center")
    ax.set_xlim(-.35, 2.15); ax.set_ylabel("Mean AUROC on test patients"); ax.set_xlabel("Labelled training patients used")
    ax.grid(axis="y", color=GRID); ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(out / "few_labels.png", dpi=160); plt.close(fig)

    ext, d = R["external_positives"], R["deploy"]
    order = sorted(ext, key=lambda c: -R["external"][d][c])
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for i, c in enumerate(order):
        a, b = R["ptbxl"][d]["per_class"][c], R["external"][d][c]
        ax.plot([a, b], [i, i], color="#bbbbbb", lw=2, zorder=1)
        ax.scatter(a, i, s=70, color="#257de0", zorder=2, label="Training hospital (test patients)" if i == 0 else None)
        ax.scatter(b, i, s=70, color="#f47230", zorder=2, label="Second hospital (never trained on)" if i == 0 else None)
    ax.set_yticks(range(len(order)), [f"{c} (n={ext[c]:,})" for c in order]); ax.invert_yaxis()
    ax.set_xlabel("AUROC"); ax.grid(axis="x", color=GRID); ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.45, 1), ncol=2)
    fig.tight_layout(); fig.savefig(out / "second_hospital.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--results", default="results")
    main(Path(a.parse_args().results))

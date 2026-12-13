"""Summarize paired ranks across versions of the same scene, without model downloads."""

import argparse
import csv
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from scipy.stats import rankdata

from .evaluate import METRICS, SCORES, sources

ORDER = ("Original", "Contrast ×1.35", "Auto levels", "Unsharp mask")


def read_scores(path):
    groups = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            scene, method = row["scene"], row["variant"]
            group = groups.setdefault(scene, {})
            if method not in ORDER or method in group:
                raise ValueError(f"Unexpected or duplicate variant for {scene}")
            group[method] = [float(row[name]) for name in METRICS]
    expected = [s["scene"] for s in sources()]
    if set(groups) != set(expected) or any(len(g) != len(ORDER) for g in groups.values()):
        raise ValueError("Incomplete scene or variant set")
    data = np.array([[groups[s][m] for m in ORDER] for s in expected])
    if not np.isfinite(data).all():
        raise ValueError("Non-finite metric value")
    return data


def summarize(data):
    """Return mean Spearman rho, top-set equality rate, and per-scene best masks."""
    oriented = data * np.array([-1 if name == "NIQE" else 1 for name in METRICS])
    ranks = rankdata(oriented, axis=1, method="average")
    if np.any(np.ptp(ranks, axis=1) == 0):
        raise ValueError("Spearman correlation is undefined for constant rankings")
    correlations = [np.corrcoef(r, rowvar=False) for r in ranks]
    best = ranks == ranks.max(axis=1, keepdims=True)
    same = (best[:, :, :, None] == best[:, :, None, :]).all(axis=1)
    return np.mean(correlations, axis=0), same.mean(axis=0), best


def plot(rho, matching, count, output):
    fig = Figure(figsize=(9, 4.7), layout="constrained")
    axes = fig.subplots(1, 2)
    for ax, title, grid, palette, low in [
        (axes[0], "Mean within-scene Spearman ρ", rho, "RdBu", -1),
        (axes[1], "Identical top-ranked sets", matching, "BuGn", 0),
    ]:
        ax.imshow(grid, cmap=palette, vmin=low, vmax=1)
        ax.set_title(title, fontsize=12, weight="bold", pad=14, color="#173447")
        ax.set_xticks(range(len(METRICS)), METRICS, rotation=26, ha="right")
        ax.set_yticks(range(len(METRICS)), METRICS)
        ax.tick_params(length=0, labelsize=9)
        ax.spines[:].set_visible(False)
        for (i, j), value in np.ndenumerate(grid):
            text = f"{value:.2f}" if low < 0 else f"{round(value * count)}/{count}"
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=10,
                color="white" if abs(value) >= 0.62 else "#173447",
            )
    fig.savefig(output, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=SCORES)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    values = read_scores(args.scores)
    rho, matching, best = summarize(values)
    print("Metrics", METRICS)
    print("Mean within-scene Spearman rho\n", rho.round(3))
    print("Top-set matches\n", np.rint(matching * len(values)).astype(int))
    print("Tied top sets", int((best.sum(axis=1) > 1).sum()))
    print("All five agree", int((best == best[:, :, :1]).all(axis=(1, 2)).sum()))
    for method, wins in zip(ORDER, best.sum(axis=0)):
        print(method, wins)
    if args.plot:
        plot(rho, matching, len(values), args.plot)


if __name__ == "__main__":
    main()

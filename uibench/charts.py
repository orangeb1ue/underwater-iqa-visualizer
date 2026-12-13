"""Plots operating only on the scores in the current comparison."""

import numpy as np
from matplotlib.figure import Figure

COLORS = ("#60758b", "#007e80", "#cd6435", "#6356ae", "#b9436a", "#3774b4")


def relative_scores(metrics, scores):
    values = np.array(list(scores.values()), dtype=float)
    span = np.ptp(values, axis=0)
    normalized = np.divide(
        values - values.min(axis=0), span, out=np.full_like(values, 0.5), where=span != 0
    )
    if "NIQE" in metrics:
        i = metrics.index("NIQE")
        normalized[:, i] = 1 - normalized[:, i]
    return normalized


def draw_radar(figure: Figure, metrics, scores):
    figure.clear()
    if len(metrics) < 3 or not scores:
        return
    ax = figure.add_subplot(polar=True)
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles, metrics)
    ax.tick_params(axis="x", pad=15)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1], ["0.25", "0.50", "0.75", "1"])
    ax.tick_params(axis="y", labelsize=8, colors="#6b8193")
    ax.grid(color="#d6e2e7")
    ax.spines["polar"].set_color("#b1c5cd")
    for i, (name, values) in enumerate(zip(scores, relative_scores(metrics, scores))):
        color = COLORS[i % len(COLORS)]
        x, y = np.r_[angles, angles[0]], np.r_[values, values[0]]
        ax.plot(x, y, "o-", lw=1.7, ms=4, color=color, label=name[:24])
        ax.fill(x, y, color=color, alpha=0.06)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, fontsize=9, frameon=False)
    figure.subplots_adjust(bottom=0.23, top=0.88)


def draw_bars(figure: Figure, metrics, scores):
    figure.clear()
    if not scores:
        return
    columns = 2 if len(metrics) == 2 else 3
    rows = (len(metrics) + columns - 1) // columns
    for i, metric in enumerate(metrics):
        ax = figure.add_subplot(rows, columns, i + 1)
        values = [row[i] for row in scores.values()]
        colors = [COLORS[j % len(COLORS)] for j in range(len(scores))]
        bars = ax.bar(range(len(scores)), values, color=colors, width=0.62)
        ax.set_title(
            metric + (" ↓" if metric == "NIQE" else " ↑"),
            loc="left",
            color="#17364b",
            fontsize=12,
            weight="bold",
            pad=14,
        )
        ax.set_xticks(
            range(len(scores)), [name[:16] for name in scores], rotation=30, ha="right", fontsize=8
        )
        ax.tick_params(colors="#526779", length=0, pad=6)
        ax.yaxis.grid(color="#e3eaef")
        ax.set_axisbelow(True)
        ax.axhline(0, lw=0.7, color="#9cafbb")
        ax.spines[:].set_visible(False)
        ax.margins(y=0.15)
        if len(scores) <= 5:
            ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=8, color="#17364b")

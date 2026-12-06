"""Draw the study figures from the saved run-level results and example curves."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator
import numpy as np

INK = "#192f3b"
MUTED = "#52646d"
GRID = "#dde5e6"
BLUE = "#1b658c"
TEAL = "#007c70"
RED = "#a64132"
LIGHT_RED = "#f3d5c9"
PAPER = "#ffffff"
GRID_SIZES = (0, 5, 9, 17, 33, 65, 129)
MAIN_NOISE = 0.10
MAIN_WIDTH = 2.5


def style():
    plt.rcParams.update({
        "figure.facecolor": PAPER,
        "axes.facecolor": PAPER,
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.labelcolor": INK,
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#bdc9cc",
        "axes.axisbelow": True,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "text.color": INK,
        "pdf.fonttype": 42,
    })


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def save(fig, directory, stem):
    for extension in ("pdf", "png"):
        fig.savefig(directory / f"{stem}.{extension}", dpi=220, bbox_inches=None)
    plt.close(fig)


def theme_axis(ax):
    ax.grid(axis="y", linewidth=0.7, color=GRID)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.tick_params(axis="x", length=3, color="#bdc9cc")


def distribution_chart(rows, directory):
    selected = [r for r in rows
                if float(r["noise"]) == MAIN_NOISE and float(r["width"]) == MAIN_WIDTH
                and (r["mode"] == "soft" or (r["mode"] == "none" and int(r["grid"]) == 0))]
    groups = [[r for r in selected if int(r["grid"]) == count] for count in GRID_SIZES]
    sizes = [len(group) for group in groups]
    if not sizes[0] or len(set(sizes)) != 1:
        raise ValueError(f"Main-scenario sample counts disagree: {sizes}")
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.45), layout=None)
    fig.subplots_adjust(left=.084, right=.985, top=.80, bottom=.25, wspace=.30)
    panels = [
        ("worst_curvature", "Largest curvature shortfall", "Magnitude (per dollar)", BLUE),
        ("butterfly_credit_cents", "Largest butterfly credit", "Cents per share", TEAL),
    ]
    positions = np.arange(len(GRID_SIZES))
    for ax, (metric, title, units, color) in zip(axes, panels):
        quartiles = np.array([
            np.quantile([float(r[metric]) for r in group], [.25, .5, .75])
            for group in groups
        ]).T
        lower, median, upper = quartiles
        theme_axis(ax)
        ax.plot(positions[1:], median[1:], color=color, linewidth=1.15, zorder=2)
        for i, (q1, med, q3) in enumerate(zip(lower, median, upper)):
            group_color = MUTED if i == 0 else color
            ax.vlines(i, q1, q3, color=group_color, lw=2.6, zorder=3)
            ax.hlines((q1, q3), i - .080, i + .080, color=group_color, lw=1.25, zorder=3)
            ax.scatter(i, med, facecolor=group_color, edgecolor=PAPER, linewidth=.65,
                       s=34, zorder=4)
        ax.axvline(.5, ls=(0, (2.5, 3)), color="#b8c4c7", linewidth=.75)
        ymax = max(upper) * 1.12
        if metric == "worst_curvature" and min(lower) > 0:
            ax.set_yscale("log")
            ax.set_ylim(min(lower) / 1.7, max(upper) * 1.6)
            ax.yaxis.set_major_locator(LogLocator(base=10))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            ax.yaxis.set_minor_locator(NullLocator())
            units = "Per dollar (log scale)"
        else:
            ax.set_ylim(-ymax * .025, ymax)
            ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=5, min_n_ticks=3))
        ax.set_xlim(-.35, len(GRID_SIZES) - .65)
        ax.set_xticks(positions, ["None", *map(str, GRID_SIZES[1:])])
        ax.set_title(title, loc="left", pad=13)
        ax.set_ylabel(units, labelpad=4)
        ax.set_xlabel("Training check strikes", labelpad=6)
    fig.text(.084, .025, f"Points show medians across {sizes[0]} quote samples. Bars span the middle 50%.",
             fontsize=8.3, color=MUTED)
    save(fig, directory, "grid_sensitivity")


def example_chart(rows, node_rows, directory):
    strike = np.array([float(r["strike"]) for r in rows])
    clean = np.array([float(r["truth_curvature"]) for r in rows])
    curves = {grid: np.array([float(r[f"c{grid}"]) for r in rows]) for grid in (5, 65)}
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.55), sharex=True, sharey=True)
    fig.subplots_adjust(left=.084, right=.983, top=.82, bottom=.25, wspace=.12)
    low = min(0, *(np.min(c) for c in curves.values()))
    high = max(np.max(clean), *(np.max(c) for c in curves.values()))
    margin = .07 * (high - low)
    for ax, (grid, curve), color in zip(axes, curves.items(), (BLUE, TEAL)):
        theme_axis(ax)
        ax.plot(strike, clean, color="#7c878b", ls="--", lw=1.15)
        ax.fill_between(strike, curve, 0, where=curve < 0,
                        interpolate=True, color=LIGHT_RED, lw=0, zorder=2)
        ax.axhline(0, color=RED, lw=.95, zorder=2)
        ax.plot(strike, curve, color=color, linewidth=1.55, zorder=3)
        nodes = [r for r in node_rows if int(r["grid"]) == grid]
        if len(nodes) != grid:
            raise ValueError(f"Expected {grid} grid nodes, found {len(nodes)}")
        node_x = [float(r["strike"]) for r in nodes]
        node_y = [float(r["curvature"]) for r in nodes]
        ax.scatter(node_x, node_y, s=18 if grid == 5 else 7, lw=.50 if grid == 5 else .3,
                   edgecolor=PAPER, facecolor=color, zorder=4)
        lowest = np.argmin(curve)
        position = (.42, .025) if grid == 5 else (.16, .15)
        ax.annotate(f"Minimum {curve[lowest]:.4f}", xy=(strike[lowest], curve[lowest]),
                    xytext=position, textcoords="axes fraction", fontsize=7.7, color=RED,
                    backgroundcolor=PAPER,
                    arrowprops={"arrowstyle": "-", "linewidth": .7, "color": RED},
                    zorder=5)
        spacing = (max(node_x) - min(node_x)) / (grid - 1)
        ax.set_title(rf"{grid} checks  ·  \${spacing:g} apart", loc="left", pad=12)
        ax.set_xlim(min(strike), max(strike))
        ax.set_ylim(low - margin, high + margin)
        ax.xaxis.set_major_locator(plt.MaxNLocator(5, steps=[1, 2, 5, 10]))
        ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=5))
        ax.set_xlabel("Strike ($)", labelpad=5)
    axes[0].set_ylabel("Call-price curvature (per dollar)")
    handles = [
        Line2D([0], [0], color=MUTED, marker="o", lw=1.4, markersize=4),
        Line2D([0], [0], color="#7c878b", ls="--", lw=1.15),
        Patch(facecolor=LIGHT_RED, edgecolor="none"),
    ]
    fig.legend(handles, ["Fitted curve • dots mark training checks", "True curvature",
                         "Negative curvature"], loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(.51,.014), fontsize=8, handlelength=2, columnspacing=2)
    save(fig, directory, "example_curvature")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(__file__).resolve().parent / "outputs"
    parser.add_argument("--data", type=Path, default=default)
    parser.add_argument("--out", type=Path, default=default)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    style()
    distribution_chart(read_csv(args.data / "runs.csv"), args.out)
    example_chart(read_csv(args.data / "example.csv"),
                  read_csv(args.data / "example_nodes.csv"), args.out)


if __name__ == "__main__":
    main()

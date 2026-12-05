"""Plot SELECTFIT coverage and interval width from the simulation table."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "results/selectfit/simulation_results.csv"
OUTPUT = ROOT / "figures/selectfit/coverage_width_tradeoff.png"
CORE_ERRORS = {"gaussian", "heteroscedastic", "shared_batch"}
METHODS = (
    ("independent_confirmation", "Independent confirmation", "#244C70"),
    ("pooled_naive", "Discovery and confirmation pooled", "#B36537"),
    ("hierarchical_eb", "Hierarchical empirical Bayes", "#707984"),
    ("normal_mixture_cs", "Confirmation confidence sequence", "#707984"),
    ("bonferroni_simultaneous", "Simultaneous Bonferroni", "#707984"),
)


def main() -> None:
    by_method = defaultdict(list)
    with TABLE.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["error"] in CORE_ERRORS:
                by_method[row["method"]].append(row)

    fig, ax = plt.subplots(figsize=(8.7, 4.7), dpi=180)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    fig.subplots_adjust(left=0.36, right=0.76, bottom=0.20, top=0.76)

    positions = list(range(len(METHODS) - 1, -1, -1))
    for y, (key, _, color) in zip(positions, METHODS):
        rows = by_method[key]
        if len(rows) != 27:
            raise ValueError(f"Expected 27 core settings for {key}; found {len(rows)}")
        coverages = [float(row["coverage"]) for row in rows]
        widths = [float(row["mean_width"]) for row in rows]
        low, middle, high = min(coverages), median(coverages), max(coverages)
        ax.hlines(y, low, high, color=color, linewidth=2.2)
        ax.vlines((low, high), y - 0.10, y + 0.10, color=color, linewidth=1.5)
        ax.plot(middle, y, marker="o", markersize=8, color=color, zorder=3)
        ax.annotate(
            f"{median(widths):.2f}", (1.08, y),
            xycoords=("axes fraction", "data"), ha="left", va="center",
            fontsize=10.5, color="#343A40", clip_on=False,
        )

    ax.axvline(0.95, color="#A0A7AE", linestyle="--", linewidth=1.2, zorder=0)
    ax.set_xlim(0.80, 1.005)
    ax.set_ylim(-0.55, 4.55)
    ax.set_xticks((0.80, 0.85, 0.90, 0.95, 1.00))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_yticks(positions, [label for _, label, _ in METHODS])
    ax.tick_params(axis="both", labelsize=9.5, colors="#343A40", length=0, pad=8)
    ax.set_xlabel("Coverage of the selected effect", fontsize=10.5, labelpad=12)
    ax.grid(axis="x", color="#E8EAEC", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#8D949B")

    fig.text(0.07, 0.94, "Interval coverage after selecting a protein variant",
             fontsize=14, fontweight="semibold", color="#20262C")
    fig.text(0.07, 0.865,
             "27 core simulation settings. Dots show medians; lines show the full range.",
             fontsize=10.5, color="#4D555D")
    ax.text(0.95, 4.47, "95% target", ha="right", va="bottom",
            fontsize=9.5, color="#626B73")
    ax.text(1.08, 4.47, "Median width", transform=ax.get_yaxis_transform(),
            ha="left", va="bottom", fontsize=9.5, color="#626B73")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=180, metadata={"Software": "Matplotlib"})
    plt.close(fig)


if __name__ == "__main__":
    main()

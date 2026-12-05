"""Plot the core Phase II comparison from the published summary table."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "results/phase2/development_summary.csv"
OUTPUT = ROOT / "figures/phase2/budget_curves_development.png"
BUDGETS = (5, 10, 20, 40)
SERIES = (
    ("random", "Random selection", "#707984", "^"),
    ("probe_trust", "Probe-guided selection", "#B36537", "s"),
    ("prior_rank", "Frozen ESM-2 ranking", "#244C70", "o"),
)


def main() -> None:
    with TABLE.open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    values = {
        (row["policy"], int(row["budget"])): float(row["tail_depth_mean"])
        for row in rows
        if row["cohort"] == "new_development_10"
    }

    fig, ax = plt.subplots(figsize=(8.2, 4.7), dpi=180)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    fig.subplots_adjust(left=0.10, right=0.73, bottom=0.17, top=0.78)

    for key, label, color, marker in SERIES:
        y = [values[key, budget] for budget in BUDGETS]
        ax.plot(
            BUDGETS, y, color=color, linewidth=2.2, marker=marker,
            markersize=6, markerfacecolor="white", markeredgewidth=1.8,
        )
        ax.annotate(
            f"{label}  {y[-1]:.2f}", (40, y[-1]), xytext=(10, 0),
            textcoords="offset points", color=color, fontsize=10.2,
            ha="left", va="center", clip_on=False,
        )

    ax.set_xlim(4, 41)
    ax.set_ylim(1.40, 2.34)
    ax.set_xticks(BUDGETS)
    ax.set_yticks((1.4, 1.6, 1.8, 2.0, 2.2))
    ax.grid(axis="y", color="#E4E7EA", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#8D949B")
    ax.tick_params(axis="both", labelsize=10, colors="#343A40", length=0, pad=7)
    ax.set_xlabel("Additional measured variants (probes included)", fontsize=11, labelpad=10)
    ax.set_ylabel("Mean tail depth", fontsize=11, labelpad=10)

    fig.text(
        0.10, 0.94, "Protein variant selection across measurement budgets",
        fontsize=14, fontweight="semibold", color="#20262C", ha="left",
    )
    fig.text(
        0.10, 0.865, "Phase II: ten new development proteins. Higher is better.",
        fontsize=10.5, color="#4D555D", ha="left",
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=180, metadata={"Software": "Matplotlib"})
    plt.close(fig)


if __name__ == "__main__":
    main()

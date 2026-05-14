"""
Figure 2 (paper): SRAMP vs deepSRAMP vs RNA-FM+CNN vs RiNALMo+CNN
across three conditions (IVT, WTAP-knockdown HeLa, STM2457-treated HEK293T).

Loads metrics from paper/results/aggregated_metrics.json — do not hardcode.
"""

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

REPO_ROOT = Path(__file__).resolve().parents[2]
METRICS_PATH = REPO_ROOT / "paper" / "results" / "aggregated_metrics.json"
OUT_PATH = Path(__file__).resolve().parent / "figure2.png"


def main() -> None:
    with METRICS_PATH.open() as fh:
        agg = json.load(fh)

    section = agg["figure2_benchmark"]
    conditions = section["conditions"]
    methods_data = section["methods"]
    methods = list(methods_data.keys())
    metrics = ["AUROC", "AUPRC", "F1", "Precision", "Recall"]
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    n_conditions = len(conditions)
    n_methods = len(methods)
    bar_width = 0.18
    x = np.arange(n_conditions)

    fig, axes = plt.subplots(1, 5, figsize=(20, 5), sharey=False)
    fig.suptitle("SRAMP vs deepSRAMP vs Ours",
                 fontsize=15, fontweight="bold", y=1.02)

    for ax, metric in zip(axes, metrics):
        for i, (method, color) in enumerate(zip(methods, colors)):
            offsets = x + (i - (n_methods - 1) / 2) * bar_width
            ax.bar(offsets, methods_data[method][metric], width=bar_width,
                   color=color, label=method, zorder=3)

        ax.set_title(metric, fontsize=12, fontweight="bold", pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels(conditions, fontsize=11)
        ax.set_ylim(0, 1.12)
        ax.set_yticks(np.arange(0, 1.1, 0.2))
        ax.yaxis.set_tick_params(labelsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles = [mpatches.Patch(color=c, label=m) for c, m in zip(colors, methods)]
    fig.legend(handles=handles, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.08), fontsize=11, frameon=False)

    plt.tight_layout()
    plt.savefig(OUT_PATH, dpi=300, bbox_inches="tight")
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()

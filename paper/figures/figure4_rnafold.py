"""
Figure 4 (paper): Effect of adding ViennaRNA structural features (4-dim:
unpaired_prob, hairpin, stem, mfe_norm) to RNA-FM+CNN, across three conditions.
context_dim 33 (without) vs 37 (with).

Loads metrics from paper/results/aggregated_metrics.json.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.lines as mlines

REPO_ROOT = Path(__file__).resolve().parents[2]
METRICS_PATH = REPO_ROOT / "paper" / "results" / "aggregated_metrics.json"
OUT_PATH = Path(__file__).resolve().parent / "figure4.png"


def main() -> None:
    with METRICS_PATH.open() as fh:
        agg = json.load(fh)

    section = agg["figure4_rnafold_ablation"]
    conditions = section["conditions"]
    without_rnafold = section["without_rnafold"]
    with_rnafold = section["with_rnafold"]
    metrics = ["AUROC", "AUPRC", "F1", "Precision", "Recall"]
    colors = ["#4C72B0", "#DD8452", "#55A868"]

    fig, axes = plt.subplots(1, 5, figsize=(18, 5), sharey=False)
    fig.suptitle("RNA-FM+CNN: Effect of Adding RNAfold Features",
                 fontsize=14, fontweight="bold", y=1.02)

    for ax, metric in zip(axes, metrics):
        for i, (cond, color) in enumerate(zip(conditions, colors)):
            y_before = without_rnafold[metric][i]
            y_after = with_rnafold[metric][i]

            ax.plot([0, 1], [y_before, y_after], color=color,
                    linewidth=2, alpha=0.85, zorder=2)
            ax.scatter(0, y_before, color=color, s=90, zorder=3)
            ax.scatter(1, y_after, color=color, s=90, zorder=3)
            ax.text(-0.08, y_before, f"{y_before:.3f}", ha="right", va="center",
                    fontsize=8.5, color=color)
            ax.text(1.08, y_after, f"{y_after:.3f}", ha="left", va="center",
                    fontsize=8.5, color=color)

        ax.set_title(metric, fontsize=12, fontweight="bold", pad=8)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Without\nRNAfold", "With\nRNAfold"], fontsize=10)
        ax.set_xlim(-0.4, 1.4)

        all_vals = without_rnafold[metric] + with_rnafold[metric]
        lo, hi = min(all_vals), max(all_vals)
        pad = (hi - lo) * 0.25
        ax.set_ylim(lo - pad, hi + pad)

        ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="x", length=0)

    handles = [mlines.Line2D([], [], color=c, marker="o", markersize=7, label=cond)
               for c, cond in zip(colors, conditions)]
    fig.legend(handles=handles, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.08), fontsize=11, frameon=False)

    plt.tight_layout()
    plt.savefig(OUT_PATH, dpi=300, bbox_inches="tight")
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()

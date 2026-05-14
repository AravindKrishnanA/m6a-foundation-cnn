"""
Figure 3 (paper): Foundation-model comparison on IVT only.
BiRNA-BERT+CNN vs RNA-FM+CNN vs RiNALMo+CNN with the CNN head fixed.

Loads metrics from paper/results/aggregated_metrics.json.
"""

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
METRICS_PATH = REPO_ROOT / "paper" / "results" / "aggregated_metrics.json"
OUT_PATH = Path(__file__).resolve().parent / "figure3.png"


def main() -> None:
    with METRICS_PATH.open() as fh:
        agg = json.load(fh)

    section = agg["figure3_foundation_ivt"]
    models_data = section["models"]
    models = list(models_data.keys())
    metrics = ["AUROC", "AUPRC", "F1", "Precision", "Recall"]
    colors = ["#4C72B0", "#DD8452", "#55A868"]

    n_metrics = len(metrics)
    n_models = len(models)
    y_positions = np.arange(n_metrics)
    offsets = np.linspace(-0.22, 0.22, n_models)

    fig, ax = plt.subplots(figsize=(9, 6))

    for model, color, offset in zip(models, colors, offsets):
        vals = [models_data[model][m] for m in metrics]
        y = y_positions + offset

        for yi, val in zip(y, vals):
            ax.hlines(yi, 0, val, colors=color, linewidth=1.8, alpha=0.7)
        ax.scatter(vals, y, color=color, s=80, zorder=3, label=model)
        for yi, val in zip(y, vals):
            ax.text(val + 0.012, yi, f"{val:.3f}", va="center",
                    fontsize=8, color=color)

    ax.set_yticks(y_positions)
    ax.set_yticklabels(metrics, fontsize=12)
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("Score", fontsize=11)
    ax.set_title("Foundation Model Comparison on IVT (CNN Head)",
                 fontsize=13, fontweight="bold", pad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.4, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=10, frameon=False, loc="lower right")

    plt.tight_layout()
    plt.savefig(OUT_PATH, dpi=300, bbox_inches="tight")
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()

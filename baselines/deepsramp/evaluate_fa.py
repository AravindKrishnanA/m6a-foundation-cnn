import pandas as pd
import numpy as np
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    PrecisionRecallDisplay
)
import matplotlib.pyplot as plt

preds = pd.read_csv("deepsramp_preds_STM2457_500.csv")
meta  = pd.read_csv("queries/STM2457_query_500_meta.csv")

# Build the same key format as grp: "{chrom}-{chromStart}"
meta["grp"] = meta["chrom"].astype(str) + "-" + meta["chromStart"].astype(str)

# All positions in meta are true m6A positives (from bedrmod)
# Positions in preds not in meta are negatives
preds["y_true"] = preds["grp"].isin(meta["grp"]).astype(int)

print(f"Total predictions : {len(preds)}")
print(f"Positives (m6A)   : {preds['y_true'].sum()}")
print(f"Negatives         : {(preds['y_true'] == 0).sum()}")
print(f"Class balance     : {preds['y_true'].mean():.3f}\n")

y_true  = preds["y_true"]
y_score = preds["pred"]
y_pred  = (y_score >= 0.5).astype(int)

# --- Core metrics ---
print("=== Classification Report ===")
print(classification_report(y_true, y_pred, digits=4))

auroc = roc_auc_score(y_true, y_score)
auprc = average_precision_score(y_true, y_score)
print(f"AUROC : {auroc:.4f}")
print(f"AUPRC : {auprc:.4f}")

# --- Per-threshold P/R ---
precision, recall, thresholds = precision_recall_curve(y_true, y_score)
idx = np.argmin(np.abs(thresholds - 0.5))
print(f"\nAt threshold=0.5:")
print(f"  Precision : {precision[idx]:.4f}")
print(f"  Recall    : {recall[idx]:.4f}")

# --- PR Curve ---
fig, ax = plt.subplots(figsize=(6, 5))
PrecisionRecallDisplay(precision=precision, recall=recall).plot(
    ax=ax, label=f"deepSRAMP STM2457 (AUPRC={auprc:.3f})"
)
ax.axhline(y=y_true.mean(), color="grey", linestyle="--",
           label=f"Random baseline ({y_true.mean():.3f})")
ax.set_title("Precision-Recall Curve — STM2457 HEK293T")
ax.legend()
plt.tight_layout()
plt.savefig("STM2457_PR_curve.png", dpi=150)
print("\nSaved PR curve to STM2457_PR_curve.png")

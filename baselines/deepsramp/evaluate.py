import pandas as pd
import numpy as np
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_recall_curve, roc_curve,
    confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import os



df = pd.read_csv("deepsramp_preds_IVT_test.csv")
print(f"Total rows: {len(df):,}")
print(f"Label distribution:\n{df['label'].value_counts()}\n")

# Drop rows with missing pred or label (can happen if BLAST found no hit)
df = df.dropna(subset=["pred", "label"])
df["label"] = df["label"].astype(int)
print(f"After dropping NaN: {len(df):,} rows")

y_true = df["label"].values
y_prob = df["pred"].values


# =============================================================================
# THRESHOLD-FREE METRICS
# =============================================================================
auroc = roc_auc_score(y_true, y_prob)
auprc = average_precision_score(y_true, y_prob)
print(f"\n{'='*40}")
print(f"AUROC:  {auroc:.4f}")
print(f"AUPRC:  {auprc:.4f}")
print(f"{'='*40}\n")


# =============================================================================
# FIND BEST THRESHOLD (maximises F1 on this test set)
# =============================================================================
precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
f1s     = 2 * precisions * recalls / (precisions + recalls + 1e-10)
best_i  = np.argmax(f1s)
best_thr = float(thresholds[best_i]) if best_i < len(thresholds) else 0.5

print(f"Best threshold (max F1): {best_thr:.4f}")

y_pred = (y_prob >= best_thr).astype(int)

tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
prec   = tp / (tp + fp + 1e-10)
rec    = tp / (tp + fn + 1e-10)
f1     = 2 * prec * rec / (prec + rec + 1e-10)
spec   = tn / (tn + fp + 1e-10)   # specificity / TNR
mcc_num = (tp * tn - fp * fn)
mcc_den = np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)) + 1e-10
mcc    = mcc_num / mcc_den

print(f"\n{'='*40}")
print(f"Threshold:   {best_thr:.4f}")
print(f"Precision:   {prec:.4f}")
print(f"Recall:      {rec:.4f}")
print(f"F1:          {f1:.4f}")
print(f"Specificity: {spec:.4f}")
print(f"MCC:         {mcc:.4f}")
print(f"\nConfusion Matrix:")
print(f"  TP: {tp:,}   FP: {fp:,}")
print(f"  FN: {fn:,}   TN: {tn:,}")
print(f"{'='*40}\n")

# Also show metrics at default 0.5 threshold for comparison
y_pred_05 = (y_prob >= 0.5).astype(int)
print("Classification report @ threshold=0.5:")
print(classification_report(y_true, y_pred_05, target_names=["neg", "m6A"]))


# =============================================================================
# PLOTS — ROC + PR CURVE
# =============================================================================
os.makedirs("queries", exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# ROC
fpr, tpr, _ = roc_curve(y_true, y_prob)
axes[0].plot(fpr, tpr, lw=2, label=f"AUROC = {auroc:.4f}")
axes[0].plot([0,1],[0,1],"k--", lw=1)
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].set_title("ROC Curve — DeepSRAMP on STM2457 Test Set")
axes[0].legend(loc="lower right")
axes[0].grid(alpha=0.3)

# PR
axes[1].plot(recalls, precisions, lw=2, label=f"AUPRC = {auprc:.4f}")
axes[1].axvline(rec, color="red",  linestyle="--", lw=1, label=f"Best thr recall={rec:.3f}")
axes[1].axhline(prec, color="blue", linestyle="--", lw=1, label=f"Best thr prec={prec:.3f}")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].set_title("Precision-Recall Curve — DeepSRAMP on STM2457 Test Set")
axes[1].legend(loc="upper right")
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("queries/IVT_deepsramp_eval_curves.png", dpi=150)
plt.close()
print("✓ Saved: queries/deepsramp_eval_curves.png")


# =============================================================================
# SAVE SUMMARY
# =============================================================================
summary = {
    "n_total": len(df),
    "n_positive": int(y_true.sum()),
    "n_negative": int((1 - y_true).sum()),
    "auroc": round(auroc, 4),
    "auprc": round(auprc, 4),
    "best_threshold": round(best_thr, 4),
    "precision": round(prec, 4),
    "recall": round(rec, 4),
    "f1": round(f1, 4),
    "specificity": round(spec, 4),
    "mcc": round(mcc, 4),
    "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
}

pd.DataFrame([summary]).to_csv("queries/deepsramp_eval_summary_IVT.csv", index=False)
print("Saved: queries/deepsramp_eval_summary.csv")
print("\nSummary:")
for k, v in summary.items():
    print(f"  {k:<20} {v}")
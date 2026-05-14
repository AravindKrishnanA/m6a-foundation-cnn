import pandas as pd
import numpy as np
import glob
import os
from sklearn.metrics import (roc_auc_score, average_precision_score,
                              accuracy_score, precision_score, recall_score,
                              f1_score, matthews_corrcoef, precision_recall_curve,
                              roc_curve)

RESULTS_DIR = "results/sramp_results"
OUT_CSV     = "benchmark_results.csv"

# ── Load and concatenate all batch result files ──────────────────────────────
batch_files = sorted(glob.glob(os.path.join(RESULTS_DIR, "batch_*_results.txt")))

if not batch_files:
    raise FileNotFoundError(f"No batch result files found in {RESULTS_DIR}")

print(f"Found {len(batch_files)} batch file(s) — loading...")

frames = []
for f in batch_files:
    try:
        chunk = pd.read_csv(
            f, sep="\t", header=None,
            names=["seq_name", "position", "score_rf",
                   "score_knn", "score_combined", "label"],
            skiprows=2
        )
        chunk["source_batch"] = os.path.basename(f)
        frames.append(chunk)
    except Exception as e:
        print(f"  WARNING: could not read {f}: {e}")

df = pd.concat(frames, ignore_index=True)

# ── Clean ────────────────────────────────────────────────────────────────────
df["position"]       = pd.to_numeric(df["position"],       errors="coerce")
df["score_combined"] = pd.to_numeric(df["score_combined"], errors="coerce")
df = df.dropna(subset=["position", "score_combined"])
df["seq_name"] = df["seq_name"].str.rstrip(":")

df["y_true"]  = (df["position"] == 101).astype(int)
df["y_score"] = df["score_combined"]

print(f"Total DRACH sites  : {len(df)}")
print(f"Positives (pos 101): {df['y_true'].sum()}")
print(f"Negatives          : {(df['y_true'] == 0).sum()}")

# ── Score-based metrics (threshold-independent) ──────────────────────────────
auroc = roc_auc_score(df["y_true"], df["y_score"])
auprc = average_precision_score(df["y_true"], df["y_score"])

# ── Find optimal threshold by maximising MCC ────────────────────────────────
thresholds = np.linspace(df["y_score"].min(), df["y_score"].max(), 500)
best_mcc, best_thresh, best_f1 = -2, 0.5, 0

for t in thresholds:
    y_pred_t = (df["y_score"] >= t).astype(int)
    mcc_t = matthews_corrcoef(df["y_true"], y_pred_t)
    if mcc_t > best_mcc:
        best_mcc    = mcc_t
        best_thresh = t
        best_f1     = f1_score(df["y_true"], y_pred_t, zero_division=0)

# ── Binary metrics at optimal threshold ──────────────────────────────────────
df["y_pred"] = (df["y_score"] >= best_thresh).astype(int)

acc   = accuracy_score(df["y_true"], df["y_pred"])
prec  = precision_score(df["y_true"], df["y_pred"], zero_division=0)
rec   = recall_score(df["y_true"], df["y_pred"], zero_division=0)
f1    = f1_score(df["y_true"], df["y_pred"], zero_division=0)
mcc   = matthews_corrcoef(df["y_true"], df["y_pred"])

print(f"\n--- SRAMP Benchmark Metrics ({len(batch_files)} batches) ---")
print(f"Optimal threshold  : {best_thresh:.4f}  (maximised MCC)")
print(f"AUROC:     {auroc:.4f}")
print(f"AUPRC:     {auprc:.4f}")
print(f"Accuracy:  {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall:    {rec:.4f}")
print(f"F1:        {f1:.4f}")
print(f"MCC:       {mcc:.4f}")

results = pd.DataFrame([{
    "model": "SRAMP", "threshold": round(best_thresh, 4),
    "AUROC": auroc, "AUPRC": auprc,
    "Accuracy": acc, "Precision": prec,
    "Recall": rec, "F1": f1, "MCC": mcc
}])
results.to_csv(OUT_CSV, index=False)
print(f"\nSaved → {OUT_CSV}")
# =============================================================================
# step2_cross_evaluate.py
# IVT-trained RiNALMo CNN evaluated on STM2457 ground truth
# Reads stm_transcript_m6a.json from step1
# =============================================================================

import pickle, glob, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
from tqdm import tqdm

# =============================================================================
# CONFIG
# =============================================================================
CHECKPOINT_PATH   = "m6a_predictor_rinalmo_cnn.pth"
IVT_CHUNK_PATTERN = "../OtherEmbeddings/rinalmo_embeddings_new/embeddings_rinalmo_per_base.pkl.chunk*"
STM_LABELS_JSON   = "stm_transcript_m6a.json"   # output of step1

OUTPUT_CSV        = "stm2457_cross_eval.csv"
OUTPUT_JSON       = "stm2457_cross_eval_results.json"

BATCH_SIZE        = 8
NUM_WORKERS       = 0
CHUNK_CACHE_SIZE  = 2
USE_AMP           = True


# =============================================================================
# CONTEXT FEATURES
# =============================================================================
_NUC_TO_IDX = {"A": 0, "U": 1, "G": 2, "C": 3, "N": 4}

def _build_context_features_fast(sequence: str) -> np.ndarray:
    L       = len(sequence)
    feats   = np.zeros((L, 33), dtype=np.float32)
    idx_arr = np.array([_NUC_TO_IDX.get(c, 4) for c in sequence], dtype=np.int32)
    arange  = np.arange(L, dtype=np.int32)
    feats[arange, arange % 3]    = 1.0
    feats[arange, 3 + idx_arr]   = 1.0
    padded       = np.empty(L + 4, dtype=np.int32)
    padded[:2]   = 4
    padded[2:-2] = idx_arr
    padded[-2:]  = 4
    for offset in range(5):
        feats[arange, 8 + offset * 5 + padded[offset: offset + L]] = 1.0
    return feats


# =============================================================================
# DATASET — IVT embeddings + STM labels injected
# =============================================================================
class CrossEvalDataset(Dataset):

    def __init__(self, chunk_pattern=None, transcript_ids=None,
                 stm_labels: dict = None,
                 cache_size=CHUNK_CACHE_SIZE, _shared_index=None):
        self.cache_size   = cache_size
        self.stm_labels   = {tx: set(positions) for tx, positions in (stm_labels or {}).items()}
        self._cache       = {}
        self._cache_order = []

        if _shared_index is not None:
            self.tx_to_chunk, self.tx_stats = _shared_index
        else:
            self.tx_to_chunk = {}
            self.tx_stats    = {}
            self._build_index(chunk_pattern)

        if transcript_ids is not None:
            self.transcript_ids = [t for t in transcript_ids if t in self.tx_to_chunk]
        else:
            self.transcript_ids = list(self.tx_to_chunk.keys())

    def _build_index(self, chunk_pattern):
        chunk_files = sorted(glob.glob(chunk_pattern))
        if not chunk_files:
            raise FileNotFoundError(f"No chunks: {chunk_pattern}")
        print(f"Indexing {len(chunk_files)} chunk file(s)…")
        for chunk_file in tqdm(chunk_files, desc="  Indexing"):
            with open(chunk_file, "rb") as fh:
                chunk_data = pickle.load(fh)
            for tx_id, data in chunk_data.items():
                self.tx_to_chunk[tx_id] = chunk_file
                seq    = data["sequence"]
                vmask  = np.asarray(data["valid_mask"], dtype=np.int8)
                mask_A = np.array(
                    [seq[i] == "A" and vmask[i] == 1 for i in range(len(seq))],
                    dtype=bool,
                )
                # Stats use STM labels if available, else IVT labels
                if tx_id in self.stm_labels:
                    stm_pos = self.stm_labels[tx_id]
                    m6a = int(sum(1 for i in range(len(seq))
                                  if mask_A[i] and i in stm_pos))
                else:
                    labels = np.asarray(data["labels_m6a"], dtype=np.int8)
                    m6a    = int(labels[mask_A].sum()) if mask_A.any() else 0
                self.tx_stats[tx_id] = {
                    "m6a_count": m6a,
                    "neg_count": int(mask_A.sum()) - m6a,
                }
            del chunk_data
        print(f"  Indexed {len(self.tx_to_chunk):,} transcripts")

    def _get_from_chunk(self, tx_id):
        chunk_file = self.tx_to_chunk[tx_id]
        if chunk_file not in self._cache:
            if len(self._cache) >= self.cache_size:
                evict = self._cache_order.pop(0)
                del self._cache[evict]
            with open(chunk_file, "rb") as fh:
                self._cache[chunk_file] = pickle.load(fh)
            self._cache_order.append(chunk_file)
        else:
            self._cache_order.remove(chunk_file)
            self._cache_order.append(chunk_file)
        return self._cache[chunk_file][tx_id]

    def __len__(self):
        return len(self.transcript_ids)

    def __getitem__(self, idx):
        tx_id = self.transcript_ids[idx]
        data  = self._get_from_chunk(tx_id)

        sequence   = data["sequence"]
        embeddings = data["embeddings"]
        vmask      = np.asarray(data["valid_mask"], dtype=np.int8)
        L          = len(sequence)

        # STM labels override IVT labels
        stm_pos = self.stm_labels.get(tx_id, set())
        labels  = np.array(
            [1.0 if i in stm_pos else 0.0 for i in range(L)],
            dtype=np.float32,
        )
        mask_A = np.array(
            [1.0 if (sequence[i] == "A" and vmask[i] == 1) else 0.0 for i in range(L)],
            dtype=np.float32,
        )
        ctx = _build_context_features_fast(sequence)

        return {
            "rinalmo_emb": torch.as_tensor(embeddings, dtype=torch.float32),
            "context":     torch.as_tensor(ctx,        dtype=torch.float32),
            "labels":      torch.as_tensor(labels,     dtype=torch.float32),
            "mask_A":      torch.as_tensor(mask_A,     dtype=torch.float32),
            "tx_id":       tx_id,
        }


# =============================================================================
# COLLATE
# =============================================================================
def collate_fn(batch):
    rinalmo_embs = [b["rinalmo_emb"] for b in batch]
    contexts     = [b["context"]     for b in batch]
    labels       = [b["labels"]      for b in batch]
    masks_A      = [b["mask_A"]      for b in batch]
    tx_ids       = [b["tx_id"]       for b in batch]
    lengths      = torch.tensor([e.shape[0] for e in rinalmo_embs])
    rinalmo_pad  = pad_sequence(rinalmo_embs, batch_first=True, padding_value=0.0)
    context_pad  = pad_sequence(contexts,     batch_first=True, padding_value=0.0)
    labels_pad   = pad_sequence(labels,       batch_first=True, padding_value=0.0)
    masks_A_pad  = pad_sequence(masks_A,      batch_first=True, padding_value=0.0)
    B, T         = rinalmo_pad.shape[:2]
    t            = torch.arange(T).unsqueeze(0).expand(B, T)
    mask_pad     = (t < lengths.unsqueeze(1)).float()
    return {
        "rinalmo_emb": rinalmo_pad, "context": context_pad,
        "labels": labels_pad,       "mask_A":  masks_A_pad,
        "mask_pad": mask_pad,       "lengths": lengths,
        "tx_ids": tx_ids,
    }


# =============================================================================
# MODEL
# =============================================================================
class RiNALMo_CNN_Predictor(nn.Module):
    def __init__(self, rinalmo_dim=1280, rinalmo_proj_dim=256,
                 context_dim=33, context_proj_dim=32,
                 hidden=64, depth=4, kernel_size=7, dropout=0.3,
                 fusion_mode="concat"):
        super().__init__()
        self.fusion_mode  = fusion_mode
        self.rinalmo_proj = nn.Sequential(
            nn.Linear(rinalmo_dim, rinalmo_proj_dim), nn.ReLU(), nn.Dropout(dropout)
        )
        self.context_proj = nn.Sequential(
            nn.Linear(context_dim, context_proj_dim), nn.ReLU(), nn.Dropout(dropout)
        )
        if fusion_mode == "concat":
            cnn_in = rinalmo_proj_dim + context_proj_dim
        elif fusion_mode == "add":
            self.rinalmo_proj = nn.Linear(rinalmo_dim, hidden)
            self.context_proj = nn.Linear(context_dim, hidden)
            cnn_in = hidden
        elif fusion_mode == "gated":
            cnn_in = rinalmo_proj_dim + context_proj_dim
            self.gate = nn.Sequential(nn.Linear(cnn_in, cnn_in), nn.Sigmoid())
        else:
            raise ValueError(f"Unknown fusion_mode: {fusion_mode}")
        layers, ch = [], cnn_in
        for _ in range(depth):
            layers += [
                nn.Conv1d(ch, hidden, kernel_size, padding="same"),
                nn.ReLU(), nn.BatchNorm1d(hidden), nn.Dropout(dropout),
            ]
            ch = hidden
        self.cnn_backbone = nn.Sequential(*layers)
        self.head         = nn.Conv1d(hidden, 1, 1)

    def forward(self, rinalmo_emb, context_features):
        r = self.rinalmo_proj(rinalmo_emb)
        c = self.context_proj(context_features)
        if self.fusion_mode == "concat":
            fused = torch.cat([r, c], dim=-1)
        elif self.fusion_mode == "add":
            fused = r + c
        elif self.fusion_mode == "gated":
            cat   = torch.cat([r, c], dim=-1)
            fused = self.gate(cat) * cat
        h = self.cnn_backbone(fused.permute(0, 2, 1).contiguous())
        return self.head(h).squeeze(1)


# =============================================================================
# LOAD CHECKPOINT
# =============================================================================
def load_checkpoint(path, device):
    ckpt   = torch.load(path, map_location=device)
    hp     = ckpt["hyperparameters"]
    thr    = ckpt.get("optimal_threshold", 0.5)
    val_ap = ckpt.get("best_val_auprc", float("nan"))
    print(f"Checkpoint:     {path}")
    print(f"Epochs trained: {hp['epochs']}  |  Best val AUPRC (IVT): {val_ap:.4f}")
    print(f"Optimal thr:    {thr:.4f}  |  Fusion: {hp['fusion_mode']}")
    model = RiNALMo_CNN_Predictor(
        rinalmo_dim=hp["rinalmo_dim"],        rinalmo_proj_dim=hp["rinalmo_proj_dim"],
        context_dim=hp["context_dim"],        context_proj_dim=hp["context_proj_dim"],
        hidden=hp["hidden"],                  depth=hp["depth"],
        kernel_size=hp["kernel_size"],        dropout=hp["dropout"],
        fusion_mode=hp["fusion_mode"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, thr, hp, val_ap


# =============================================================================
# INFERENCE
# =============================================================================
@torch.no_grad()
def run_inference(model, loader, device, use_amp):
    all_tx, all_pos, all_prob, all_label = [], [], [], []
    for batch in tqdm(loader, desc="Inference"):
        rinalmo_emb = batch["rinalmo_emb"].to(device, non_blocking=True)
        context     = batch["context"].to(device,     non_blocking=True)
        labels      = batch["labels"].to(device,      non_blocking=True)
        mask_A      = batch["mask_A"].to(device,      non_blocking=True)
        mask_pad    = batch["mask_pad"].to(device,    non_blocking=True)
        tx_ids      = batch["tx_ids"]
        lengths     = batch["lengths"]
        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(rinalmo_emb, context)
        probs = torch.sigmoid(logits.float())
        mask  = (mask_A * mask_pad).bool()
        for b in range(rinalmo_emb.shape[0]):
            length    = lengths[b].item()
            m         = mask[b, :length]
            positions = torch.where(m)[0].cpu().numpy()
            p_vals    = probs[b, :length][m].cpu().numpy()
            l_vals    = labels[b, :length][m].cpu().numpy()
            for pos, prob, lbl in zip(positions, p_vals, l_vals):
                all_tx.append(tx_ids[b])
                all_pos.append(int(pos))
                all_prob.append(float(prob))
                all_label.append(float(lbl))
    return (
        np.array(all_tx),
        np.array(all_pos,   dtype=np.int32),
        np.array(all_prob,  dtype=np.float32),
        np.array(all_label, dtype=np.float32),
    )


# =============================================================================
# METRICS
# =============================================================================
def compute_metrics(y_true, y_pred, threshold):
    y_bin  = (y_pred >= threshold).astype(int)
    tp     = int(((y_bin == 1) & (y_true == 1)).sum())
    fp     = int(((y_bin == 1) & (y_true == 0)).sum())
    fn     = int(((y_bin == 0) & (y_true == 1)).sum())
    tn     = int(((y_bin == 0) & (y_true == 0)).sum())
    prec   = tp / (tp + fp + 1e-12)
    rec    = tp / (tp + fn + 1e-12)
    f1     = 2 * prec * rec / (prec + rec + 1e-12)
    unique = np.unique(y_true)
    auroc  = roc_auc_score(y_true, y_pred)            if len(unique) > 1 else float("nan")
    auprc  = average_precision_score(y_true, y_pred)  if len(unique) > 1 else float("nan")
    precs, recs, thrs = precision_recall_curve(y_true, y_pred)
    f1s  = 2 * precs * recs / (precs + recs + 1e-10)
    best = np.argmax(f1s)
    return {
        "n_sites": len(y_true),      "n_positive": int(y_true.sum()),
        "auroc":   float(auroc),     "auprc":      float(auprc),
        "precision": float(prec),    "recall":     float(rec),
        "f1":        float(f1),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "threshold_used":     float(threshold),
        "best_f1_stm":        float(f1s[best]),
        "best_threshold_stm": float(thrs[best]) if best < len(thrs) else threshold,
        "best_precision_stm": float(precs[best]),
        "best_recall_stm":    float(recs[best]),
    }


# =============================================================================
# MAIN
# =============================================================================
def main():
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = USE_AMP and device.type == "cuda"
    print(f"Device: {device}  |  AMP: {use_amp}\n")

    # 1. Load STM transcript-level labels from step1
    print("="*60 + "\nLOADING STM LABELS\n" + "="*60)
    with open(STM_LABELS_JSON) as fh:
        stm_labels_raw = json.load(fh)
    # Convert lists back to sets
    stm_labels  = {tx: set(positions) for tx, positions in stm_labels_raw.items()}
    stm_tx_ids  = list(stm_labels.keys())
    total_sites = sum(len(v) for v in stm_labels.values())
    print(f"STM transcripts:  {len(stm_tx_ids):,}")
    print(f"STM m6A sites:    {total_sites:,}")

    # 2. Load model
    print("\n" + "="*60 + "\nLOADING MODEL\n" + "="*60)
    model, opt_thr, hp, ivt_val_auprc = load_checkpoint(CHECKPOINT_PATH, device)

    # 3. Build dataset — IVT embeddings, filter to STM tx_ids, inject STM labels
    print("\n" + "="*60 + "\nBUILDING DATASET\n" + "="*60)
    base_dataset = CrossEvalDataset(
        IVT_CHUNK_PATTERN,
        stm_labels=stm_labels,
        cache_size=CHUNK_CACHE_SIZE,
    )
    stm_dataset = CrossEvalDataset(
        transcript_ids=stm_tx_ids,
        stm_labels=stm_labels,
        cache_size=CHUNK_CACHE_SIZE,
        _shared_index=(base_dataset.tx_to_chunk, base_dataset.tx_stats),
    )

    found   = len(stm_dataset.transcript_ids)
    missing = len(stm_tx_ids) - found
    print(f"STM tx in labels:       {len(stm_tx_ids):,}")
    print(f"Found in IVT chunks:    {found:,}")
    print(f"Missing:                {missing:,}")

    if found == 0:
        raise RuntimeError(
            "No STM transcript IDs matched IVT chunks.\n"
            f"  First 5 STM IDs:  {stm_tx_ids[:5]}\n"
            f"  First 5 IVT IDs:  {list(base_dataset.tx_to_chunk.keys())[:5]}\n"
            "  → May need to strip version suffix from GTF transcript_id"
        )

    loader = DataLoader(
        stm_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, collate_fn=collate_fn,
    )

    # 4. Inference
    print("\n" + "="*60 + "\nINFERENCE\n" + "="*60)
    tx_ids, positions, probs, labels = run_inference(model, loader, device, use_amp)

    # 5. Metrics
    print("\n" + "="*60 + "\nGENERALIZABILITY  IVT → STM2457\n" + "="*60)
    metrics = compute_metrics(labels, probs, threshold=opt_thr)
    print(f"  Sites evaluated:  {metrics['n_sites']:,}")
    print(f"  m6A positives:    {metrics['n_positive']:,}  "
          f"({100*metrics['n_positive']/max(metrics['n_sites'],1):.2f}%)")
    print(f"  AUROC:            {metrics['auroc']:.4f}")
    print(f"  AUPRC:            {metrics['auprc']:.4f}")
    print(f"\n  IVT threshold ({opt_thr:.4f}):")
    print(f"    Precision:      {metrics['precision']:.4f}")
    print(f"    Recall:         {metrics['recall']:.4f}")
    print(f"    F1:             {metrics['f1']:.4f}")
    print(f"    TP/FP/FN:       {metrics['tp']:,} / {metrics['fp']:,} / {metrics['fn']:,}")
    print(f"\n  Best threshold on STM ({metrics['best_threshold_stm']:.4f}):")
    print(f"    F1:             {metrics['best_f1_stm']:.4f}")
    print(f"    Precision:      {metrics['best_precision_stm']:.4f}")
    print(f"    Recall:         {metrics['best_recall_stm']:.4f}")

    # 6. Save CSV
    preds = (probs >= opt_thr).astype(np.int8)
    with open(OUTPUT_CSV, "w") as fh:
        fh.write("tx_id,position,probability,predicted_m6a,stm_label,correct\n")
        for i in range(len(tx_ids)):
            fh.write(f"{tx_ids[i]},{positions[i]},{probs[i]:.6f},"
                     f"{preds[i]},{int(labels[i])},{int(preds[i]==int(labels[i]))}\n")
    print(f"\n  {OUTPUT_CSV}  ({len(tx_ids):,} rows)")

    # 7. Save JSON
    with open(OUTPUT_JSON, "w") as fh:
        json.dump({
            "experiment":              "IVT-trained → STM2457 generalizability",
            "model":                   CHECKPOINT_PATH,
            "stm_labels_json":         STM_LABELS_JSON,
            "ivt_best_val_auprc":      float(ivt_val_auprc),
            "stm_transcripts_found":   found,
            "stm_transcripts_missing": missing,
            "generalizability_metrics": metrics,
            "hyperparameters":         hp,
        }, fh, indent=2)
    print(f"  {OUTPUT_JSON}")
    print("\n" + "="*60 + "\nDONE\n" + "="*60)


if __name__ == "__main__":
    main()
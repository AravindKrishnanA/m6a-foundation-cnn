# =============================================================================
# train_rnafm_cnn_hybrid.py
# =============================================================================
# Hybrid m6A predictor: RNA-FM embeddings + Temporal CNN
# GradientSHAP interpretability integrated after test evaluation
# =============================================================================


import pickle
import numpy as np
import glob
import json
import math
import random
from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             precision_recall_curve, roc_curve)  # ← added roc_curve


import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
import sys
import re


# =============================================================================
# HYPERPARAMETERS
# =============================================================================
SEED = 42
EPOCHS = 30
BATCH_SIZE = 32
LR = 1e-3


# CNN architecture
KERNEL_SIZE = 7
HIDDEN = 64
DEPTH = 4
DROPOUT = 0.3


# RNA-FM embedding dimension
RNAFM_DIM = 640
RNAFM_PROJ_DIM = 128


USE_RNAFOLD      = int(sys.argv[2])
CONTEXT_DIM      = 37 if USE_RNAFOLD else 33
CONTEXT_PROJ_DIM = 32


FUSION_MODE   = 'concat'
BALANCE_RATIO = 10


NUM_WORKERS        = 4
PREFETCH_FACTOR    = 2
PERSISTENT_WORKERS = True
PIN_MEMORY         = True
CUDNN_BENCHMARK    = True


# SHAP settings
RUN_SHAP          = True
SHAP_N_BG_BATCHES = 5
SHAP_N_BATCHES    = 15
SHAP_NOISE_STDEVS = 0.05
SHAP_N_SAMPLES    = 10


random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)



# =============================================================================
# LOAD RNA-FM EMBEDDINGS
# =============================================================================


def load_embeddings_from_chunks(chunk_pattern, max_chunks=None):
    print("=" * 60)
    print("LOADING RNA-FM EMBEDDINGS FROM CHUNKS")
    print("=" * 60)


    chunk_files = sorted(
        (f for f in glob.glob(chunk_pattern)
         if USE_RNAFOLD or not f.endswith("_struct")),
        key=lambda x: int(re.search(r'chunk(\d+)', x).group(1))
    )


    if max_chunks is not None:
        chunk_files = chunk_files[:max_chunks]


    if not chunk_files:
        raise FileNotFoundError(f"No chunk files found matching pattern: {chunk_pattern}")


    print(f"Found {len(chunk_files)} chunk files")
    transcript_embeddings = {}
    total_loaded = 0


    for i, chunk_file in enumerate(chunk_files, 1):
        print(f"[{i}/{len(chunk_files)}] Loading {chunk_file}...", end=" ", flush=True)
        with open(chunk_file, "rb") as f:
            chunk_data = pickle.load(f)
        num_transcripts = len(chunk_data)
        transcript_embeddings.update(chunk_data)
        total_loaded += num_transcripts
        print(f"✓ ({num_transcripts} transcripts, total: {total_loaded})")
        del chunk_data


    print(f"\n✓ Loaded embeddings for {len(transcript_embeddings):,} transcripts")
    return transcript_embeddings



# =============================================================================
# DATASET
# =============================================================================


class RNAFM_CNN_Dataset(Dataset):
    def __init__(self, transcript_embeddings, transcript_ids,
                 base_to_idx={'A': 0, 'U': 1, 'G': 2, 'C': 3, 'N': 4}):
        self.transcript_embeddings = transcript_embeddings
        self.transcript_ids        = list(transcript_ids)
        self.base_to_idx           = base_to_idx
        print(f"Dataset initialized with {len(self.transcript_ids):,} transcripts")


    def __len__(self):
        return len(self.transcript_ids)


    def __getitem__(self, idx):
        tx_id         = self.transcript_ids[idx]
        data          = self.transcript_embeddings[tx_id]
        sequence      = data['sequence']
        rnafm_emb     = data['embeddings']
        labels        = data['labels_m6a']
        valid_mask    = data['valid_mask']
        rnafold_feats = data.get('rnafold_feats') if USE_RNAFOLD else None


        L = len(sequence)
        context_features = []


        for pos in range(L):
            feat = []


            # 1. Codon position (3 dims)
            pos_onehot = [0, 0, 0]
            pos_onehot[pos % 3] = 1
            feat.extend(pos_onehot)


            # 2. Nucleotide identity (5 dims)
            nuc_onehot = [0, 0, 0, 0, 0]
            nuc_onehot[self.base_to_idx.get(sequence[pos], 4)] = 1
            feat.extend(nuc_onehot)


            # 3. 5-mer context (25 dims)
            kmer_size = 5
            half_k    = kmer_size // 2
            start     = max(0, pos - half_k)
            end       = min(L, pos + half_k + 1)
            context   = sequence[start:end]
            if len(context) < kmer_size:
                left_pad  = 'N' * (half_k - pos) if pos < half_k else ''
                right_pad = 'N' * (kmer_size - len(context) - len(left_pad))
                context   = left_pad + context + right_pad
            for ctx_nuc in context:
                ctx_onehot = [0, 0, 0, 0, 0]
                ctx_onehot[self.base_to_idx.get(ctx_nuc, 4)] = 1
                feat.extend(ctx_onehot)


            # 4. RNAfold structural features (4 dims)
            if USE_RNAFOLD:
                feat.extend(rnafold_feats[pos].tolist() if rnafold_feats is not None
                            else [0.0, 0.0, 0.0, 0.0])


            context_features.append(feat)


        context_features = np.array(context_features, dtype=np.float32)
        mask_A = np.array([1.0 if (sequence[i] == 'A' and valid_mask[i] == 1)
                           else 0.0 for i in range(L)], dtype=np.float32)


        return {
            'rnafm_emb': torch.as_tensor(rnafm_emb,          dtype=torch.float32),
            'context':   torch.as_tensor(context_features,   dtype=torch.float32),
            'labels':    torch.as_tensor(labels,              dtype=torch.float32),
            'mask_A':    torch.as_tensor(mask_A,              dtype=torch.float32),
            'tx_id':     tx_id
        }



def collate_rnafm_cnn(batch):
    rnafm_embs = [item['rnafm_emb'] for item in batch]
    contexts   = [item['context']   for item in batch]
    labels     = [item['labels']    for item in batch]
    masks_A    = [item['mask_A']    for item in batch]
    tx_ids     = [item['tx_id']     for item in batch]


    lengths     = torch.tensor([emb.shape[0] for emb in rnafm_embs])
    rnafm_pad   = pad_sequence(rnafm_embs, batch_first=True, padding_value=0.0)
    context_pad = pad_sequence(contexts,   batch_first=True, padding_value=0.0)
    labels_pad  = pad_sequence(labels,     batch_first=True, padding_value=0.0)
    masks_A_pad = pad_sequence(masks_A,    batch_first=True, padding_value=0.0)


    B, T     = rnafm_pad.shape[:2]
    t        = torch.arange(T).unsqueeze(0).expand(B, T)
    mask_pad = (t < lengths.unsqueeze(1)).float()


    return {
        'rnafm_emb': rnafm_pad, 'context': context_pad,
        'labels': labels_pad, 'mask_A': masks_A_pad,
        'mask_pad': mask_pad, 'lengths': lengths, 'tx_ids': tx_ids
    }



class BalancedTranscriptSampler:
    def __init__(self, dataset, balance_ratio=10, seed=42):
        self.dataset       = dataset
        self.balance_ratio = balance_ratio


        print("\nAnalyzing transcript-level class distribution...")
        transcript_stats = []


        for idx in tqdm(range(len(dataset)), desc="Computing stats"):
            item              = dataset[idx]
            mask_A            = item['mask_A']
            labels            = item['labels']
            valid_A_positions = (mask_A == 1).sum().item()
            if valid_A_positions == 0:
                continue
            m6a_count = ((mask_A == 1) & (labels == 1)).sum().item()
            transcript_stats.append({
                'idx': idx, 'tx_id': item['tx_id'],
                'm6a_count': m6a_count,
                'neg_count': valid_A_positions - m6a_count,
                'total_valid_A': valid_A_positions
            })


        total_m6a = sum(s['m6a_count'] for s in transcript_stats)
        total_neg = sum(s['neg_count'] for s in transcript_stats)
        print(f"Total valid adenosines: {total_m6a + total_neg:,}")
        print(f"  m6A: {total_m6a:,}  Neg: {total_neg:,}  "
              f"Ratio: {total_neg/max(total_m6a,1):.1f}:1")


        self.positive_tx_indices = [s['idx'] for s in transcript_stats if s['m6a_count'] > 0]
        self.negative_tx_indices = [s['idx'] for s in transcript_stats if s['m6a_count'] == 0]


        target_neg_count = int(total_m6a * balance_ratio)


        if target_neg_count < total_neg:
            neg_counts    = np.array([s['neg_count'] for s in transcript_stats
                                      if s['m6a_count'] == 0], dtype=np.float64)
            num_to_sample = max(1, min(
                int(len(self.negative_tx_indices) * (target_neg_count / total_neg)),
                len(self.negative_tx_indices)
            ))
            rng        = np.random.default_rng(seed)
            neg_counts = np.nan_to_num(neg_counts, nan=0.0, posinf=0.0, neginf=0.0)
            tot        = float(neg_counts.sum(dtype=np.float64))
            if (not np.isfinite(tot)) or tot <= 0.0:
                neg_probs = None
            else:
                neg_probs = neg_counts / tot
                s         = float(neg_probs.sum(dtype=np.float64))
                neg_probs = neg_probs / s if (np.isfinite(s) and s > 0.0) else None


            sampled_neg = rng.choice(
                self.negative_tx_indices,
                size=min(num_to_sample, len(self.negative_tx_indices)),
                replace=False, p=neg_probs
            ).tolist() if len(self.negative_tx_indices) > 0 else []


            self.indices = self.positive_tx_indices + sampled_neg
        else:
            self.indices = list(range(len(dataset)))


        np.random.shuffle(self.indices)
        new_m6a = sum(transcript_stats[i]['m6a_count']
                      for i in self.indices if i < len(transcript_stats))
        new_neg = sum(transcript_stats[i]['neg_count']
                      for i in self.indices if i < len(transcript_stats))
        print(f"\nBalanced — Transcripts: {len(self.indices):,}  "
              f"m6A: {new_m6a:,}  Neg: {new_neg:,}  "
              f"Ratio: {new_neg/max(new_m6a,1):.1f}:1")


    def __len__(self):   return len(self.indices)
    def __iter__(self):
        for idx in self.indices: yield idx



# =============================================================================
# MODEL
# =============================================================================


class RNAFM_CNN_Predictor(nn.Module):
    def __init__(self, rnafm_dim=640, rnafm_proj_dim=128,
                 context_dim=33, context_proj_dim=32,
                 hidden=64, depth=4, kernel_size=7, dropout=0.3,
                 fusion_mode='concat'):
        super().__init__()
        self.fusion_mode = fusion_mode


        self.rnafm_proj = nn.Sequential(
            nn.Linear(rnafm_dim, rnafm_proj_dim), nn.ReLU(), nn.Dropout(dropout))
        self.context_proj = nn.Sequential(
            nn.Linear(context_dim, context_proj_dim), nn.ReLU(), nn.Dropout(dropout))


        if fusion_mode == 'concat':
            cnn_input_ch = rnafm_proj_dim + context_proj_dim
        elif fusion_mode == 'add':
            self.rnafm_proj   = nn.Linear(rnafm_dim, hidden)
            self.context_proj = nn.Linear(context_dim, hidden)
            cnn_input_ch = hidden
        elif fusion_mode == 'gated':
            self.gate = nn.Sequential(
                nn.Linear(rnafm_proj_dim + context_proj_dim,
                          rnafm_proj_dim + context_proj_dim), nn.Sigmoid())
            cnn_input_ch = rnafm_proj_dim + context_proj_dim
        else:
            raise ValueError(f"Unknown fusion mode: {fusion_mode}")


        layers, ch = [], cnn_input_ch
        for _ in range(depth):
            layers += [nn.Conv1d(ch, hidden, kernel_size=kernel_size,
                                 stride=1, padding='same'),
                       nn.ReLU(), nn.BatchNorm1d(hidden), nn.Dropout(dropout)]
            ch = hidden
        self.cnn_backbone = nn.Sequential(*layers)
        self.head         = nn.Conv1d(hidden, 1, kernel_size=1)


    def forward(self, rnafm_emb, context_features):
        rp = self.rnafm_proj(rnafm_emb)
        cp = self.context_proj(context_features)


        if self.fusion_mode == 'concat':
            fused = torch.cat([rp, cp], dim=-1)
        elif self.fusion_mode == 'add':
            fused = rp + cp
        elif self.fusion_mode == 'gated':
            cat   = torch.cat([rp, cp], dim=-1)
            fused = self.gate(cat) * cat


        h = self.cnn_backbone(fused.permute(0, 2, 1).contiguous())
        return self.head(h).squeeze(1)



class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma


    def forward(self, inputs, targets):
        bce  = nn.functional.binary_cross_entropy_with_logits(
            inputs, targets, reduction='none')
        pt   = torch.exp(-bce)
        return self.alpha * (1 - pt) ** self.gamma * bce



# =============================================================================
# TRAINING & EVALUATION
# =============================================================================


def train_one_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    total_loss, total_samples = 0.0, 0


    for batch in tqdm(loader, desc="Training"):
        rnafm_emb = batch['rnafm_emb'].to(device, non_blocking=True)
        context   = batch['context'].to(device, non_blocking=True)
        labels    = batch['labels'].to(device, non_blocking=True)
        mask_A    = batch['mask_A'].to(device, non_blocking=True)
        mask_pad  = batch['mask_pad'].to(device, non_blocking=True)


        logits = model(rnafm_emb, context)
        mask   = mask_A * mask_pad
        loss   = (loss_fn(logits, labels) * mask).sum() / (mask.sum() + 1e-8)


        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()


        total_loss    += loss.item() * mask.sum().item()
        total_samples += mask.sum().item()


    return total_loss / (total_samples + 1e-12)



@torch.no_grad()
def evaluate(model, loader, device, threshold=0.5):
    model.eval()
    all_preds, all_labels = [], []


    for batch in loader:
        rnafm_emb = batch['rnafm_emb'].to(device, non_blocking=True)
        context   = batch['context'].to(device, non_blocking=True)
        labels    = batch['labels'].to(device, non_blocking=True)
        mask_A    = batch['mask_A'].to(device, non_blocking=True)
        mask_pad  = batch['mask_pad'].to(device, non_blocking=True)
        probs     = torch.sigmoid(model(rnafm_emb, context))
        mask      = (mask_A * mask_pad).bool()
        if mask.any():
            all_preds.append(probs[mask].cpu().numpy())
            all_labels.append(labels[mask].cpu().numpy())


    if not all_preds:
        return {'n_eval': 0, 'auroc': float('nan'), 'auprc': float('nan'),
                'precision': float('nan'), 'recall': float('nan'), 'f1': float('nan')}


    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    y_bin  = (y_pred >= threshold).astype(int)


    tp = int(((y_bin == 1) & (y_true == 1)).sum())
    fp = int(((y_bin == 1) & (y_true == 0)).sum())
    fn = int(((y_bin == 0) & (y_true == 1)).sum())
    p  = tp / (tp + fp + 1e-12)
    r  = tp / (tp + fn + 1e-12)
    f1 = 2 * p * r / (p + r + 1e-12)


    return {
        'n_eval':    int(len(y_true)),
        'auroc':     float(roc_auc_score(y_true, y_pred)) if len(np.unique(y_true)) > 1 else float('nan'),
        'auprc':     float(average_precision_score(y_true, y_pred)) if len(np.unique(y_true)) > 1 else float('nan'),
        'precision': float(p), 'recall': float(r), 'f1': float(f1),
        'tp': tp, 'fp': fp, 'fn': fn,
        # ── store raw arrays so the curve plotter can use them ──────────────
        '_y_true': y_true,
        '_y_pred': y_pred,
    }



def find_best_threshold(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            rnafm_emb = batch['rnafm_emb'].to(device, non_blocking=True)
            context   = batch['context'].to(device, non_blocking=True)
            labels    = batch['labels'].to(device, non_blocking=True)
            mask_A    = batch['mask_A'].to(device, non_blocking=True)
            mask_pad  = batch['mask_pad'].to(device, non_blocking=True)
            probs     = torch.sigmoid(model(rnafm_emb, context))
            mask      = (mask_A * mask_pad).bool()
            if mask.any():
                all_preds.append(probs[mask].cpu().numpy())
                all_labels.append(labels[mask].cpu().numpy())


    if not all_preds:
        return {'best_f1': 0.0, 'best_thr': 0.5}


    y_pred            = np.concatenate(all_preds)
    y_true            = np.concatenate(all_labels)
    precs, recs, thrs = precision_recall_curve(y_true, y_pred)
    f1s               = 2 * (precs * recs) / (precs + recs + 1e-10)
    best_idx          = np.argmax(f1s)


    return {
        'best_f1':   float(f1s[best_idx]),
        'best_thr':  float(thrs[best_idx] if best_idx < len(thrs) else 0.5),
        'precision': float(precs[best_idx]),
        'recall':    float(recs[best_idx])
    }



# =============================================================================
# ★ NEW — AUROC / AUPRC CURVE PLOTS
# =============================================================================

def plot_roc_pr_curves(y_true, y_pred, run_tag, best_threshold=None):
    """
    Save a side-by-side ROC curve and Precision-Recall curve to
    `roc_pr_curves_{run_tag}.png`.

    Parameters
    ----------
    y_true         : 1-D numpy array of ground-truth binary labels
    y_pred         : 1-D numpy array of predicted probabilities
    run_tag        : str – appended to the filename ('baseline' or 'rnafold')
    best_threshold : float or None – if provided, marks the operating point
                     on both curves with a star marker
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, precision_recall_curve

    if len(np.unique(y_true)) < 2:
        print("[Curves] Only one class present — skipping curve plots.")
        return

    # ── compute curves ──────────────────────────────────────────────────────
    fpr, tpr, roc_thrs = roc_curve(y_true, y_pred)
    auroc               = roc_auc_score(y_true, y_pred)

    prec, rec, pr_thrs  = precision_recall_curve(y_true, y_pred)
    auprc               = average_precision_score(y_true, y_pred)
    baseline_prev       = y_true.mean()           # random-classifier line

    # ── locate operating point if a threshold was given ──────────────────
    op_roc, op_pr = None, None
    if best_threshold is not None:
        # ROC operating point: find the roc_thrs index closest to best_threshold
        roc_idx = int(np.argmin(np.abs(roc_thrs - best_threshold)))
        op_roc  = (fpr[roc_idx], tpr[roc_idx])

        # PR operating point: pr_thrs has one fewer element than prec/rec
        pr_idx = int(np.argmin(np.abs(pr_thrs - best_threshold)))
        op_pr  = (rec[pr_idx], prec[pr_idx])

    # ── figure ──────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    TEAL   = '#01696f'
    GREY   = '#b0b0b0'
    ORANGE = '#e07b39'

    # — ROC curve ——————————————————————————————————————————————
    ax = axes[0]
    ax.plot(fpr, tpr, color=TEAL, lw=2,
            label=f'AUROC = {auroc:.4f}')
    ax.plot([0, 1], [0, 1], '--', color=GREY, lw=1.2, label='Random')
    if op_roc is not None:
        ax.scatter(*op_roc, s=120, zorder=5, color=ORANGE, marker='*',
                   label=f'Threshold = {best_threshold:.3f}')
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_xlabel('False Positive Rate', fontsize=10)
    ax.set_ylabel('True Positive Rate',  fontsize=10)
    ax.set_title(f'ROC Curve — {run_tag}', fontsize=11)
    ax.legend(fontsize=9, loc='lower right')
    ax.spines[['top', 'right']].set_visible(False)

    # — PR curve ———————————————————————————————————————————————
    ax = axes[1]
    ax.step(rec, prec, where='post', color=TEAL, lw=2,
            label=f'AUPRC = {auprc:.4f}')
    ax.axhline(baseline_prev, ls='--', color=GREY, lw=1.2,
               label=f'Random ({baseline_prev:.3f})')
    if op_pr is not None:
        ax.scatter(*op_pr, s=120, zorder=5, color=ORANGE, marker='*',
                   label=f'Threshold = {best_threshold:.3f}')
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_xlabel('Recall',    fontsize=10)
    ax.set_ylabel('Precision', fontsize=10)
    ax.set_title(f'Precision-Recall Curve — {run_tag}', fontsize=11)
    ax.legend(fontsize=9, loc='upper right')
    ax.spines[['top', 'right']].set_visible(False)

    plt.tight_layout()
    out_path = f'roc_pr_curves_{run_tag}.png'
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  ✓ {out_path} saved")



# =============================================================================
# GRADIENTSHAP ANALYSIS
# =============================================================================


def run_shap_analysis(model, test_loader, device, run_tag,
                      n_bg_batches=SHAP_N_BG_BATCHES,
                      n_analyze_batches=SHAP_N_BATCHES):
    """
    Compute per-feature-group GradientSHAP attributions at m6A and
    negative-A positions on the test set.


    Context vector feature groups
    ───────────────────────────────────────────────────────────
    dims  0– 2  (3)   codon position one-hot
    dims  3– 7  (5)   nucleotide identity one-hot
    dims  8–32  (25)  5-mer k-mer one-hot
    dims 33–36  (4)   RNAfold structural features  [USE_RNAFOLD only]


    RNA-FM embedding branch is attributed separately over all 640 dims.
    ───────────────────────────────────────────────────────────
    Outputs: shap_results_{run_tag}.json
             shap_feature_importance_{run_tag}.png
    """
    try:
        from captum.attr import GradientShap
    except ImportError:
        print("\n[SHAP] captum not installed — skipping.")
        print("       Run: pip install captum")
        return None


    print("\n" + "=" * 60)
    print("GRADIENTSHAP ANALYSIS")
    print("=" * 60)
    model.eval()


    # ------------------------------------------------------------------
    # Step 1: collect background batches (zero-noise anchor)
    # ------------------------------------------------------------------
    print(f"\n[1/3] Collecting {n_bg_batches} background batches...")
    bg_rnafm, bg_ctx = None, None


    for i, batch in enumerate(test_loader):
        if i >= n_bg_batches:
            break
        if bg_rnafm is None:
            bg_rnafm = batch['rnafm_emb'].to(device)
            bg_ctx   = batch['context'].to(device)


    # ------------------------------------------------------------------
    # Step 2: compute attributions
    # ------------------------------------------------------------------
    def forward_fn(rnafm, ctx):
        return torch.sigmoid(model(rnafm, ctx))


    gs = GradientShap(forward_fn)


    rnafm_attrs_m6a, ctx_attrs_m6a = [], []
    rnafm_attrs_neg, ctx_attrs_neg = [], []


    print(f"[2/3] Attributing {n_analyze_batches} batches...")
    for i, batch in enumerate(tqdm(test_loader, desc="GradientSHAP",
                                   total=n_analyze_batches)):
        if i >= n_analyze_batches:
            break


        rnafm    = batch['rnafm_emb'].to(device)
        ctx      = batch['context'].to(device)
        labels   = batch['labels'].to(device)
        mask_A   = batch['mask_A'].to(device)
        mask_pad = batch['mask_pad'].to(device)


        # Align background length to current batch's sequence length T
        T    = rnafm.shape[1]
        T_bg = bg_rnafm.shape[1]


        if T_bg >= T:
            base_r = bg_rnafm[:, :T, :].expand(rnafm.shape[0], -1, -1)
            base_c = bg_ctx[:, :T, :].expand(ctx.shape[0], -1, -1)
        else:
            pad    = T - T_bg
            base_r = torch.cat([bg_rnafm.expand(rnafm.shape[0], -1, -1),
                                 torch.zeros(rnafm.shape[0], pad, rnafm.shape[2], device=device)], dim=1)
            base_c = torch.cat([bg_ctx.expand(ctx.shape[0], -1, -1),
                                 torch.zeros(ctx.shape[0], pad, ctx.shape[2], device=device)], dim=1)


        attr_r, attr_c = gs.attribute(
            inputs=(rnafm, ctx),
            baselines=(base_r, base_c),
            n_samples=SHAP_N_SAMPLES,
            stdevs=SHAP_NOISE_STDEVS,
        )
        # attr_r: [B, T, 640]  |  attr_c: [B, T, 33 or 37]


        mask_m6a   = ((mask_A == 1) & (labels == 1) & (mask_pad == 1))
        mask_neg_A = ((mask_A == 1) & (labels == 0) & (mask_pad == 1))


        if mask_m6a.any():
            rnafm_attrs_m6a.append(attr_r[mask_m6a].detach().cpu().numpy())
            ctx_attrs_m6a.append(attr_c[mask_m6a].detach().cpu().numpy())


        if mask_neg_A.any():
            neg_idx  = mask_neg_A.nonzero(as_tuple=False)
            n_m6a    = mask_m6a.sum().item()
            sample_n = min(len(neg_idx), max(n_m6a * 3, 1))
            perm     = torch.randperm(len(neg_idx))[:sample_n]
            sub_mask = torch.zeros_like(mask_neg_A)
            for r in neg_idx[perm]:
                sub_mask[r[0], r[1]] = True
            rnafm_attrs_neg.append(attr_r[sub_mask].detach().cpu().numpy())
            ctx_attrs_neg.append(attr_c[sub_mask].detach().cpu().numpy())


    if not rnafm_attrs_m6a:
        print("[SHAP] No m6A positions found — skipping.")
        return None


    # ------------------------------------------------------------------
    # Step 3: aggregate per feature group
    # ------------------------------------------------------------------
    print("[3/3] Aggregating results...")


    def mean_abs(arrays):
        return float(np.abs(np.concatenate(arrays, axis=0)).mean())


    def mean_abs_slice(arrays, s, e):
        return mean_abs([a[:, s:e] for a in arrays])


    def mean_abs_slice_neg(arrays, s, e):
        return mean_abs([a[:, s:e] for a in arrays]) if arrays else float('nan')


    ctx_groups = {
        'codon_pos':     (0,  3),
        'nucleotide_id': (3,  8),
        'kmer_context':  (8, 33),
    }
    if USE_RNAFOLD:
        ctx_groups['rnafold_struct'] = (33, 37)


    group_m6a, group_neg = {}, {}
    for name, (s, e) in ctx_groups.items():
        group_m6a[name] = mean_abs_slice(ctx_attrs_m6a, s, e)
        group_neg[name] = mean_abs_slice_neg(ctx_attrs_neg, s, e)


    group_m6a['rnafm_embedding'] = mean_abs(rnafm_attrs_m6a)
    group_neg['rnafm_embedding'] = mean_abs(rnafm_attrs_neg) if rnafm_attrs_neg else float('nan')


    print(f"\n  {'Feature Group':<22}  {'m6A':>10}  {'neg-A':>10}  {'m6A/neg':>10}")
    print("  " + "-" * 58)
    for name in list(ctx_groups.keys()) + ['rnafm_embedding']:
        m = group_m6a[name]
        n = group_neg[name]
        r = m / n if (not math.isnan(n) and n > 0) else float('nan')
        print(f"  {name:<22}  {m:>10.6f}  {n:>10.6f}  {r:>10.4f}")


    # Save JSON
    shap_out = {
        'run_tag': run_tag, 'use_rnafold': bool(USE_RNAFOLD),
        'n_bg_batches': n_bg_batches, 'n_analyze_batches': n_analyze_batches,
        'feature_groups': {
            k: {'m6a_mean_abs_attr': group_m6a[k], 'neg_mean_abs_attr': group_neg[k]}
            for k in group_m6a
        }
    }
    with open(f'shap_results_{run_tag}.json', 'w') as f:
        json.dump(shap_out, f, indent=2)
    print(f"\n  ✓ shap_results_{run_tag}.json saved")


    # Bar chart
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt


        names  = list(group_m6a.keys())
        m6a_v  = [group_m6a[n] for n in names]
        neg_v  = [group_neg[n]  for n in names]
        x      = np.arange(len(names))
        w      = 0.35


        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(x - w/2, m6a_v, w, label='m6A sites',     color='#01696f', alpha=0.85)
        ax.bar(x + w/2, neg_v, w, label='Negative-A',    color='#b0b0b0', alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=25, ha='right', fontsize=9)
        ax.set_ylabel('Mean |GradientSHAP|', fontsize=10)
        ax.set_title(f'Feature group importance — {run_tag} model', fontsize=11)
        ax.legend()
        ax.spines[['top', 'right']].set_visible(False)
        plt.tight_layout()
        plt.savefig(f'shap_feature_importance_{run_tag}.png', dpi=150)
        plt.close()
        print(f"  ✓ shap_feature_importance_{run_tag}.png saved")
    except Exception as e:
        print(f"  [chart] {e}")


    return shap_out



def _seed_worker(worker_id):
    np.random.seed((SEED + worker_id) % (2**32))
    random.seed((SEED + worker_id) % (2**32))



# =============================================================================
# MAIN
# =============================================================================


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}  |  USE_RNAFOLD: {USE_RNAFOLD}  |  CONTEXT_DIM: {CONTEXT_DIM}")


    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = CUDNN_BENCHMARK


    base_path     = (f"/users/aiyer51/scratch/{sys.argv[1]}_bedrmod_processed"
                     f"/embeddings_rnafm_per_base.pkl")
    chunk_pattern = (f"{base_path}.chunk*_struct" if USE_RNAFOLD
                     else f"{base_path}.chunk[0-9]*")


    transcript_embeddings = load_embeddings_from_chunks(chunk_pattern)


    SUBSAMPLE_FRACTION = 0.5
    if SUBSAMPLE_FRACTION < 1.0:
        all_tx_ids = list(transcript_embeddings.keys())
        random.seed(SEED)
        random.shuffle(all_tx_ids)
        keep_n = int(len(all_tx_ids) * SUBSAMPLE_FRACTION)
        keep_ids = set(all_tx_ids[:keep_n])
        transcript_embeddings = {k: v for k, v in transcript_embeddings.items()
                                  if k in keep_ids}
        print(f"\nSubsampled: keeping {keep_n:,} / {len(all_tx_ids):,} transcripts")


    total_m6a     = sum(d['labels_m6a'].sum() for d in transcript_embeddings.values())
    total_valid_A = sum(
        (d['valid_mask'] * (np.array(list(d['sequence'])) == 'A')).sum()
        for d in transcript_embeddings.values()
    )
    print(f"\nValid adenosines: {int(total_valid_A):,}  |  "
          f"m6A sites: {int(total_m6a):,}  |  "
          f"Ratio: {100*total_m6a/total_valid_A:.2f}%")


    print("\n" + "=" * 60 + "\nSPLITTING TRANSCRIPTS\n" + "=" * 60)
    all_tx          = list(transcript_embeddings.keys())
    train_tx, test_tx = train_test_split(all_tx, test_size=0.2, random_state=SEED)
    train_tx, val_tx  = train_test_split(train_tx, test_size=0.1, random_state=SEED)
    print(f"Train: {len(train_tx):,}  Val: {len(val_tx):,}  Test: {len(test_tx):,}")


    print("\n" + "=" * 60 + "\nCREATING DATASETS\n" + "=" * 60)
    train_dataset = RNAFM_CNN_Dataset(transcript_embeddings, train_tx)
    val_dataset   = RNAFM_CNN_Dataset(transcript_embeddings, val_tx)
    test_dataset  = RNAFM_CNN_Dataset(transcript_embeddings, test_tx)
    train_sampler = BalancedTranscriptSampler(train_dataset, balance_ratio=BALANCE_RATIO, seed=SEED)


    nw  = int(NUM_WORKERS)
    pers = bool(PERSISTENT_WORKERS and nw > 0)
    g   = torch.Generator(); g.manual_seed(SEED)


    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=train_sampler,
        collate_fn=collate_rnafm_cnn, num_workers=nw, pin_memory=PIN_MEMORY,
        persistent_workers=pers, prefetch_factor=PREFETCH_FACTOR if nw > 0 else None,
        worker_init_fn=_seed_worker if nw > 0 else None, generator=g)
    val_loader   = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        collate_fn=collate_rnafm_cnn, num_workers=nw, pin_memory=PIN_MEMORY,
        persistent_workers=pers, prefetch_factor=PREFETCH_FACTOR if nw > 0 else None)
    test_loader  = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
        collate_fn=collate_rnafm_cnn, num_workers=nw, pin_memory=PIN_MEMORY,
        persistent_workers=pers, prefetch_factor=PREFETCH_FACTOR if nw > 0 else None)


    print("\n" + "=" * 60 + "\nMODEL INITIALIZATION\n" + "=" * 60)
    model = RNAFM_CNN_Predictor(
        rnafm_dim=RNAFM_DIM, rnafm_proj_dim=RNAFM_PROJ_DIM,
        context_dim=CONTEXT_DIM, context_proj_dim=CONTEXT_PROJ_DIM,
        hidden=HIDDEN, depth=DEPTH, kernel_size=KERNEL_SIZE,
        dropout=DROPOUT, fusion_mode=FUSION_MODE
    ).to(device)


    total_p = sum(p.numel() for p in model.parameters())
    print(f"  RNA-FM: {RNAFM_DIM}→{RNAFM_PROJ_DIM}  Context: {CONTEXT_DIM}→{CONTEXT_PROJ_DIM}  "
          f"Fusion: {FUSION_MODE}  CNN: depth={DEPTH} hidden={HIDDEN} k={KERNEL_SIZE}")
    print(f"  Total params: {total_p:,}")


    criterion = FocalLoss(alpha=0.75, gamma=2.0)
    optimizer = optim.Adam(model.parameters(), lr=LR)


    print("\n" + "=" * 60 + "\nTRAINING\n" + "=" * 60)
    best_val_auprc = -math.inf
    best_state     = None
    best_threshold = 0.5


    for epoch in range(1, EPOCHS + 1):
        print(f"\n[Epoch {epoch}/{EPOCHS}]")
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        print(f"Train loss: {train_loss:.5f}")


        if epoch % 5 == 0 or epoch == EPOCHS:
            thr = find_best_threshold(model, val_loader, device)
            print(f"  Best thr: {thr['best_thr']:.4f}  F1: {thr['best_f1']:.4f}  "
                  f"P: {thr['precision']:.4f}  R: {thr['recall']:.4f}")
            val = evaluate(model, val_loader, device, threshold=thr['best_thr'])
            print(f"  AUROC: {val['auroc']:.4f}  AUPRC: {val['auprc']:.4f}  F1: {val['f1']:.4f}")


            if val['auprc'] > best_val_auprc:
                best_val_auprc = val['auprc']
                best_threshold = thr['best_thr']
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print(f"  ✓ New best! (AUPRC: {best_val_auprc:.4f})")


    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"\n✓ Loaded best model (AUPRC: {best_val_auprc:.4f})")


    print("\n" + "=" * 60 + "\nFINAL THRESHOLD TUNING\n" + "=" * 60)
    thr            = find_best_threshold(model, val_loader, device)
    best_threshold = thr['best_thr']
    print(f"Final threshold: {best_threshold:.4f}  F1: {thr['best_f1']:.4f}")


    print("\n" + "=" * 60 + "\nFINAL EVALUATION ON TEST SET\n" + "=" * 60)
    test_metrics = evaluate(model, test_loader, device, threshold=best_threshold)
    print(f"\n  n_eval: {test_metrics['n_eval']:,}  AUROC: {test_metrics['auroc']:.4f}  "
          f"AUPRC: {test_metrics['auprc']:.4f}")
    print(f"  P: {test_metrics['precision']:.4f}  R: {test_metrics['recall']:.4f}  "
          f"F1: {test_metrics['f1']:.4f}")
    print(f"  TP: {test_metrics['tp']:,}  FP: {test_metrics['fp']:,}  FN: {test_metrics['fn']:,}")


    # ── ★ AUROC / AUPRC CURVE PLOTS ────────────────────────────────────────
    run_tag = "rnafold" if USE_RNAFOLD else "baseline"

    print("\n" + "=" * 60 + "\nROC / PR CURVE PLOTS\n" + "=" * 60)
    plot_roc_pr_curves(
        y_true          = test_metrics.pop('_y_true'),   # pop so they aren't serialised
        y_pred          = test_metrics.pop('_y_pred'),
        run_tag         = run_tag,
        best_threshold  = best_threshold,
    )


    # -----------------------------------------------------------------------
    # GRADIENTSHAP — runs on the test_loader with the best model
    # -----------------------------------------------------------------------
    if RUN_SHAP:
        shap_results = run_shap_analysis(
            model, test_loader, device, run_tag,
            n_bg_batches=SHAP_N_BG_BATCHES,
            n_analyze_batches=SHAP_N_BATCHES
        )
    else:
        shap_results = None
        print("\n[SHAP] Skipped (RUN_SHAP=False)")


    # -----------------------------------------------------------------------
    # SAVE MODEL + RESULTS
    # -----------------------------------------------------------------------
    print("\n" + "=" * 60 + "\nSAVING\n" + "=" * 60)


    torch.save({
        'model_state_dict': model.state_dict(),
        'optimal_threshold': best_threshold,
        'best_val_auprc': best_val_auprc,
        'test_metrics': test_metrics,
        'hyperparameters': {
            'use_rnafold': USE_RNAFOLD, 'rnafm_dim': RNAFM_DIM,
            'rnafm_proj_dim': RNAFM_PROJ_DIM, 'context_dim': CONTEXT_DIM,
            'context_proj_dim': CONTEXT_PROJ_DIM, 'hidden': HIDDEN,
            'depth': DEPTH, 'kernel_size': KERNEL_SIZE, 'dropout': DROPOUT,
            'fusion_mode': FUSION_MODE, 'batch_size': BATCH_SIZE,
            'lr': LR, 'epochs': EPOCHS
        }
    }, f'm6a_predictor_rnafm_cnn_{run_tag}.pth')


    with open(f'rnafm_cnn_results_{run_tag}.json', 'w') as f:
        json.dump({
            'test_metrics': test_metrics,
            'optimal_threshold': float(best_threshold),
            'best_val_auprc': float(best_val_auprc),
            'model_type': 'RNAFM_CNN_Hybrid',
            'use_rnafold': USE_RNAFOLD,
            'fusion_mode': FUSION_MODE,
            'shap_results': shap_results,
            'hyperparameters': {
                'use_rnafold': USE_RNAFOLD, 'rnafm_dim': int(RNAFM_DIM),
                'rnafm_proj_dim': int(RNAFM_PROJ_DIM), 'context_dim': int(CONTEXT_DIM),
                'context_proj_dim': int(CONTEXT_PROJ_DIM), 'hidden': int(HIDDEN),
                'depth': int(DEPTH), 'kernel_size': int(KERNEL_SIZE),
                'dropout': float(DROPOUT), 'batch_size': int(BATCH_SIZE),
                'lr': float(LR), 'epochs': int(EPOCHS)
            }
        }, f, indent=2)


    print(f"\n✓ m6a_predictor_rnafm_cnn_{run_tag}.pth")
    print(f"✓ rnafm_cnn_results_{run_tag}.json")
    if RUN_SHAP:
        print(f"✓ shap_results_{run_tag}.json")
        print(f"✓ shap_feature_importance_{run_tag}.png")
    print(f"✓ roc_pr_curves_{run_tag}.png")
    print("\n" + "=" * 60 + "\nDONE!\n" + "=" * 60)



if __name__ == "__main__":
    main()
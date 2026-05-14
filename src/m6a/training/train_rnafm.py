# =============================================================================
# train_rnafm_cnn_hybrid.py
# =============================================================================
# Hybrid m6A predictor: RNA-FM embeddings + Temporal CNN
# Combines the embedding loading from code 1 with CNN architecture from code 2
# =============================================================================

import pickle
import numpy as np
import glob
import json
import math
import random
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, roc_auc_score, average_precision_score,
                             precision_score, recall_score, f1_score, confusion_matrix,
                             precision_recall_curve)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
import sys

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
CONTEXT_DIM = 33  # pos_in_codon(3) + nuc(5) + 5mer(25)
CONTEXT_PROJ_DIM = 32

# Training settings
FUSION_MODE = 'concat'  # 'concat', 'add', or 'gated'
BALANCE_RATIO = 10  # neg:pos ratio for training

# Performance settings
NUM_WORKERS = 4
PREFETCH_FACTOR = 2
PERSISTENT_WORKERS = True
PIN_MEMORY = True
CUDNN_BENCHMARK = True

# Set random seeds
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)


# =============================================================================
# LOAD RNA-FM EMBEDDINGS
# =============================================================================

def load_embeddings_from_chunks(chunk_pattern=f"/users/aiyer51/scratch/{sys.argv[1]}_bedrmod_processed/embeddings_rnafm_per_base.pkl.chunk*"):
    """Load embeddings from chunks without merging into single file"""
    print("="*60)
    print("LOADING RNA-FM EMBEDDINGS FROM CHUNKS")
    print("="*60)

    chunk_files = sorted(glob.glob(chunk_pattern))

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
    """Dataset that provides both RNA-FM embeddings and context features"""
    def __init__(self, transcript_embeddings, transcript_ids, 
                 base_to_idx={'A': 0, 'U': 1, 'G': 2, 'C': 3, 'N': 4}):
        self.transcript_embeddings = transcript_embeddings
        self.transcript_ids = list(transcript_ids)
        self.base_to_idx = base_to_idx

        print(f"Dataset initialized with {len(self.transcript_ids):,} transcripts")

    def __len__(self):
        return len(self.transcript_ids)

    def __getitem__(self, idx):
        tx_id = self.transcript_ids[idx]
        data = self.transcript_embeddings[tx_id]

        sequence = data['sequence']
        rnafm_embeddings = data['embeddings']  # [L, 640]
        labels = data['labels_m6a']  # [L]
        valid_mask = data['valid_mask']  # [L]

        L = len(sequence)

        # Build context features [L, 33]
        context_features = []

        for pos in range(L):
            feat = []

            # 1. Position in codon (3 dims)
            pos_in_codon = pos % 3
            pos_onehot = [0, 0, 0]
            pos_onehot[pos_in_codon] = 1
            feat.extend(pos_onehot)

            # 2. Nucleotide one-hot (5 dims)
            nuc = sequence[pos]
            nuc_onehot = [0, 0, 0, 0, 0]
            nuc_onehot[self.base_to_idx.get(nuc, 4)] = 1
            feat.extend(nuc_onehot)

            # 3. 5-mer context (25 dims)
            kmer_size = 5
            half_k = kmer_size // 2
            start = max(0, pos - half_k)
            end = min(L, pos + half_k + 1)
            context = sequence[start:end]

            # Pad if necessary
            if len(context) < kmer_size:
                left_pad = 'N' * (half_k - pos) if pos < half_k else ''
                right_pad = 'N' * (kmer_size - len(context) - len(left_pad))
                context = left_pad + context + right_pad

            for ctx_nuc in context:
                ctx_onehot = [0, 0, 0, 0, 0]
                ctx_onehot[self.base_to_idx.get(ctx_nuc, 4)] = 1
                feat.extend(ctx_onehot)

            context_features.append(feat)

        context_features = np.array(context_features, dtype=np.float32)  # [L, 33]

        # Create mask: only evaluate valid adenosines
        mask_A = np.array([1.0 if (sequence[i] == 'A' and valid_mask[i] == 1) 
                          else 0.0 for i in range(L)], dtype=np.float32)

        # return {
        #     'rnafm_emb': torch.from_numpy(rnafm_embeddings),
        #     'context': torch.from_numpy(context_features),
        #     'labels': torch.from_numpy(labels.astype(np.float32)),
        #     'mask_A': torch.from_numpy(mask_A),
        #     'tx_id': tx_id
        # }

        return {
            'rnafm_emb': torch.as_tensor(rnafm_embeddings, dtype=torch.float32),
            'context':   torch.as_tensor(context_features, dtype=torch.float32),
            'labels':    torch.as_tensor(labels, dtype=torch.float32),
            'mask_A':    torch.as_tensor(mask_A, dtype=torch.float32),
            'tx_id': tx_id
        }



def collate_rnafm_cnn(batch):
    """Collate with padding for variable-length transcripts"""
    rnafm_embs = [item['rnafm_emb'] for item in batch]
    contexts = [item['context'] for item in batch]
    labels = [item['labels'] for item in batch]
    masks_A = [item['mask_A'] for item in batch]
    tx_ids = [item['tx_id'] for item in batch]

    lengths = torch.tensor([emb.shape[0] for emb in rnafm_embs])

    # Pad sequences
    rnafm_pad = pad_sequence(rnafm_embs, batch_first=True, padding_value=0.0)
    context_pad = pad_sequence(contexts, batch_first=True, padding_value=0.0)
    labels_pad = pad_sequence(labels, batch_first=True, padding_value=0.0)
    masks_A_pad = pad_sequence(masks_A, batch_first=True, padding_value=0.0)

    B, T = rnafm_pad.shape[:2]
    t = torch.arange(T).unsqueeze(0).expand(B, T)
    mask_pad = (t < lengths.unsqueeze(1)).float()

    return {
        'rnafm_emb': rnafm_pad,
        'context': context_pad,
        'labels': labels_pad,
        'mask_A': masks_A_pad,
        'mask_pad': mask_pad,
        'lengths': lengths,
        'tx_ids': tx_ids
    }


class BalancedTranscriptSampler:
    """Sample transcripts to achieve balanced adenosine distribution"""
    def __init__(self, dataset, balance_ratio=10, seed=42):
        self.dataset = dataset
        self.balance_ratio = balance_ratio

        print("\nAnalyzing transcript-level class distribution...")
        transcript_stats = []

        for idx in tqdm(range(len(dataset)), desc="Computing stats"):
            item = dataset[idx]
            mask_A = item['mask_A']
            labels = item['labels']

            # Count valid adenosines
            valid_A_positions = (mask_A == 1).sum().item()
            if valid_A_positions == 0:
                continue

            # Count m6A sites
            m6a_count = ((mask_A == 1) & (labels == 1)).sum().item()
            neg_count = valid_A_positions - m6a_count

            transcript_stats.append({
                'idx': idx,
                'tx_id': item['tx_id'],
                'm6a_count': m6a_count,
                'neg_count': neg_count,
                'total_valid_A': valid_A_positions
            })

        # Compute total stats
        total_m6a = sum(s['m6a_count'] for s in transcript_stats)
        total_neg = sum(s['neg_count'] for s in transcript_stats)

        print(f"Total valid adenosines: {total_m6a + total_neg:,}")
        print(f"  m6A positives: {total_m6a:,}")
        print(f"  Negatives: {total_neg:,}")
        print(f"  Original ratio (neg:pos): {total_neg/max(total_m6a, 1):.1f}:1")

        # Keep all transcripts with m6A sites
        self.positive_tx_indices = [s['idx'] for s in transcript_stats if s['m6a_count'] > 0]
        self.negative_tx_indices = [s['idx'] for s in transcript_stats if s['m6a_count'] == 0]

        # Determine sampling strategy
        # We want neg:pos ratio to be balance_ratio at the adenosine level
        target_neg_count = int(total_m6a * balance_ratio)

        if target_neg_count < total_neg:
            # Downsample negative transcripts
            # Calculate how many negative transcripts we need
            neg_counts = np.array([s['neg_count'] for s in transcript_stats if s['m6a_count'] == 0], dtype=np.float64)
            
            # We want to sample transcripts that give us approximately target_neg_count negatives
            # Use weighted sampling based on number of negative sites
            num_to_sample = int(len(self.negative_tx_indices) * (target_neg_count / total_neg))
            num_to_sample = max(1, min(num_to_sample, len(self.negative_tx_indices)))
            
            print(f"  Target negative adenosines: {target_neg_count:,}")
            print(f"  Downsampling negative transcripts: {len(self.negative_tx_indices):,} -> {num_to_sample:,}")

            rng = np.random.default_rng(seed)

            if len(self.negative_tx_indices) == 0 or num_to_sample <= 0:
                sampled_neg_indices = []
            else:
                # Convert weights -> probabilities safely
                neg_counts = np.nan_to_num(neg_counts, nan=0.0, posinf=0.0, neginf=0.0)
                tot = float(neg_counts.sum(dtype=np.float64))

                if (not np.isfinite(tot)) or tot <= 0.0:
                    neg_probs = None  # uniform fallback
                else:
                    neg_probs = neg_counts / tot
                    # Renormalize in float64 to satisfy numpy's strict check
                    s = float(neg_probs.sum(dtype=np.float64))
                    if (not np.isfinite(s)) or s <= 0.0:
                        neg_probs = None
                    else:
                        neg_probs = neg_probs / s  # now sums to 1 in float64

                sampled_neg_indices = rng.choice(
                    self.negative_tx_indices,
                    size=min(num_to_sample, len(self.negative_tx_indices)),
                    replace=False,
                    p=neg_probs,  # can be None (uniform) or a valid prob vector
                ).tolist()

            self.indices = self.positive_tx_indices + sampled_neg_indices
        else:
            # Keep all transcripts
            self.indices = list(range(len(dataset)))

        np.random.shuffle(self.indices)

        # Recompute stats
        new_m6a = sum(transcript_stats[i]['m6a_count'] for i in self.indices if i < len(transcript_stats))
        new_neg = sum(transcript_stats[i]['neg_count'] for i in self.indices if i < len(transcript_stats))

        print(f"\nBalanced dataset:")
        print(f"  Transcripts: {len(self.indices):,}")
        print(f"  m6A adenosines: {new_m6a:,}")
        print(f"  Negative adenosines: {new_neg:,}")
        print(f"  New ratio (neg:pos): {new_neg/max(new_m6a, 1):.1f}:1")

    def __len__(self):
        return len(self.indices)

    def __iter__(self):
        for idx in self.indices:
            yield idx


# =============================================================================
# MODEL
# =============================================================================

class RNAFM_CNN_Predictor(nn.Module):
    """
    Combines RNA-FM per-base embeddings with temporal CNN
    for m6A site prediction
    """
    def __init__(self, 
                 rnafm_dim=640,
                 rnafm_proj_dim=128,
                 context_dim=33,
                 context_proj_dim=32,
                 hidden=64, 
                 depth=4, 
                 kernel_size=7, 
                 dropout=0.3,
                 fusion_mode='concat'):
        super().__init__()

        self.fusion_mode = fusion_mode

        # Project RNA-FM embeddings to lower dimension
        self.rnafm_proj = nn.Sequential(
            nn.Linear(rnafm_dim, rnafm_proj_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # Project context features
        self.context_proj = nn.Sequential(
            nn.Linear(context_dim, context_proj_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # Determine CNN input channels
        if fusion_mode == 'concat':
            cnn_input_ch = rnafm_proj_dim + context_proj_dim
        elif fusion_mode == 'add':
            # Match dimensions
            self.rnafm_proj = nn.Linear(rnafm_dim, hidden)
            self.context_proj = nn.Linear(context_dim, hidden)
            cnn_input_ch = hidden
        elif fusion_mode == 'gated':
            self.gate = nn.Sequential(
                nn.Linear(rnafm_proj_dim + context_proj_dim, rnafm_proj_dim + context_proj_dim),
                nn.Sigmoid()
            )
            cnn_input_ch = rnafm_proj_dim + context_proj_dim
        else:
            raise ValueError(f"Unknown fusion mode: {fusion_mode}")

        # Temporal CNN backbone
        layers = []
        ch = cnn_input_ch
        for _ in range(depth):
            layers += [
                nn.Conv1d(ch, hidden, kernel_size=kernel_size, 
                         stride=1, padding='same'),
                nn.ReLU(),
                nn.BatchNorm1d(hidden),
                nn.Dropout(dropout),
            ]
            ch = hidden

        self.cnn_backbone = nn.Sequential(*layers)

        # Prediction head
        self.head = nn.Conv1d(hidden, 1, kernel_size=1)

    def forward(self, rnafm_emb, context_features):
        """
        Args:
            rnafm_emb: [B, T, 640] - RNA-FM per-base embeddings
            context_features: [B, T, 33] - position/nucleotide/kmer features
        Returns:
            logits: [B, T] - per-position m6A predictions
        """
        # Project features
        rnafm_proj = self.rnafm_proj(rnafm_emb)  # [B, T, 128]
        context_proj = self.context_proj(context_features)  # [B, T, 32]

        # Fusion
        if self.fusion_mode == 'concat':
            fused = torch.cat([rnafm_proj, context_proj], dim=-1)
        elif self.fusion_mode == 'add':
            fused = rnafm_proj + context_proj
        elif self.fusion_mode == 'gated':
            concat_feat = torch.cat([rnafm_proj, context_proj], dim=-1)
            gate = self.gate(concat_feat)
            fused = gate * concat_feat

        # Transpose for Conv1d: [B, T, C] -> [B, C, T]
        fused = fused.permute(0, 2, 1).contiguous()

        # Apply CNN
        h = self.cnn_backbone(fused)  # [B, hidden, T]
        logits = self.head(h).squeeze(1)  # [B, T]

        return logits


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        bce_loss = nn.functional.binary_cross_entropy_with_logits(
            inputs, targets, reduction='none'
        )
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        return focal_loss


# =============================================================================
# TRAINING & EVALUATION
# =============================================================================

def train_one_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    total_loss = 0.0
    total_samples = 0

    pbar = tqdm(loader, desc="Training")
    for batch in pbar:
        rnafm_emb = batch['rnafm_emb'].to(device, non_blocking=True)
        context = batch['context'].to(device, non_blocking=True)
        labels = batch['labels'].to(device, non_blocking=True)
        mask_A = batch['mask_A'].to(device, non_blocking=True)
        mask_pad = batch['mask_pad'].to(device, non_blocking=True)

        # Forward pass
        logits = model(rnafm_emb, context)

        # Compute loss only on valid adenosines
        loss_per_pos = loss_fn(logits, labels)
        mask = mask_A * mask_pad
        loss = (loss_per_pos * mask).sum() / (mask.sum() + 1e-8)

        # Backward pass
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        batch_loss = loss.item()
        total_loss += batch_loss * mask.sum().item()
        total_samples += mask.sum().item()

        pbar.set_postfix({'loss': f'{batch_loss:.4f}'})

    return total_loss / (total_samples + 1e-12)


@torch.no_grad()
def evaluate(model, loader, device, threshold=0.5):
    model.eval()
    all_preds = []
    all_labels = []

    for batch in loader:
        rnafm_emb = batch['rnafm_emb'].to(device, non_blocking=True)
        context = batch['context'].to(device, non_blocking=True)
        labels = batch['labels'].to(device, non_blocking=True)
        mask_A = batch['mask_A'].to(device, non_blocking=True)
        mask_pad = batch['mask_pad'].to(device, non_blocking=True)

        logits = model(rnafm_emb, context)
        probs = torch.sigmoid(logits)

        mask = (mask_A * mask_pad).bool()
        if mask.any():
            all_preds.append(probs[mask].cpu().numpy())
            all_labels.append(labels[mask].cpu().numpy())

    if len(all_preds) == 0:
        return {
            'n_eval': 0,
            'auroc': float('nan'),
            'auprc': float('nan'),
            'precision': float('nan'),
            'recall': float('nan'),
            'f1': float('nan')
        }

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)

    y_pred_binary = (y_pred >= threshold).astype(int)

    tp = int(((y_pred_binary == 1) & (y_true == 1)).sum())
    fp = int(((y_pred_binary == 1) & (y_true == 0)).sum())
    fn = int(((y_pred_binary == 0) & (y_true == 1)).sum())

    precision = tp / (tp + fp + 1e-12)
    recall = tp / (tp + fn + 1e-12)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)

    auroc = roc_auc_score(y_true, y_pred) if len(np.unique(y_true)) > 1 else float('nan')
    auprc = average_precision_score(y_true, y_pred) if len(np.unique(y_true)) > 1 else float('nan')

    return {
        'n_eval': int(len(y_true)),
        'auroc': float(auroc),
        'auprc': float(auprc),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'tp': tp,
        'fp': fp,
        'fn': fn
    }


def find_best_threshold(model, loader, device):
    """Find optimal threshold by maximizing F1 score"""
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            rnafm_emb = batch['rnafm_emb'].to(device, non_blocking=True)
            context = batch['context'].to(device, non_blocking=True)
            labels = batch['labels'].to(device, non_blocking=True)
            mask_A = batch['mask_A'].to(device, non_blocking=True)
            mask_pad = batch['mask_pad'].to(device, non_blocking=True)

            logits = model(rnafm_emb, context)
            probs = torch.sigmoid(logits)

            mask = (mask_A * mask_pad).bool()
            if mask.any():
                all_preds.append(probs[mask].cpu().numpy())
                all_labels.append(labels[mask].cpu().numpy())

    if len(all_preds) == 0:
        return {'best_f1': 0.0, 'best_thr': 0.5}

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)

    precisions, recalls, thresholds = precision_recall_curve(y_true, y_pred)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)

    best_idx = np.argmax(f1_scores)
    best_f1 = f1_scores[best_idx]
    best_thr = thresholds[best_idx] if best_idx < len(thresholds) else 0.5

    return {
        'best_f1': float(best_f1),
        'best_thr': float(best_thr),
        'precision': float(precisions[best_idx]),
        'recall': float(recalls[best_idx])
    }


def _seed_worker(worker_id):
    worker_seed = (SEED + worker_id) % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# =============================================================================
# MAIN
# =============================================================================

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = CUDNN_BENCHMARK

    # Load embeddings
    transcript_embeddings = load_embeddings_from_chunks()

    SUBSAMPLE_FRACTION = 0.5  # keep 70% of all transcripts
    if SUBSAMPLE_FRACTION < 1.0:
        all_tx_ids = list(transcript_embeddings.keys())
        random.seed(SEED)
        random.shuffle(all_tx_ids)
        keep_n = int(len(all_tx_ids) * SUBSAMPLE_FRACTION)
        keep_ids = set(all_tx_ids[:keep_n])
        transcript_embeddings = {k: v for k, v in transcript_embeddings.items() if k in keep_ids}
        print(f"\nSubsampled transcripts: keeping {keep_n:,} / {len(all_tx_ids):,}")



    # Verify data
    total_m6a = sum(data['labels_m6a'].sum() for data in transcript_embeddings.values())
    total_valid_A = sum((data['valid_mask'] * (np.array(list(data['sequence'])) == 'A')).sum() 
                        for data in transcript_embeddings.values())
    print(f"\nTotal valid adenosines: {int(total_valid_A):,}")
    print(f"Total m6A sites: {int(total_m6a):,}")
    print(f"m6A ratio: {100*total_m6a/total_valid_A:.2f}%")

    # Split transcripts
    print("\n" + "="*60)
    print("SPLITTING TRANSCRIPTS")
    print("="*60)
    all_transcripts = list(transcript_embeddings.keys())
    train_tx, test_tx = train_test_split(all_transcripts, test_size=0.2, random_state=SEED)
    train_tx, val_tx = train_test_split(train_tx, test_size=0.1, random_state=SEED)

    print(f"Train transcripts: {len(train_tx):,}")
    print(f"Val transcripts: {len(val_tx):,}")
    print(f"Test transcripts: {len(test_tx):,}")

    # Create datasets
    print("\n" + "="*60)
    print("CREATING DATASETS")
    print("="*60)
    train_dataset = RNAFM_CNN_Dataset(transcript_embeddings, train_tx)
    val_dataset = RNAFM_CNN_Dataset(transcript_embeddings, val_tx)
    test_dataset = RNAFM_CNN_Dataset(transcript_embeddings, test_tx)

    # Create balanced sampler for training
    train_sampler = BalancedTranscriptSampler(train_dataset, balance_ratio=BALANCE_RATIO, seed=SEED)

    # Create data loaders
    print("\nCreating data loaders...")
    g = torch.Generator()
    g.manual_seed(SEED)

    nw = int(NUM_WORKERS)
    use_persistent = bool(PERSISTENT_WORKERS and nw > 0)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=train_sampler,
        collate_fn=collate_rnafm_cnn,
        num_workers=nw,
        pin_memory=PIN_MEMORY,
        persistent_workers=use_persistent,
        prefetch_factor=PREFETCH_FACTOR if nw > 0 else None,
        worker_init_fn=_seed_worker if nw > 0 else None,
        generator=g
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_rnafm_cnn,
        num_workers=nw,
        pin_memory=PIN_MEMORY,
        persistent_workers=use_persistent,
        prefetch_factor=PREFETCH_FACTOR if nw > 0 else None
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_rnafm_cnn,
        num_workers=nw,
        pin_memory=PIN_MEMORY,
        persistent_workers=use_persistent,
        prefetch_factor=PREFETCH_FACTOR if nw > 0 else None
    )

    # Initialize model
    print("\n" + "="*60)
    print("MODEL INITIALIZATION")
    print("="*60)
    model = RNAFM_CNN_Predictor(
        rnafm_dim=RNAFM_DIM,
        rnafm_proj_dim=RNAFM_PROJ_DIM,
        context_dim=CONTEXT_DIM,
        context_proj_dim=CONTEXT_PROJ_DIM,
        hidden=HIDDEN,
        depth=DEPTH,
        kernel_size=KERNEL_SIZE,
        dropout=DROPOUT,
        fusion_mode=FUSION_MODE
    ).to(device)

    print(f"Model architecture:")
    print(f"  RNA-FM embedding: {RNAFM_DIM} -> {RNAFM_PROJ_DIM}")
    print(f"  Context features: {CONTEXT_DIM} -> {CONTEXT_PROJ_DIM}")
    print(f"  Fusion mode: {FUSION_MODE}")
    print(f"  CNN: depth={DEPTH}, hidden={HIDDEN}, kernel={KERNEL_SIZE}")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")

    # Loss and optimizer
    criterion = FocalLoss(alpha=0.75, gamma=2.0)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    print(f"\nLoss function: Focal Loss (alpha=0.75, gamma=2.0)")
    print(f"Optimizer: Adam (lr={LR})")

    # Training loop
    print("\n" + "="*60)
    print("TRAINING")
    print("="*60)

    best_val_auprc = -math.inf
    best_state = None
    best_threshold = 0.5

    for epoch in range(1, EPOCHS + 1):
        print(f"\n[Epoch {epoch}/{EPOCHS}]")

        # Train
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        print(f"Train loss: {train_loss:.5f}")

        # Evaluate on validation
        if epoch % 5 == 0 or epoch == EPOCHS:
            print("\nEvaluating on validation set...")

            # Find optimal threshold
            thr_results = find_best_threshold(model, val_loader, device)
            print(f"  Best threshold (by F1): {thr_results['best_thr']:.4f}")
            print(f"  F1: {thr_results['best_f1']:.4f}, "
                  f"Precision: {thr_results['precision']:.4f}, "
                  f"Recall: {thr_results['recall']:.4f}")

            # Evaluate with optimal threshold
            val_metrics = evaluate(model, val_loader, device, threshold=thr_results['best_thr'])
            print(f"\nValidation metrics:")
            print(f"  AUROC: {val_metrics['auroc']:.4f}")
            print(f"  AUPRC: {val_metrics['auprc']:.4f}")
            print(f"  Precision: {val_metrics['precision']:.4f}")
            print(f"  Recall: {val_metrics['recall']:.4f}")
            print(f"  F1: {val_metrics['f1']:.4f}")

            # Save best model
            if val_metrics['auprc'] > best_val_auprc:
                best_val_auprc = val_metrics['auprc']
                best_threshold = thr_results['best_thr']
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print(f"  ✓ New best model! (AUPRC: {best_val_auprc:.4f})")

    # Load best model
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"\n✓ Loaded best model (AUPRC: {best_val_auprc:.4f})")

    # Retune threshold on validation
    print("\n" + "="*60)
    print("FINAL THRESHOLD TUNING")
    print("="*60)
    thr_results = find_best_threshold(model, val_loader, device)
    best_threshold = thr_results['best_thr']
    print(f"Final threshold: {best_threshold:.4f}")
    print(f"  F1: {thr_results['best_f1']:.4f}")
    print(f"  Precision: {thr_results['precision']:.4f}")
    print(f"  Recall: {thr_results['recall']:.4f}")

    # Final evaluation on test set
    print("\n" + "="*60)
    print("FINAL EVALUATION ON TEST SET")
    print("="*60)
    test_metrics = evaluate(model, test_loader, device, threshold=best_threshold)

    print(f"\nTest set results:")
    print(f"  n_eval: {test_metrics['n_eval']:,}")
    print(f"  AUROC: {test_metrics['auroc']:.4f}")
    print(f"  AUPRC: {test_metrics['auprc']:.4f}")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall: {test_metrics['recall']:.4f}")
    print(f"  F1: {test_metrics['f1']:.4f}")
    print(f"\nConfusion Matrix:")
    print(f"  True Positives: {test_metrics['tp']:,}")
    print(f"  False Positives: {test_metrics['fp']:,}")
    print(f"  False Negatives: {test_metrics['fn']:,}")

    # Save model and results
    print("\n" + "="*60)
    print("SAVING MODEL AND RESULTS")
    print("="*60)

    torch.save({
        'model_state_dict': model.state_dict(),
        'optimal_threshold': best_threshold,
        'best_val_auprc': best_val_auprc,
        'test_metrics': test_metrics,
        'hyperparameters': {
            'rnafm_dim': RNAFM_DIM,
            'rnafm_proj_dim': RNAFM_PROJ_DIM,
            'context_dim': CONTEXT_DIM,
            'context_proj_dim': CONTEXT_PROJ_DIM,
            'hidden': HIDDEN,
            'depth': DEPTH,
            'kernel_size': KERNEL_SIZE,
            'dropout': DROPOUT,
            'fusion_mode': FUSION_MODE,
            'batch_size': BATCH_SIZE,
            'lr': LR,
            'epochs': EPOCHS
        }
    }, 'm6a_predictor_rnafm_cnn.pth')

    # Save results to JSON
    results = {
        'test_metrics': test_metrics,
        'optimal_threshold': float(best_threshold),
        'best_val_auprc': float(best_val_auprc),
        'model_type': 'RNAFM_CNN_Hybrid',
        'fusion_mode': FUSION_MODE,
        'hyperparameters': {
            'rnafm_dim': int(RNAFM_DIM),
            'rnafm_proj_dim': int(RNAFM_PROJ_DIM),
            'context_dim': int(CONTEXT_DIM),
            'context_proj_dim': int(CONTEXT_PROJ_DIM),
            'hidden': int(HIDDEN),
            'depth': int(DEPTH),
            'kernel_size': int(KERNEL_SIZE),
            'dropout': float(DROPOUT),
            'batch_size': int(BATCH_SIZE),
            'lr': float(LR),
            'epochs': int(EPOCHS)
        }
    }

    with open('rnafm_cnn_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print("\n✓ Model saved to: m6a_predictor_rnafm_cnn.pth")
    print("✓ Results saved to: rnafm_cnn_results.json")
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)


if __name__ == "__main__":
    main()
# =============================================================================
# train_rinalmo_cnn_hybrid.py
# =============================================================================
# Hybrid m6A predictor: RiNALMo embeddings + Temporal CNN
# Memory-optimised:
#   - Lazy chunk loading with LRU cache (never loads all embeddings at once)
#   - Chunk-friendly shuffling (each chunk loaded once per epoch)
#   - Vectorised context feature construction
#   - AMP (fp16 forward/backward)
#   - Gradient accumulation (large effective batch without RAM cost)
#   - Sampler stats from pre-built index — no __getitem__ calls during setup
# =============================================================================

import pickle, glob, json, math, random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
from torch.nn.utils.rnn import pad_sequence
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
from tqdm import tqdm
import re


# =============================================================================
# HYPERPARAMETERS
# =============================================================================
SEED = 46
EPOCHS = 50
BATCH_SIZE = 8            # keep small; effective = BATCH_SIZE * GRAD_ACCUM
GRAD_ACCUM = 4            # effective batch = 32
LR = 1e-3

# CNN architecture
KERNEL_SIZE = 7
HIDDEN = 64
DEPTH = 4
DROPOUT = 0.3

# RiNALMo embedding dimension
RINALMO_DIM = 1280
RINALMO_PROJ_DIM = 256
CONTEXT_DIM = 33          # pos_in_codon(3) + nuc(5) + 5mer(25)
CONTEXT_PROJ_DIM = 32

# Training settings
FUSION_MODE = "concat"    # 'concat', 'add', or 'gated'
BALANCE_RATIO = 10        # neg:pos ratio for training

# DataLoader — conservative to avoid RAM OOM
NUM_WORKERS = 0
PIN_MEMORY = False
CUDNN_BENCHMARK = True

# AMP
USE_AMP = True

# Lazy loading: how many chunk files to keep in RAM at once (per dataset split)
# 2 is safe; increase if you have spare RAM and many chunks
CHUNK_CACHE_SIZE = 2

# Path to chunk files
CHUNK_PATTERN = "./rinalmo_embeddings_WTAP/embeddings_rinalmo_per_base.pkl.chunk*"
# all_chunks = sorted(glob.glob(CHUNK_PATTERN))
# chunk_files = all_chunks[:33]

# Set random seeds
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)


# =============================================================================
# LAZY LOADING DATASET
# =============================================================================

_NUC_TO_IDX = {"A": 0, "U": 1, "G": 2, "C": 3, "N": 4}


def _build_context_features_fast(sequence: str) -> np.ndarray:
    """
    Vectorised context feature construction.
    Returns float32 array of shape [L, 33]:
      dims  0-2  : position in codon (one-hot)
      dims  3-7  : nucleotide identity (one-hot, AUGCN)
      dims  8-32 : 5-mer context, 5 positions × 5 nucs (one-hot)
    """
    L = len(sequence)
    feats = np.zeros((L, 33), dtype=np.float32)

    idx_arr = np.array([_NUC_TO_IDX.get(c, 4) for c in sequence], dtype=np.int32)
    arange  = np.arange(L, dtype=np.int32)

    # 1. Position in codon
    feats[arange, arange % 3] = 1.0

    # 2. Nucleotide one-hot
    feats[arange, 3 + idx_arr] = 1.0

    # 3. 5-mer context — pad with N (index 4) on both sides
    padded = np.empty(L + 4, dtype=np.int32)
    padded[:2]  = 4
    padded[2:-2] = idx_arr
    padded[-2:] = 4
    for offset in range(5):
        feats[arange, 8 + offset * 5 + padded[offset: offset + L]] = 1.0

    return feats


class RiNALMo_CNN_Dataset(Dataset):
    """
    Lazy-loading dataset.

    What lives in RAM permanently:
      - tx_to_chunk  : {tx_id -> chunk_filepath}   (lightweight dict)
      - tx_stats     : {tx_id -> {m6a_count, neg_count}}  (lightweight dict)
      - transcript_ids : ordered list for this split

    What is loaded on demand (with LRU eviction):
      - Up to CHUNK_CACHE_SIZE chunk files at a time
      - Each chunk is loaded when any of its transcripts is accessed
      - Least-recently-used chunk is evicted when the cache is full
    """

    def __init__(
        self,
        chunk_pattern: str,
        transcript_ids=None,
        cache_size: int = CHUNK_CACHE_SIZE,
        _shared_index: tuple = None,   # (tx_to_chunk, tx_stats) from parent
    ):
        self.cache_size = cache_size
        self._cache: dict = {}         # chunk_file -> chunk_data
        self._cache_order: list = []   # LRU tracking

        if _shared_index is not None:
            # Reuse pre-built index (no disk I/O)
            self.tx_to_chunk, self.tx_stats = _shared_index
        else:
            self.tx_to_chunk: dict = {}
            self.tx_stats: dict = {}
            self._build_index(chunk_pattern)

        if transcript_ids is not None:
            self.transcript_ids = [t for t in transcript_ids if t in self.tx_to_chunk]
        else:
            self.transcript_ids = list(self.tx_to_chunk.keys())

    # ------------------------------------------------------------------
    def _build_index(self, chunk_pattern: str):
        chunk_files = sorted(glob.glob(chunk_pattern))
        if not chunk_files:
            raise FileNotFoundError(f"No chunks found: {chunk_pattern}")
        print(f"Building dataset index from {len(chunk_files)} chunk file(s)…")

        for chunk_file in tqdm(chunk_files, desc="  Indexing"):
            with open(chunk_file, "rb") as fh:
                chunk_data = pickle.load(fh)

            for tx_id, data in chunk_data.items():
                self.tx_to_chunk[tx_id] = chunk_file
                seq    = data["sequence"]
                labels = np.asarray(data["labels_m6a"], dtype=np.int8)
                vmask  = np.asarray(data["valid_mask"],  dtype=np.int8)
                mask_A = np.array(
                    [seq[i] == "A" and vmask[i] == 1 for i in range(len(seq))],
                    dtype=bool,
                )
                m6a = int(labels[mask_A].sum()) if mask_A.any() else 0
                self.tx_stats[tx_id] = {
                    "m6a_count": m6a,
                    "neg_count": int(mask_A.sum()) - m6a,
                }
            del chunk_data

        print(f"  Indexed {len(self.tx_to_chunk):,} transcripts")

    # ------------------------------------------------------------------
    def subset(self, transcript_ids) -> "RiNALMo_CNN_Dataset":
        """
        Return a lightweight subset that shares the chunk index but
        has its own independent LRU cache.
        """
        return RiNALMo_CNN_Dataset(
            chunk_pattern=None,
            transcript_ids=transcript_ids,
            cache_size=self.cache_size,
            _shared_index=(self.tx_to_chunk, self.tx_stats),
        )

    # ------------------------------------------------------------------
    def _get_from_chunk(self, tx_id: str) -> dict:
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

    # ------------------------------------------------------------------
    def __len__(self):
        return len(self.transcript_ids)

    def __getitem__(self, idx):
        tx_id = self.transcript_ids[idx]
        data  = self._get_from_chunk(tx_id)

        sequence   = data["sequence"]
        embeddings = data["embeddings"]                           # float16 [L, 1280]
        labels     = np.asarray(data["labels_m6a"], dtype=np.float32)
        vmask      = np.asarray(data["valid_mask"],  dtype=np.int8)

        L      = len(sequence)
        ctx    = _build_context_features_fast(sequence)          # [L, 33]
        mask_A = np.array(
            [1.0 if (sequence[i] == "A" and vmask[i] == 1) else 0.0 for i in range(L)],
            dtype=np.float32,
        )

        return {
            "rinalmo_emb": torch.as_tensor(embeddings, dtype=torch.float32),
            "context":     torch.as_tensor(ctx,        dtype=torch.float32),
            "labels":      torch.as_tensor(labels,     dtype=torch.float32),
            "mask_A":      torch.as_tensor(mask_A,     dtype=torch.float32),
            "tx_id": tx_id,
        }


# =============================================================================
# COLLATE
# =============================================================================

def collate_rinalmo_cnn(batch):
    rinalmo_embs = [b["rinalmo_emb"] for b in batch]
    contexts     = [b["context"]     for b in batch]
    labels       = [b["labels"]      for b in batch]
    masks_A      = [b["mask_A"]      for b in batch]
    tx_ids       = [b["tx_id"]       for b in batch]

    lengths = torch.tensor([e.shape[0] for e in rinalmo_embs])

    rinalmo_pad = pad_sequence(rinalmo_embs, batch_first=True, padding_value=0.0)
    context_pad = pad_sequence(contexts,     batch_first=True, padding_value=0.0)
    labels_pad  = pad_sequence(labels,       batch_first=True, padding_value=0.0)
    masks_A_pad = pad_sequence(masks_A,      batch_first=True, padding_value=0.0)

    B, T = rinalmo_pad.shape[:2]
    t        = torch.arange(T).unsqueeze(0).expand(B, T)
    mask_pad = (t < lengths.unsqueeze(1)).float()

    return {
        "rinalmo_emb": rinalmo_pad,
        "context":     context_pad,
        "labels":      labels_pad,
        "mask_A":      masks_A_pad,
        "mask_pad":    mask_pad,
        "lengths":     lengths,
        "tx_ids":      tx_ids,
    }


# =============================================================================
# BALANCED SAMPLER
# =============================================================================

class BalancedTranscriptSampler(Sampler):
    """
    Downsample transcripts so the adenosine neg:pos ratio ≈ BALANCE_RATIO.

    Key improvement over the original:
      - Uses pre-computed dataset.tx_stats — zero __getitem__ calls.
      - Chunk-friendly shuffle: shuffles chunk order and within-chunk order
        so each chunk is only loaded ONCE per epoch, slashing cache misses.
    """

    def __init__(self, dataset: RiNALMo_CNN_Dataset, balance_ratio: int = 10, seed: int = 42):
        super().__init__(dataset)
        self._dataset = dataset
        self._balance_ratio = balance_ratio
        self._rng = np.random.default_rng(seed)
        self._indices = self._build_indices()

    # ------------------------------------------------------------------
    def _build_indices(self) -> list:
        tx_ids = self._dataset.transcript_ids
        stats  = self._dataset.tx_stats

        valid = [
            {"idx": i, "tx_id": t, **stats[t]}
            for i, t in enumerate(tx_ids)
            if t in stats and (stats[t]["m6a_count"] + stats[t]["neg_count"]) > 0
        ]

        total_m6a = sum(s["m6a_count"] for s in valid)
        total_neg = sum(s["neg_count"]  for s in valid)

        print(f"\nClass distribution:")
        print(f"  Valid adenosines: {total_m6a + total_neg:,}")
        print(f"  m6A positives:    {total_m6a:,}")
        print(f"  Negatives:        {total_neg:,}")
        print(f"  Ratio (neg:pos):  {total_neg / max(total_m6a, 1):.1f}:1")

        pos_idx = [s["idx"] for s in valid if s["m6a_count"] > 0]
        neg_idx = [s["idx"] for s in valid if s["m6a_count"] == 0]
        neg_wts = np.array([s["neg_count"] for s in valid if s["m6a_count"] == 0], dtype=np.float64)

        target_neg = int(total_m6a * self._balance_ratio)

        if target_neg < total_neg and len(neg_idx) > 0:
            avg_neg   = total_neg / max(len(neg_idx), 1)
            n_sample  = min(len(neg_idx), max(1, int(target_neg / max(avg_neg, 1))))
            tot_w     = float(neg_wts.sum())
            probs     = (neg_wts / tot_w) if (np.isfinite(tot_w) and tot_w > 0) else None
            sampled   = self._rng.choice(neg_idx, size=n_sample, replace=False, p=probs).tolist()
            indices   = pos_idx + sampled
        else:
            indices = list(range(len(tx_ids)))

        # Chunk-friendly shuffle: shuffle chunk order, shuffle within each chunk
        indices = self._chunk_friendly_shuffle(indices)

        new_m6a = sum(stats[tx_ids[i]]["m6a_count"] for i in indices if i < len(tx_ids))
        new_neg  = sum(stats[tx_ids[i]]["neg_count"]  for i in indices if i < len(tx_ids))
        print(f"\n  After balancing:")
        print(f"  Transcripts:    {len(indices):,}")
        print(f"  m6A sites:      {new_m6a:,}")
        print(f"  Negatives:      {new_neg:,}")
        print(f"  New ratio:      {new_neg / max(new_m6a, 1):.1f}:1")

        return indices

    # ------------------------------------------------------------------
    def _chunk_friendly_shuffle(self, indices: list) -> list:
        """
        Group indices by chunk file, shuffle chunk order, shuffle within chunks.
        This means each chunk file is loaded exactly ONCE per epoch — no
        LRU thrashing from a fully random shuffle across all transcripts.
        """
        tx_ids = self._dataset.transcript_ids
        tx_to_chunk = self._dataset.tx_to_chunk

        groups: dict = {}
        for idx in indices:
            cf = tx_to_chunk[tx_ids[idx]]
            groups.setdefault(cf, []).append(idx)

        chunk_order = list(groups.keys())
        self._rng.shuffle(chunk_order)

        result = []
        for cf in chunk_order:
            grp = groups[cf]
            self._rng.shuffle(grp)
            result.extend(grp)
        return result

    # ------------------------------------------------------------------
    def reshuffle(self):
        """Call at the start of each epoch to re-randomise order."""
        self._indices = self._chunk_friendly_shuffle(self._indices)

    def __len__(self):
        return len(self._indices)

    def __iter__(self):
        yield from self._indices


# =============================================================================
# MODEL
# =============================================================================

class RiNALMo_CNN_Predictor(nn.Module):
    """RiNALMo per-base embeddings fused with context features, then temporal CNN."""

    def __init__(
        self,
        rinalmo_dim=1280, rinalmo_proj_dim=256,
        context_dim=33,   context_proj_dim=32,
        hidden=64, depth=4, kernel_size=7, dropout=0.3,
        fusion_mode="concat",
    ):
        super().__init__()
        self.fusion_mode = fusion_mode

        self.rinalmo_proj = nn.Sequential(
            nn.Linear(rinalmo_dim, rinalmo_proj_dim), nn.ReLU(), nn.Dropout(dropout)
        )
        self.context_proj = nn.Sequential(
            nn.Linear(context_dim, context_proj_dim), nn.ReLU(), nn.Dropout(dropout)
        )

        if fusion_mode == "concat":
            cnn_in = rinalmo_proj_dim + context_proj_dim
        elif fusion_mode == "add":
            self.rinalmo_proj = nn.Linear(rinalmo_dim,  hidden)
            self.context_proj  = nn.Linear(context_dim, hidden)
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
        self.head = nn.Conv1d(hidden, 1, 1)

    def forward(self, rinalmo_emb, context_features):
        """
        rinalmo_emb:      [B, T, 1280]
        context_features: [B, T, 33]
        returns logits:   [B, T]
        """
        r = self.rinalmo_proj(rinalmo_emb)      # [B, T, proj_dim]
        c = self.context_proj(context_features)  # [B, T, 32]

        if self.fusion_mode == "concat":
            fused = torch.cat([r, c], dim=-1)
        elif self.fusion_mode == "add":
            fused = r + c
        elif self.fusion_mode == "gated":
            cat   = torch.cat([r, c], dim=-1)
            fused = self.gate(cat) * cat

        h = self.cnn_backbone(fused.permute(0, 2, 1).contiguous())  # [B, hidden, T]
        return self.head(h).squeeze(1)                               # [B, T]


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        # Explicitly cast to float32 — safe inside autocast regions
        inputs  = inputs.float()
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
        pt  = torch.exp(-bce)
        return self.alpha * (1 - pt) ** self.gamma * bce


# =============================================================================
# TRAINING & EVALUATION
# =============================================================================

def train_one_epoch(model, loader, optimizer, loss_fn, device, scaler, grad_accum=1):
    model.train()
    total_loss, total_samples = 0.0, 0
    optimizer.zero_grad(set_to_none=True)

    pbar = tqdm(loader, desc="Training")
    for step, batch in enumerate(pbar):
        rinalmo_emb = batch["rinalmo_emb"].to(device, non_blocking=True)
        context     = batch["context"].to(device,     non_blocking=True)
        labels      = batch["labels"].to(device,      non_blocking=True)
        mask_A      = batch["mask_A"].to(device,      non_blocking=True)
        mask_pad    = batch["mask_pad"].to(device,    non_blocking=True)

        with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
            logits       = model(rinalmo_emb, context)
            loss_per_pos = loss_fn(logits, labels)
            mask         = mask_A * mask_pad
            loss         = (loss_per_pos * mask).sum() / (mask.sum() + 1e-8)
            loss         = loss / grad_accum            # normalise for accumulation

        scaler.scale(loss).backward()

        if (step + 1) % grad_accum == 0 or (step + 1) == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        true_loss      = loss.item() * grad_accum
        total_loss    += true_loss * mask.sum().item()
        total_samples += mask.sum().item()
        pbar.set_postfix({"loss": f"{true_loss:.4f}"})

    return total_loss / (total_samples + 1e-12)


@torch.no_grad()
def evaluate(model, loader, device, threshold=0.5):
    model.eval()
    all_preds, all_labels = [], []

    for batch in loader:
        rinalmo_emb = batch["rinalmo_emb"].to(device, non_blocking=True)
        context     = batch["context"].to(device,     non_blocking=True)
        labels      = batch["labels"].to(device,      non_blocking=True)
        mask_A      = batch["mask_A"].to(device,      non_blocking=True)
        mask_pad    = batch["mask_pad"].to(device,    non_blocking=True)

        with torch.cuda.amp.autocast(enabled=(device.type == "cuda" and USE_AMP)):
            logits = model(rinalmo_emb, context)
        probs = torch.sigmoid(logits.float())

        mask = (mask_A * mask_pad).bool()
        if mask.any():
            all_preds.append(probs[mask].cpu().numpy())
            all_labels.append(labels[mask].cpu().numpy())

    if not all_preds:
        return {"n_eval": 0, "auroc": float("nan"), "auprc": float("nan"),
                "precision": float("nan"), "recall": float("nan"), "f1": float("nan")}

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    y_bin  = (y_pred >= threshold).astype(int)

    tp = int(((y_bin == 1) & (y_true == 1)).sum())
    fp = int(((y_bin == 1) & (y_true == 0)).sum())
    fn = int(((y_bin == 0) & (y_true == 1)).sum())

    prec = tp / (tp + fp + 1e-12)
    rec  = tp / (tp + fn + 1e-12)
    f1   = 2 * prec * rec / (prec + rec + 1e-12)

    unique = np.unique(y_true)
    auroc  = roc_auc_score(y_true, y_pred)          if len(unique) > 1 else float("nan")
    auprc  = average_precision_score(y_true, y_pred) if len(unique) > 1 else float("nan")

    return {
        "n_eval": len(y_true), "auroc": float(auroc),  "auprc": float(auprc),
        "precision": float(prec), "recall": float(rec), "f1": float(f1),
        "tp": tp, "fp": fp, "fn": fn,
    }


def find_best_threshold(model, loader, device):
    """Sweep the P-R curve to find the threshold that maximises F1."""
    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in loader:
            rinalmo_emb = batch["rinalmo_emb"].to(device, non_blocking=True)
            context     = batch["context"].to(device,     non_blocking=True)
            labels      = batch["labels"].to(device,      non_blocking=True)
            mask_A      = batch["mask_A"].to(device,      non_blocking=True)
            mask_pad    = batch["mask_pad"].to(device,    non_blocking=True)

            with torch.cuda.amp.autocast(enabled=(device.type == "cuda" and USE_AMP)):
                logits = model(rinalmo_emb, context)
            probs = torch.sigmoid(logits.float())

            mask = (mask_A * mask_pad).bool()
            if mask.any():
                all_preds.append(probs[mask].cpu().numpy())
                all_labels.append(labels[mask].cpu().numpy())

    if not all_preds:
        return {"best_f1": 0.0, "best_thr": 0.5, "precision": 0.0, "recall": 0.0}

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)

    precisions, recalls, thresholds = precision_recall_curve(y_true, y_pred)
    f1s     = 2 * precisions * recalls / (precisions + recalls + 1e-10)
    best    = np.argmax(f1s)

    return {
        "best_f1":   float(f1s[best]),
        "best_thr":  float(thresholds[best]) if best < len(thresholds) else 0.5,
        "precision": float(precisions[best]),
        "recall":    float(recalls[best]),
    }


# =============================================================================
# MAIN
# =============================================================================

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = CUDNN_BENCHMARK

    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda" and USE_AMP))
    print(f"AMP enabled: {scaler.is_enabled()}")

    # ------------------------------------------------------------------ #
    # Build the full index once (cheap — scans chunk files for metadata,  #
    # does NOT hold embeddings in RAM).                                    #
    # ------------------------------------------------------------------ #
    print("\n" + "="*60)
    print("BUILDING DATASET INDEX (LAZY LOADING)")
    print("="*60)
    base_dataset = RiNALMo_CNN_Dataset(CHUNK_PATTERN, cache_size=CHUNK_CACHE_SIZE)

    all_tx    = base_dataset.transcript_ids
    total_m6a = sum(base_dataset.tx_stats[t]["m6a_count"] for t in all_tx)
    total_A   = sum(
        base_dataset.tx_stats[t]["m6a_count"] + base_dataset.tx_stats[t]["neg_count"]
        for t in all_tx
    )
    print(f"\nTotal valid adenosines: {total_A:,}")
    print(f"Total m6A sites:        {total_m6a:,}")
    print(f"m6A ratio:              {100 * total_m6a / max(total_A, 1):.2f}%")

    # ------------------------------------------------------------------ #
    # Split and create subset views (share the index, independent caches) #
    # ------------------------------------------------------------------ #
    print("\n" + "="*60)
    print("SPLITTING TRANSCRIPTS")
    print("="*60)
    train_tx, test_tx = train_test_split(all_tx, test_size=0.2, random_state=SEED)
    train_tx, val_tx  = train_test_split(train_tx, test_size=0.1, random_state=SEED)
    print(f"Train: {len(train_tx):,}  Val: {len(val_tx):,}  Test: {len(test_tx):,}")

    train_dataset = base_dataset.subset(train_tx)
    val_dataset   = base_dataset.subset(val_tx)
    test_dataset  = base_dataset.subset(test_tx)

    # ------------------------------------------------------------------ #
    # Balanced sampler (no __getitem__ calls — uses tx_stats only)        #
    # ------------------------------------------------------------------ #
    print("\n" + "="*60)
    print("CREATING BALANCED SAMPLER")
    print("="*60)
    train_sampler = BalancedTranscriptSampler(train_dataset, BALANCE_RATIO, seed=SEED)

    # ------------------------------------------------------------------ #
    # DataLoaders                                                          #
    # ------------------------------------------------------------------ #
    loader_kw = dict(
        collate_fn=collate_rinalmo_cnn,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )
    train_loader = DataLoader(train_dataset, BATCH_SIZE, sampler=train_sampler, **loader_kw)
    val_loader   = DataLoader(val_dataset,   BATCH_SIZE, shuffle=False,         **loader_kw)
    test_loader  = DataLoader(test_dataset,  BATCH_SIZE, shuffle=False,         **loader_kw)

    # ------------------------------------------------------------------ #
    # Model                                                                #
    # ------------------------------------------------------------------ #
    print("\n" + "="*60)
    print("MODEL INITIALIZATION")
    print("="*60)
    model = RiNALMo_CNN_Predictor(
        rinalmo_dim=RINALMO_DIM,     rinalmo_proj_dim=RINALMO_PROJ_DIM,
        context_dim=CONTEXT_DIM,    context_proj_dim=CONTEXT_PROJ_DIM,
        hidden=HIDDEN,               depth=DEPTH,
        kernel_size=KERNEL_SIZE,     dropout=DROPOUT,
        fusion_mode=FUSION_MODE,
    ).to(device)

    total_p   = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  RiNALMo: {RINALMO_DIM} → {RINALMO_PROJ_DIM}  |  "
          f"Context: {CONTEXT_DIM} → {CONTEXT_PROJ_DIM}  |  Fusion: {FUSION_MODE}")
    print(f"  CNN: depth={DEPTH}, hidden={HIDDEN}, kernel={KERNEL_SIZE}")
    print(f"  Parameters: {trainable:,} trainable / {total_p:,} total")
    print(f"  Effective batch: {BATCH_SIZE} × {GRAD_ACCUM} = {BATCH_SIZE * GRAD_ACCUM}")

    criterion = FocalLoss(alpha=0.75, gamma=2.0)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", factor=0.5, patience=3
    )
    # scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    #     optimizer, mode="max", factor=0.5, patience=3, verbose=True
    # )

    # ------------------------------------------------------------------ #
    # Training loop                                                        #
    # ------------------------------------------------------------------ #
    print("\n" + "="*60)
    print("TRAINING")
    print("="*60)

    best_val_auprc = -math.inf
    best_state     = None
    best_threshold = 0.5

    for epoch in range(1, EPOCHS + 1):
        print(f"\n[Epoch {epoch}/{EPOCHS}]")

        # Reshuffle: keeps chunk-friendly order for each new epoch
        train_sampler.reshuffle()

        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device, scaler, GRAD_ACCUM
        )
        print(f"Train loss: {train_loss:.5f}")

        if epoch % 5 == 0 or epoch == EPOCHS:
            print("\nValidating…")
            thr = find_best_threshold(model, val_loader, device)
            print(f"  Best thr: {thr['best_thr']:.4f}  "
                  f"F1: {thr['best_f1']:.4f}  P: {thr['precision']:.4f}  R: {thr['recall']:.4f}")

            val_m = evaluate(model, val_loader, device, threshold=thr["best_thr"])
            print(f"  AUROC: {val_m['auroc']:.4f}  AUPRC: {val_m['auprc']:.4f}  "
                  f"P: {val_m['precision']:.4f}  R: {val_m['recall']:.4f}  F1: {val_m['f1']:.4f}")

            scheduler.step(val_m["auprc"])

            if val_m["auprc"] > best_val_auprc:
                best_val_auprc = val_m["auprc"]
                best_threshold = thr["best_thr"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print(f"  ✓ New best! (AUPRC: {best_val_auprc:.4f})")

    if best_state:
        model.load_state_dict(best_state)
        print(f"\n✓ Best model restored (val AUPRC: {best_val_auprc:.4f})")

    # ------------------------------------------------------------------ #
    # Final threshold tuning & test evaluation                            #
    # ------------------------------------------------------------------ #
    print("\n" + "="*60 + "\nFINAL THRESHOLD TUNING\n" + "="*60)
    thr = find_best_threshold(model, val_loader, device)
    best_threshold = thr["best_thr"]
    print(f"Threshold: {best_threshold:.4f}  "
          f"F1: {thr['best_f1']:.4f}  P: {thr['precision']:.4f}  R: {thr['recall']:.4f}")

    print("\n" + "="*60 + "\nFINAL TEST EVALUATION\n" + "="*60)
    test_m = evaluate(model, test_loader, device, threshold=best_threshold)
    print(f"  n_eval:    {test_m['n_eval']:,}")
    print(f"  AUROC:     {test_m['auroc']:.4f}")
    print(f"  AUPRC:     {test_m['auprc']:.4f}")
    print(f"  Precision: {test_m['precision']:.4f}")
    print(f"  Recall:    {test_m['recall']:.4f}")
    print(f"  F1:        {test_m['f1']:.4f}")
    print(f"  TP: {test_m['tp']:,}  FP: {test_m['fp']:,}  FN: {test_m['fn']:,}")

    # ------------------------------------------------------------------ #
    # Save                                                                 #
    # ------------------------------------------------------------------ #
    print("\n" + "="*60 + "\nSAVING\n" + "="*60)
    torch.save(
        {
            "model_state_dict":  model.state_dict(),
            "optimal_threshold": best_threshold,
            "best_val_auprc":    best_val_auprc,
            "test_metrics":      test_m,
            "hyperparameters": {
                "rinalmo_dim":      RINALMO_DIM,
                "rinalmo_proj_dim": RINALMO_PROJ_DIM,
                "context_dim":      CONTEXT_DIM,
                "context_proj_dim": CONTEXT_PROJ_DIM,
                "hidden":           HIDDEN,
                "depth":            DEPTH,
                "kernel_size":      KERNEL_SIZE,
                "dropout":          DROPOUT,
                "fusion_mode":      FUSION_MODE,
                "batch_size":       BATCH_SIZE,
                "grad_accum":       GRAD_ACCUM,
                "effective_batch":  BATCH_SIZE * GRAD_ACCUM,
                "lr":               LR,
                "epochs":           EPOCHS,
            },
        },
        "m6a_predictor_rinalmo_cnn.pth",
    )

    with open("rinalmo_cnn_results.json", "w") as fh:
        json.dump(
            {
                "test_metrics":      test_m,
                "optimal_threshold": float(best_threshold),
                "best_val_auprc":    float(best_val_auprc),
                "model_type":        "RiNALMo_CNN_Hybrid",
                "fusion_mode":       FUSION_MODE,
                "hyperparameters": {
                    "rinalmo_dim":      int(RINALMO_DIM),
                    "rinalmo_proj_dim": int(RINALMO_PROJ_DIM),
                    "context_dim":      int(CONTEXT_DIM),
                    "context_proj_dim": int(CONTEXT_PROJ_DIM),
                    "hidden":           int(HIDDEN),
                    "depth":            int(DEPTH),
                    "kernel_size":      int(KERNEL_SIZE),
                    "dropout":          float(DROPOUT),
                    "batch_size":       int(BATCH_SIZE),
                    "grad_accum":       int(GRAD_ACCUM),
                    "lr":               float(LR),
                    "epochs":           int(EPOCHS),
                },
            },
            fh,
            indent=2,
        )

    print("✓ m6a_predictor_rinalmo_cnn.pth")
    print("✓ rinalmo_cnn_results.json")
    print("\n" + "="*60 + "\nTRAINING COMPLETE!\n" + "="*60)


if __name__ == "__main__":
    main()

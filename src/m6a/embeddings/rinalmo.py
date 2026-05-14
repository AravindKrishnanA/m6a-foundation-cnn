# =============================================================================
# get_embeddings_rinalmo.py
# =============================================================================
# Extract per-base RiNALMo embeddings for m6A prediction
#
# INSTALLATION:
#   git clone https://github.com/lbcb-sci/RiNALMo
#   cd RiNALMo
#   pip install .
#   pip install flash-attn==2.3.2
#
# Inputs:
#   - transcripts_base.fasta
#   - labels_m6a.json
#   - valid_mask.json
#
# Output:
#   - embeddings_rinalmo_per_base.pkl
# =============================================================================

from pathlib import Path

import os, json, pickle, time
import numpy as np
import torch
from rinalmo.pretrained import get_pretrained_model
import sys


INPUT_DIR = Path.home() / "scratch" / f"{sys.argv[1]}_bedrmod_processed"
OUTPUT_DIR = INPUT_DIR  # Save embeddings in same directory

FASTA_PATH  = INPUT_DIR / "transcripts_base.fasta"
LABELS_JSON = INPUT_DIR / "labels_m6a.json"
VALID_JSON  = INPUT_DIR / "valid_mask.json"
OUT_PKL     = "rinalmo_embeddings_IVT/embeddings_rinalmo_per_base.pkl"

PRINT_EVERY = 250
SAVE_DTYPE  = np.float16  # Save disk space
MAX_LEN     = 1022        # RiNALMo max length (1024 - CLS - EOS tokens)
CHUNK_SIZE  = 500         # Save every 500 transcripts to avoid OOM


# -----------------------
# Helper functions
# -----------------------
def read_fasta(fasta_path):
    """Read FASTA file and return dictionary of sequences."""
    seqs = {}
    cur = None
    buf = []
    with open(fasta_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur is not None:
                    seqs[cur] = "".join(buf).upper()
                cur = line[1:]
                buf = []
            else:
                buf.append(line)
        if cur is not None:
            seqs[cur] = "".join(buf).upper()
    return seqs


# -----------------------
# Main - Process and Save Incrementally
# -----------------------
def main():

    OUT_DIR = "rinalmo_embeddings_IVT"
    os.makedirs(OUT_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load RiNALMo model
    print("Loading RiNALMo model (giga-v1, 650M params)...")
    model, alphabet = get_pretrained_model(model_name="giga-v1")
    model = model.to(device=device)
    model.eval()
    print("RiNALMo loaded successfully!")
    print(f"Model embedding dimension: 1280")

    # Load data
    print(f"\nLoading FASTA: {FASTA_PATH}")
    seqs = read_fasta(FASTA_PATH)
    print(f"Loaded {len(seqs):,} transcripts")

    print(f"Loading labels: {LABELS_JSON}")
    labels = json.load(open(LABELS_JSON))

    print(f"Loading valid mask: {VALID_JSON}")
    valid = json.load(open(VALID_JSON))

    keys = list(seqs.keys())
    chunk_files = []

    for chunk_start in range(0, len(keys), CHUNK_SIZE):
        chunk_end = min(chunk_start + CHUNK_SIZE, len(keys))
        chunk_keys = keys[chunk_start:chunk_end]
        chunk_data = {}

        print(f"\n{'='*60}")
        print(f"Processing chunk {chunk_start//CHUNK_SIZE + 1}/{(len(keys)-1)//CHUNK_SIZE + 1}")
        print(f"Transcripts {chunk_start+1} to {chunk_end}")
        print(f"{'='*60}")

        t_chunk = time.time()

        for i, tx_id in enumerate(chunk_keys, start=chunk_start+1):
            # Convert T to U for RNA
            seq = seqs[tx_id].upper().replace("T", "U")
            VALID_CHARS = set("AUGCN")
            invalid = set(seq) - VALID_CHARS
            if invalid:
                print(f"  WARNING: Invalid chars {invalid} in {tx_id}, replacing with N")
                seq = "".join(c if c in VALID_CHARS else "N" for c in seq)

            # Get labels and mask
            y = np.asarray(labels[tx_id], dtype=np.int8)
            m = np.asarray(valid[tx_id], dtype=np.int8)

            if len(seq) != len(y) or len(seq) != len(m):
                raise ValueError(f"Length mismatch {tx_id}: seq={len(seq)} y={len(y)} valid={len(m)}")

            if i == 1 or i % PRINT_EVERY == 0:
                print(f"\n[{i:,}/{len(keys):,}] {tx_id}")
                print(f"  Length: {len(seq):,} | m6A sites: {int(y.sum()):,} | N's: {seq.count('N'):,}")

            # Extract embeddings (with chunking for long sequences)
            t0 = time.time()

            if len(seq) > MAX_LEN:
                # Chunk long sequence
                num_chunks = (len(seq) + MAX_LEN - 1) // MAX_LEN
                if i == 1 or i % PRINT_EVERY == 0:
                    print(f"  Chunking into {num_chunks} parts")

                chunks = []
                for chunk_idx in range(0, len(seq), MAX_LEN):
                    chunk = seq[chunk_idx:chunk_idx+MAX_LEN]

                    tokens = torch.tensor(
                        alphabet.batch_tokenize([chunk]),
                        dtype=torch.int64,
                        device=device
                    )

                    with torch.no_grad():
                        outputs = model(tokens)
                        token_embeddings = outputs["representation"]

                    # Remove [CLS] and [EOS] special tokens, convert to float16
                    chunk_embs = token_embeddings[0, 1:-1].cpu().numpy().astype(SAVE_DTYPE)
                    chunks.append(chunk_embs)

                # Concatenate all chunks
                embs = np.concatenate(chunks, axis=0)

            else:
                # Normal processing for short sequences
                tokens = torch.tensor(
                    alphabet.batch_tokenize([seq]),
                    dtype=torch.int64,
                    device=device
                )

                with torch.no_grad():
                    outputs = model(tokens)
                    token_embeddings = outputs["representation"]

                # Remove [CLS] and [EOS] special tokens, convert to float16
                embs = token_embeddings[0, 1:-1].cpu().numpy().astype(SAVE_DTYPE)

            # Verify final shape
            if embs.shape[0] != len(seq):
                print(f"  WARNING: embedding length mismatch! Got {embs.shape[0]}, expected {len(seq)}")

            # Store in chunk dictionary
            chunk_data[tx_id] = {
                "sequence": seq,
                "embeddings": embs,
                "labels_m6a": y,
                "valid_mask": m,
            }

            if i == 1 or i % PRINT_EVERY == 0:
                print(f"  Embedding shape: {embs.shape} | Time: {time.time()-t0:.2f}s")

        # Save this chunk
        chunk_file = f"{OUT_PKL}.chunk{chunk_start//CHUNK_SIZE}"
        print(f"\nSaving chunk to: {chunk_file}")
        with open(chunk_file, "wb") as f:
            pickle.dump(chunk_data, f)
        chunk_files.append(chunk_file)

        size_mb = os.path.getsize(chunk_file) / (1024**2)
        print(f"Chunk saved successfully! ({size_mb:.1f} MB)")
        print(f"Chunk time: {time.time()-t_chunk:.1f}s")

        # Clear memory
        del chunk_data

    print(f"\n{'='*60}")
    print(f"All chunks saved! Now merging...")
    print(f"{'='*60}")

    # Merge all chunks into final file
    final_data = {}
    for chunk_file in chunk_files:
        print(f"Loading {chunk_file}...")
        with open(chunk_file, "rb") as f:
            chunk_data = pickle.load(f)
        final_data.update(chunk_data)
        del chunk_data  # Free memory immediately

    print(f"\nSaving final merged file: {OUT_PKL}")
    with open(OUT_PKL, "wb") as f:
        pickle.dump(final_data, f)

    size_gb = os.path.getsize(OUT_PKL) / (1024**3)
    print(f"Saved successfully! ({size_gb:.2f} GB)")

    # Clean up chunk files
    print("\nCleaning up chunk files...")
    for chunk_file in chunk_files:
        os.remove(chunk_file)

    first = next(iter(final_data.values()))
    print(f"\nExample output:")
    print(f"  Sequence length: {len(first['sequence']):,}")
    print(f"  Embedding shape: {first['embeddings'].shape}")
    print(f"  m6A positives: {int(first['labels_m6a'].sum()):,}")
    print(f"  Embedding dimension: {first['embeddings'].shape[1]}")


if __name__ == "__main__":
    main()
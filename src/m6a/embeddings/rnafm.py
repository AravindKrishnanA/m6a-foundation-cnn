# =============================================================================
# get_embeddings_rnafm.py
# =============================================================================
# Extract per-base RNA-FM embeddings for m6A prediction
# Updated to read from ~/scratch/human_bedrmod_processed/
# =============================================================================

import os, json, pickle, time
from pathlib import Path
import numpy as np
import torch
import fm
import sys


INPUT_DIR = Path.home() / "scratch" / f"{sys.argv[1]}_bedrmod_processed"
OUTPUT_DIR = INPUT_DIR  # Save embeddings in same directory

FASTA_PATH  = INPUT_DIR / "transcripts_base.fasta"
LABELS_JSON = INPUT_DIR / "labels_m6a.json"
VALID_JSON  = INPUT_DIR / "valid_mask.json"
OUT_PKL     = OUTPUT_DIR / "embeddings_rnafm_per_base.pkl"

PRINT_EVERY = 250
SAVE_DTYPE  = np.float16
BATCH_SIZE  = 1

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
# Main
# -----------------------
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Input directory: {INPUT_DIR}")
    print(f"Output directory: {OUTPUT_DIR}\n")
    
    # Check if input files exist
    if not FASTA_PATH.exists():
        raise FileNotFoundError(f"FASTA not found: {FASTA_PATH}")
    if not LABELS_JSON.exists():
        raise FileNotFoundError(f"Labels not found: {LABELS_JSON}")
    if not VALID_JSON.exists():
        raise FileNotFoundError(f"Valid mask not found: {VALID_JSON}")
    
    # Load RNA-FM model
    print("Loading RNA-FM model...")
    model, alphabet = fm.pretrained.rna_fm_t12()
    batch_converter = alphabet.get_batch_converter()
    model = model.to(device)
    model.eval()
    print("RNA-FM loaded successfully!")
    
    # Load data
    print(f"\nLoading FASTA: {FASTA_PATH}")
    seqs = read_fasta(FASTA_PATH)
    print(f"Loaded {len(seqs):,} transcripts")
    
    print(f"Loading labels: {LABELS_JSON}")
    with open(LABELS_JSON) as f:
        labels = json.load(f)
    
    print(f"Loading valid mask: {VALID_JSON}")
    with open(VALID_JSON) as f:
        valid = json.load(f)
    
    # Estimate final size
    avg_len = np.mean([len(s) for s in seqs.values()])
    embedding_dim = 640  # RNA-FM dimension
    estimated_size_gb = (len(seqs) * avg_len * embedding_dim * 2) / (1024**3)  # *2 for float16
    print(f"\nEstimated embedding file size: ~{estimated_size_gb:.2f} GB")
    print(f"(Based on {len(seqs):,} transcripts, avg length {avg_len:.0f})")
    
    # Process in chunks
    MAX_LEN = 1022
    CHUNK_SIZE = 500
    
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
            
            if i % PRINT_EVERY == 0:
                print(f"\n[{i:,}/{len(keys):,}] {tx_id}")
                print(f"  Length: {len(seq):,} | m6A sites: {int(y.sum()):,}")
            
            # Extract embeddings
            t0 = time.time()
            
            if len(seq) > MAX_LEN:
                # Chunk long sequence
                num_chunks = (len(seq) + MAX_LEN - 1) // MAX_LEN
                if i % PRINT_EVERY == 0:
                    print(f"  Chunking into {num_chunks} parts")
                
                chunks = []
                for chunk_idx in range(0, len(seq), MAX_LEN):
                    chunk = seq[chunk_idx:chunk_idx+MAX_LEN]
                    data = [(f"{tx_id}_chunk{chunk_idx}", chunk)]
                    batch_labels, batch_strs, batch_tokens = batch_converter(data)
                    batch_tokens = batch_tokens.to(device)
                    
                    with torch.no_grad():
                        results = model(batch_tokens, repr_layers=[12])
                        token_embeddings = results["representations"][12]
                    
                    chunk_embs = token_embeddings[0, 1:-1].cpu().numpy().astype(SAVE_DTYPE)
                    chunks.append(chunk_embs)
                
                embs = np.concatenate(chunks, axis=0)
            else:
                data = [(tx_id, seq)]
                batch_labels, batch_strs, batch_tokens = batch_converter(data)
                batch_tokens = batch_tokens.to(device)
                
                with torch.no_grad():
                    results = model(batch_tokens, repr_layers=[12])
                    token_embeddings = results["representations"][12]
                
                embs = token_embeddings[0, 1:-1].cpu().numpy().astype(SAVE_DTYPE)
            
            if embs.shape[0] != len(seq):
                print(f"  WARNING: embedding length mismatch! Got {embs.shape[0]}, expected {len(seq)}")
            
            chunk_data[tx_id] = {
                "sequence": seq,
                "embeddings": embs,
                "labels_m6a": y,
                "valid_mask": m,
            }
            
            if i % PRINT_EVERY == 0:
                print(f"  Embedding shape: {embs.shape} | Time: {time.time()-t0:.2f}s")
        
        # Save chunk
        chunk_file = f"{OUT_PKL}.chunk{chunk_start//CHUNK_SIZE}"
        print(f"\nSaving chunk to: {chunk_file}")
        with open(chunk_file, "wb") as f:
            pickle.dump(chunk_data, f)
        chunk_files.append(chunk_file)
        
        size_mb = os.path.getsize(chunk_file) / (1024**2)
        print(f"Chunk saved! ({size_mb:.1f} MB, {time.time()-t_chunk:.1f}s)")
        
        del chunk_data
    
    # Merge chunks
    print(f"\n{'='*60}")
    print(f"Merging {len(chunk_files)} chunks...")
    print(f"{'='*60}")
    
    final_data = {}
    for chunk_file in chunk_files:
        print(f"Loading {Path(chunk_file).name}...")
        with open(chunk_file, "rb") as f:
            chunk_data = pickle.load(f)
        final_data.update(chunk_data)
        del chunk_data
    
    print(f"\nSaving final file: {OUT_PKL}")
    with open(OUT_PKL, "wb") as f:
        pickle.dump(final_data, f)
    
    size_gb = os.path.getsize(OUT_PKL) / (1024**3)
    print(f"Saved successfully! ({size_gb:.2f} GB)")
    
    # Clean up chunks
    # print("\nCleaning up chunk files...")
    # for chunk_file in chunk_files:
    #     os.remove(chunk_file)
    #     print(f"  Removed {Path(chunk_file).name}")
    
    # Summary
    first = next(iter(final_data.values()))
    print(f"\n{'='*60}")
    print("DONE!")
    print(f"{'='*60}")
    print(f"Total transcripts: {len(final_data):,}")
    print(f"Example output:")
    print(f"  Sequence length: {len(first['sequence']):,}")
    print(f"  Embedding shape: {first['embeddings'].shape}")
    print(f"  m6A positives: {int(first['labels_m6a'].sum()):,}")
    print(f"  Embedding dimension: {first['embeddings'].shape[1]}")
    print(f"\nOutput saved to: {OUT_PKL}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

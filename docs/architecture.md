# Architecture

```
                                        ┌──────────────────────────────────────────┐
Transcript (cDNA, T→U)  ──────────────► │ Foundation Model (RiNALMo/RNA-FM/BBERT)  │
                              │         └──────────────────────────────────────────┘
                              │                 │ per-base emb (D = 1280 / 640 / 768)
                              │                 ▼
                              │         ┌──────────────────────┐
                              │         │ Linear → ReLU → Drop │   D → proj_dim (256 / 128 / 128)
                              │         └──────────────────────┘
                              │                 │
                              │                 │
                              ▼                 │
                ┌──────────────────────────┐    │
                │ Local context (33 or 37) │    │
                │  • codon phase    (3)    │    │
                │  • nucleotide id  (5)    │    │
                │  • 5-mer one-hot (25)    │    │
                │  • RNAfold (+4, optional)│    │
                └──────────────────────────┘    │
                              │                 │
                              ▼                 │
                ┌──────────────────────────┐    │
                │ Linear → ReLU → Drop      │   33/37 → 32
                └──────────────────────────┘    │
                              │                 │
                              └────────┬────────┘
                                       ▼
                                  concat (160 or 288)
                                       │
                                       ▼
                ┌──────────────────────────────────────────────┐
                │ 4× [Conv1D(k=7, 64ch) → ReLU → BN → Drop(0.3)]│
                └──────────────────────────────────────────────┘
                                       │
                                       ▼
                              Conv1D(1)  →  sigmoid
                                       │
                                       ▼
                       per-adenosine modification probability
```

## Why this shape

- **Foundation embeddings** carry context that the local 5-mer can't —
  splice-site proximity, codon usage, structural accessibility (implicitly,
  for RiNALMo). The CNN doesn't need to learn long-range grammar from scratch.
- **Local context** is concatenated explicitly so the CNN sees an
  unambiguous codon-phase signal, since DRACH preference varies by reading-
  frame position and the foundation model does not encode that uniformly.
- **Kernel-7 × 4 layers** gives a theoretical receptive field ≈ 25
  nucleotides — wide enough to cover the DRACH motif plus immediate flanks.
- **Per-adenosine head** + a `valid_mask` on adenosine positions means loss
  and metrics are computed only at biologically valid candidate sites; the
  ~75% of positions that are not adenosines never contribute gradient.

## Why Focal Loss + Balanced Transcript Sampler

m6A sites are rare (single-digit % of adenosines under unperturbed
conditions, much rarer under WTAP-knockdown / STM2457). With BCE on raw
positions, the model converges to "predict 0 everywhere" at 99%+ accuracy
and near-zero recall.

- **Balanced Transcript Sampler** keeps all positive transcripts and
  downsamples negative transcripts to 10:1, weighted by adenosine count so
  short transcripts don't dominate.
- **Focal Loss** (γ=2) further down-weights easy negatives at the position
  level, redirecting gradient to ambiguous adenosines.

Both together restore meaningful Precision / Recall numbers without sacrificing
calibration.

## Why a separate `_rnafold` arm rather than a runtime switch

The RNAfold features are precomputed once (`m6a.data.rnafold_features`) and
augmented into the embedding chunks. Loading a RNAfold-augmented chunk has
`embed.shape[-1] = 644` instead of `640`, so the model's input projection
must be sized accordingly. Rather than dynamically reshaping at training
time, the two arms are explicit (`train_rnafm.py` vs `train_rnafm_rnafold.py`)
to make the ablation legible.

## Modularity

The CNN head is decoupled from the embedding source. Swapping in a new
foundation model requires only:

1. A new extractor in `src/m6a/embeddings/`.
2. Setting `embed_dim` and `proj_dim` in the corresponding config / trainer.
3. Re-training the CNN backbone (no other code changes).

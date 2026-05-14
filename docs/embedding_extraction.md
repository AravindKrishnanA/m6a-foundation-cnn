# Embedding extraction

Per-base embeddings are extracted once per (backbone × condition) and cached
as chunked pickle files. The downstream trainer lazy-loads chunks with an
LRU cache to keep memory bounded.

| Backbone | Module | Dim | Pretrained source |
|---|---|---|---|
| RiNALMo | `m6a.embeddings.rinalmo` | 1280 | <https://github.com/lbcb-sci/RiNALMo> (install from source) |
| RNA-FM | `m6a.embeddings.rnafm` | 640 | `pip install fair-esm`, then `fm.pretrained.rna_fm_t12()` |
| BiRNA-BERT | `m6a.embeddings.birnabert` | 768 | HuggingFace `AutoModelForMaskedLM` |

## Output format

Each chunk is a pickle of:

```python
{
    transcript_id: {
        "sequence":   str,         # cDNA, T→U converted
        "embeddings": np.ndarray,  # (L, embed_dim), float16 to save disk
        "labels_m6a": np.ndarray,  # (L,), 0/1 binary
        "valid_mask": np.ndarray,  # (L,), 1 = adenosine
    },
    ...
}
```

Default `CHUNK_SIZE = 500` transcripts per file.

## Disk footprint

For the human transcriptome at the conditions used in the paper:

| Condition | RiNALMo | RNA-FM | BiRNA-BERT |
|---|---|---|---|
| IVT | ~178 GB | ~110 GB | ~140 GB |
| WTAP | ~242 GB | (TODO) | – |
| STM2457 | ~284 GB | (TODO) | – |

These are not committed to git (see `.gitignore`).

## Sequence-length cap

All three foundation models have a position-encoding cap. The extractors
respect each model's limit and either truncate or window long transcripts:

- RiNALMo: `MAX_LEN = 1022`
- RNA-FM: `MAX_LEN = 1024`
- BiRNA-BERT: `MAX_LEN = 1024` (extensible via `alibi_starting_size`)

For transcripts longer than `MAX_LEN`, the current scripts truncate. A sliding-
window strategy with overlap-stitching is on the roadmap.

## Optional: ViennaRNA structural augmentation

`src/m6a/data/rnafold_features.py` post-processes RNA-FM chunks (in place,
non-destructively, writing `*_struct` siblings) and appends 4 dims per
position:

1. `unpaired_prob` — base-pair probability from ViennaRNA partition function
2. `is_hairpin_loop` — `'.'` inside a hairpin in dot-bracket notation
3. `is_stem` — `'('` or `')'`
4. `mfe_norm` — MFE of an 80-bp window centred at the position, normalised by window length

Run as:

```bash
python -m m6a.data.rnafold_features --workers 8
```

Used only by the RNAfold ablation arm (Figure 4). RiNALMo embeddings are
*not* augmented — the pretraining scale is large enough that explicit
structural features are redundant (see paper Section "Effect of RNA Secondary
Structure Features").

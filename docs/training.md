# Training

## Current entry points

Each backbone has its own self-contained trainer (model + sampler + loss +
train loop in one file). All four share the same architecture pattern:

```
[FoundationModel emb (D)] ──┐
                            ├── concat ── 4× Conv1D(k=7, 64ch, ReLU, BN, Drop) ── Conv1D(1) ── sigmoid
[Context (33 or 37)] ───────┘
```

| Trainer | Backbone | embed_dim | proj_dim | context_dim |
|---|---|---|---|---|
| `m6a.training.train_rinalmo` | RiNALMo | 1280 | 256 | 33 |
| `m6a.training.train_rnafm` | RNA-FM | 640 | 128 | 33 |
| `m6a.training.train_rnafm_rnafold` | RNA-FM | 640 | 128 | 37 |
| `m6a.training.train_birnabert` | BiRNA-BERT | 768 | 128 | 33 |

All four use:

- **Loss**: Focal Loss (`α=0.25` for RNA-FM/BiRNA-BERT, `α=0.75` for RiNALMo;
  `γ=2.0` everywhere)
- **Sampler**: `BalancedTranscriptSampler` — keeps every positive transcript,
  downsamples negatives to a 10:1 neg:pos ratio at the adenosine level,
  weights negative-transcript sampling by adenosine count to avoid biasing
  towards short transcripts
- **Optimiser**: Adam, `lr=1e-3`, `ReduceLROnPlateau`
- **AMP**: enabled
- **Epochs**: 30 (RNA-FM, BiRNA-BERT), or until early stop on val AUPRC for RiNALMo
- **Threshold**: PR-curve sweep on the val set, pick the threshold that
  maximises F1; report all metrics at that threshold on the test set

## How to launch

```bash
# Direct (assumes you're in the repo root and embeddings are in CWD-relative paths)
python -m m6a.training.train_rinalmo
python -m m6a.training.train_rnafm
python -m m6a.training.train_rnafm_rnafold
python -m m6a.training.train_birnabert

# SLURM (templates)
sbatch scripts/slurm/rinalmo_pipeline.sh
sbatch scripts/slurm/rnafm_pipeline.sh
sbatch scripts/slurm/birnabert_pipeline.sh
```

Each trainer writes:

- `m6a_predictor_<backbone>_cnn[_<variant>].pth` — best-val-AUPRC checkpoint
- `<backbone>_cnn_results[_<variant>].json` — final test metrics + threshold

## Configs

`configs/*.yaml` define the **target schema** for the planned unified trainer.
Today, the per-backbone scripts hardcode equivalent constants at the top.
When the unified `m6a.training.train --config configs/...yaml` driver lands
(see Roadmap in README), those YAMLs become the single source of truth.

## Cross-condition evaluation

Two scripts evaluate an IVT-trained model on the perturbed conditions
without retraining:

- `scripts/06_cross_evaluate_rinalmo.py` — RiNALMo IVT → STM2457
- `scripts/06_cross_generalization_check_rnafm.py` — RNA-FM IVT → WTAP/STM

These use the **same** PR threshold tuned on the IVT validation set (no
re-tuning on the new condition's data) to avoid optimistic leakage.

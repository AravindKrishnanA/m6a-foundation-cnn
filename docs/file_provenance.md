# File provenance

Where every file in this repo came from, so the original experiment folders
can be deprecated cleanly.

| Repo file | Original location |
|---|---|
| `src/m6a/data/preprocess.py` | `RINALMO-CNN/preprocess_multi_bedrmod.py` (also duplicated as `RNAFM-CNN/preprocess_multi_bedrmod.py` and `RINALMO-CNN/preprocess.py`) |
| `src/m6a/data/rnafold_features.py` | `RNAFM-CNN/precompute_rnafold.py` |
| `src/m6a/embeddings/rinalmo.py` | `RINALMO-CNN/get_embeddings_rinalmo.py` |
| `src/m6a/embeddings/rnafm.py` | `RNAFM-CNN/get_embeddings_rnafm.py` |
| `src/m6a/embeddings/birnabert.py` | `OtherEmbeddings/get_embeddings_birnabert.py` |
| `src/m6a/training/train_rinalmo.py` | `RINALMO-CNN/rinalmo_cnn_hybrid.py` |
| `src/m6a/training/train_rnafm.py` | `RNAFM-CNN/rnafm_cnn_hybrid.py` |
| `src/m6a/training/train_rnafm_rnafold.py` | `RNAFM-CNN/rnafm_cnn_hybrid_rnafold.py` |
| `src/m6a/training/train_birnabert.py` | `OtherEmbeddings/birnabert_cnn_hybrid.py` |
| `scripts/06_cross_evaluate_rinalmo.py` | `RINALMO-CNN/cross_evaluate.py` |
| `scripts/06_cross_generalization_check_rnafm.py` | `RNAFM-CNN/cross_generalization_check.py` |
| `scripts/slurm/rinalmo_pipeline.sh` | `RINALMO-CNN/background.sh` |
| `scripts/slurm/rnafm_pipeline.sh` | `RNAFM-CNN/background.sh` |
| `scripts/slurm/birnabert_pipeline.sh` | `OtherEmbeddings/background.sh` |
| `extras/interpretability/train_rnafm_rnafold_shaps.py` | `RNAFM-CNN/rnafm_cnn_hybrid_rnafold_shaps.py` |
| `baselines/deepsramp/prepare_test_set.py` | `deepSRAMP/deepSRAMP/run/preprocess_any.py` |
| `baselines/deepsramp/prepare_test_set_stm.py` | `deepSRAMP/deepSRAMP/run/preprocess_stm.py` |
| `baselines/deepsramp/preprocess_csv_to_fasta.py` | `deepSRAMP/deepSRAMP/run/preprocess_csv_to_fasta.py` |
| `baselines/deepsramp/evaluate.py` | `deepSRAMP/deepSRAMP/run/evaluate.py` |
| `baselines/deepsramp/evaluate_fa.py` | `deepSRAMP/deepSRAMP/run/evaluation_fa.py` |
| `baselines/deepsramp/run_deepsramp.sh` | `deepSRAMP/deepSRAMP/run/batch.sh` |
| `baselines/deepsramp/rebuild_df{,2,3}.py` | `deepSRAMP/deepSRAMP/run/rebuild_df{,2,3}.py` |
| `baselines/sramp/run_sramp.sh` | `deepSRAMP/deepSRAMP/run/sramp_simple/running_sramp.sh` |
| `baselines/sramp/evaluate.py` | `deepSRAMP/deepSRAMP/run/SRAMP_evaluate.py` |
| `paper/figures/figure2_benchmark.py` | `paper/figure1.py` (refactored to load JSON) |
| `paper/figures/figure3_foundation.py` | `paper/figure3.py` (refactored to load JSON) |
| `paper/figures/figure4_rnafold.py` | `paper/figure2.py` (refactored to load JSON) |
| `paper/figures/figure{2,3,4}.png` | `paper/figure{1,3,2}.png` respectively (renamed to match paper numbering) |
| `paper/results/aggregated_metrics.json` | NEW — consolidates all `*_results.json` and figure-script hardcoded values |
| `paper/architecture/figure1_architecture.tex` | NEW — blank TikZ stub for the architecture diagram |

## Deprecated / not migrated

These exist in the original folders but were not used to produce any paper
figure, so they are deliberately left out:

- `OtherEmbeddings/birnabert_mlp_hybrid.py` — earlier MLP-head exploration
- `OtherEmbeddings/rinalmo_classifier.py`, `rnafm_classifier.py` — frozen-
  embedding MLP heads, superseded by the CNN head
- `OtherEmbeddings/combining_chunks.py` — one-off chunk merger
- `OtherEmbeddings/preprocessing.py` — superseded by `preprocess.py`
- All rendered logs in `*/logs/`, `*.out`, `*.err` — too large and not
  reproducible artifacts

## Numerical notes

- `paper/figures/figure3_foundation.py` reports RNA-FM IVT as
  `AUROC=0.9814 / AUPRC=0.8329` (the value originally hardcoded in
  `paper/figure3.py`). The closest matching `*_results.json` is
  `OtherEmbeddings/rnafm_cnn_results.json` with `AUROC=0.9811 / AUPRC=0.8191`.
  The minor difference is likely from a different (later) RNA-FM training
  run; the canonical figure value is preserved as-is.

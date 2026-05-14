# m6a-foundation-cnn

Foundation-model + CNN framework for nucleotide-resolution N6-methyladenosine
(m6A) site prediction in eukaryotic mRNA, trained on multi-condition
[Sci-ModoM](https://scimodom.dieterichlab.org/) data: in-vitro transcribed RNA
(IVT), WTAP-knockdown HeLa, and STM2457-treated HEK293T.

> **Status: work in progress.** This repository organises the code that
> produced the paper. It is functional but still in active cleanup. See
> [Roadmap](#roadmap) for what's coming and known gaps.

## What's in here

```
m6a-foundation-cnn/
├── src/m6a/                # importable package (data, embeddings, models, losses, training, evaluation, utils)
├── scripts/                # CLI entry points + SLURM templates
├── configs/                # YAML configs per experiment (one per backbone × condition)
├── baselines/              # SRAMP and deepSRAMP harness used for paper Figure 2
├── extras/interpretability # GradientSHAP variant of the RNA-FM trainer (not in any paper figure)
├── paper/
│   ├── results/aggregated_metrics.json   # SINGLE source of truth for all figure numbers
│   ├── figures/            # figure2/3/4 reproduction scripts + rendered PNGs
│   └── architecture/       # Figure 1 source (TikZ stub + PNG)
├── docs/                   # how-to: data prep, embedding extraction, training, reproduction
└── tests/                  # smoke tests on tiny fixtures
```

## Quickstart

```bash
# 1. Environment (CUDA 12.1 example)
conda env create -f environment.yml
conda activate m6a
pip install -r requirements.txt
# RiNALMo: install from upstream — see docs/embedding_extraction.md

# 2. Reproduce all paper figures from cached metrics (no GPU needed)
python paper/figures/figure2_benchmark.py
python paper/figures/figure3_foundation.py
python paper/figures/figure4_rnafold.py
```

## Reproducing the paper end-to-end

The full pipeline takes ~700 GB of disk and several GPU-days per condition.

```bash
# (a) Preprocess Sci-ModoM bedRMod → transcript-space labels
python -m m6a.data.preprocess  # see configs/*.yaml for paths

# (b) Extract per-base foundation-model embeddings (run per backbone)
python -m m6a.embeddings.rinalmo
python -m m6a.embeddings.rnafm
python -m m6a.embeddings.birnabert

# (c) (Optional) Augment RNA-FM chunks with ViennaRNA structural features
python -m m6a.data.rnafold_features --workers 8

# (d) Train (current entry points are per-backbone scripts)
python -m m6a.training.train_rinalmo
python -m m6a.training.train_rnafm           # baseline
python -m m6a.training.train_rnafm_rnafold   # +RNAfold ablation arm
python -m m6a.training.train_birnabert
```

Each trainer writes a `*_results.json` with AUROC / AUPRC / F1 / Precision /
Recall plus the optimal PR-sweep threshold. To roll those into
`paper/results/aggregated_metrics.json`, edit the JSON manually for now (the
auto-aggregator script is on the roadmap).

## Distribution of large artifacts

> 🚧 **Not yet set up** — coming next iteration.

The trained checkpoints (`m6a_predictor_*_cnn.pth`) and per-base embedding
caches (~700 GB across IVT/WTAP/STM2457) are too large for git and are
excluded by `.gitignore`. They will be released via Zenodo / HuggingFace Hub
once the repo is stable. In the interim, contact the maintainer for access.

## Baselines (SRAMP, deepSRAMP)

`baselines/` contains the harness used to run the upstream
[deepSRAMP](https://github.com/cuiqing-cookie/deepSRAMP) and
[SRAMP](http://www.cuilab.cn/sramp) tools on identical test sets. Both rely on
external software (BLAST, MUSCLE, Perl, R) — see `baselines/README.md` for
install notes.

## Roadmap

- [ ] **Unified trainer**: collapse `train_rinalmo.py`, `train_rnafm.py`,
      `train_rnafm_rnafold.py`, `train_birnabert.py` into a single
      `m6a.training.train` driven by `configs/*.yaml`. The four scripts
      currently share ~80% of their code.
- [ ] **Extract shared modules**: `BalancedTranscriptSampler`, `FocalLoss`,
      and the context-feature builder are duplicated across trainers; pull
      them into `src/m6a/{data,losses}` and have trainers import.
- [ ] **Auto-aggregator** for `paper/results/aggregated_metrics.json` that
      walks all `*_results.json` files and merges them.
- [ ] **Checkpoint + embedding distribution** via Zenodo / HuggingFace Hub.
- [ ] **Figure 1 source**: replace `paper/architecture/figure1_architecture.tex`
      stub with the real architecture diagram.
- [ ] **Smoke tests** under `tests/` covering preprocessing, context features,
      focal loss, and sampler on tiny fixtures.

## Citation

```bibtex
% TODO: add BibTeX once the paper is preprinted / published
```

## Repository layout, in detail

| Path | Purpose |
|---|---|
| `src/m6a/data/preprocess.py` | Sci-ModoM bedRMod → Ensembl 110 GTF/cDNA, IntervalTree exon mapping |
| `src/m6a/data/rnafold_features.py` | ViennaRNA 4-dim per-position structural features (sliding window) |
| `src/m6a/embeddings/{rinalmo,rnafm,birnabert}.py` | Per-base embedding extraction, chunked pickle output |
| `src/m6a/training/train_rinalmo.py` | RiNALMo + CNN trainer (model + sampler + loss + train loop, self-contained) |
| `src/m6a/training/train_rnafm.py` | RNA-FM + CNN trainer, no RNAfold |
| `src/m6a/training/train_rnafm_rnafold.py` | RNA-FM + CNN trainer with +4 ViennaRNA dims |
| `src/m6a/training/train_birnabert.py` | BiRNA-BERT + CNN trainer |
| `scripts/06_cross_evaluate_rinalmo.py` | IVT-trained RiNALMo model evaluated on STM2457 (cross-condition) |
| `scripts/06_cross_generalization_check_rnafm.py` | Same idea for RNA-FM |
| `scripts/slurm/*.sh` | SLURM job templates for the cluster |
| `baselines/deepsramp/` | Test-set prep, runner, evaluator for upstream deepSRAMP |
| `baselines/sramp/` | Runner + evaluator for upstream SRAMP |
| `paper/results/aggregated_metrics.json` | All figure numbers in one place |
| `paper/figures/figure{2,3,4}_*.py` | Reproduce paper figures from the JSON |
| `extras/interpretability/train_rnafm_rnafold_shaps.py` | GradientSHAP attribution variant (unused in paper, kept for future work) |

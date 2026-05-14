# Reproducing paper figures

All figure scripts read from `paper/results/aggregated_metrics.json` — no
training, no GPU, no embeddings required.

```bash
python paper/figures/figure2_benchmark.py     # SRAMP / deepSRAMP / RNA-FM+CNN / RiNALMo+CNN × 3 conditions
python paper/figures/figure3_foundation.py    # BiRNA-BERT / RNA-FM / RiNALMo on IVT
python paper/figures/figure4_rnafold.py       # RNA-FM ± ViennaRNA features × 3 conditions
```

Each writes its PNG into `paper/figures/figure{2,3,4}.png` at 300 DPI.

## Figure 1 (architecture)

Currently rendered externally — see `paper/architecture/README.md`. The blank
TikZ stub at `paper/architecture/figure1_architecture.tex` is provided in case
you want to commit a vector source.

## Updating the metrics

If you re-train and want the figures to reflect new numbers, edit
`paper/results/aggregated_metrics.json` directly. The structure is documented
inline at the top of the file. An auto-aggregator that walks all
`*_results.json` files is planned (see README Roadmap).

# Baselines

Harness around the upstream **SRAMP** and **deepSRAMP** tools, used to produce
the SRAMP / deepSRAMP rows in paper Figure 2.

This directory contains *only* the wrapper scripts (test-set preparation, batch
runners, evaluation). The model weights and inference code for both tools live
in their original repositories — install separately.

## deepSRAMP

Upstream: <https://github.com/cuiqing-cookie/deepSRAMP>

Required system tools: `blast+`, `muscle`, `bedtools` (all available via
`bioconda`, included in `environment.yml`).

```bash
# 1. Install upstream (one time)
git clone https://github.com/cuiqing-cookie/deepSRAMP.git
cd deepSRAMP && pip install -e .

# 2. Build a test set from a Sci-ModoM bedRMod file
python baselines/deepsramp/prepare_test_set.py        # for IVT / WTAP
python baselines/deepsramp/prepare_test_set_stm.py    # for STM2457

# 3. Run inference (SLURM template)
sbatch baselines/deepsramp/run_deepsramp.sh

# 4. Evaluate
python baselines/deepsramp/evaluate.py        # IVT / WTAP
python baselines/deepsramp/evaluate_fa.py     # STM2457
```

Outputs `deepsramp_preds_<CONDITION>_test.csv` with columns
`[grp, trans, pos, label, cds, splice, length, min, max, seq, refseq, pred]`.

## SRAMP

Upstream: <http://www.cuilab.cn/sramp> (Perl + R wrapper, 2016)

Required system tools: `perl`, `R` with `randomForest` and `class` packages.

```bash
# Install upstream SRAMP per its README, then point run_sramp.sh at it

# Run on a query FASTA (batched over the cluster)
sbatch baselines/sramp/run_sramp.sh

# Aggregate batch outputs and compute metrics
python baselines/sramp/evaluate.py
# -> writes benchmark_results.csv
```

## Test-set parity with the proposed model

Both wrappers consume the **same** test transcripts as the proposed
RiNALMo+CNN / RNA-FM+CNN models. `prepare_test_set.py` reads the chunked
RiNALMo embedding files and uses the held-out transcripts from there as the
SRAMP/deepSRAMP query FASTA — guaranteeing all methods in Figure 2 are scored
on identical adenosine positions.

## Caveats

- deepSRAMP's inference relies on BLAST against `hg38_mature` — large download
  (~2 GB). See upstream README for setup.
- SRAMP's R-based scoring is single-threaded; expect long runtimes. The
  `run_sramp.sh` template splits the input FASTA across SLURM array tasks.
- Neither tool produces well-calibrated probabilities, so all evaluators sweep
  for the threshold that maximises MCC (SRAMP) or F1 (deepSRAMP) before
  reporting Precision/Recall/F1.

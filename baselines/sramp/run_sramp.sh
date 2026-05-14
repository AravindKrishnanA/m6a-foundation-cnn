#!/bin/sh
#SBATCH -N 1
#SBATCH --partition=batch
#SBATCH -n 4
#SBATCH --mem=60G
#SBATCH -t 24:00:00
#SBATCH -o logs/SRAMP-%j.out

# run_sramp_batches.sh — runs SRAMP on all batches produced by split_fasta.py

BATCH_DIR="../queries/sramp_batches"
OUT_DIR="../results/sramp_results"
SRAMP_SCRIPT="runsramp.pl"   # update this path if runsramp.pl is elsewhere
MODE="full"                   # change to "mature" if needed

module load r/4.5.1-iikl        # load R so Rscript is available

mkdir -p "$OUT_DIR"

BATCHES=("$BATCH_DIR"/batch_*.fa)
TOTAL=${#BATCHES[@]}
SUCCESS=0
FAIL=0

echo "========================================="
echo "  SRAMP Batch Runner"
echo "  Batches found : $TOTAL"
echo "  Mode          : $MODE"
echo "  Output dir    : $OUT_DIR"
echo "========================================="

for INFILE in "${BATCHES[@]}"; do
    BASENAME=$(basename "$INFILE" .fa)
    OUTFILE="$OUT_DIR/${BASENAME}_results.txt"

    echo ""
    echo "[$(date '+%H:%M:%S')] Processing $BASENAME ..."

    perl "$SRAMP_SCRIPT" "$INFILE" "$OUTFILE" "$MODE"

    if [ $? -eq 0 ]; then
        echo "Done $OUTFILE"
        ((SUCCESS++))
    else
        echo "FAILED on $BASENAME"
        ((FAIL++))
    fi
done

echo "DONE"
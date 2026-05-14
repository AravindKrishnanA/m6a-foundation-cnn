#!/bin/sh
#SBATCH -N 1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH -n 4
#SBATCH --mem=100G
#SBATCH -t 24:00:00
#SBATCH -o logs/deepSRAMP-%j.out


module load python/3.11
module load bedtools2/2.31.1-i526
source ../../../new-env/bin/activate

cd /users/aiyer51/data/aiyer51/RNAmod/scimodom/deepSRAMP/deepSRAMP/run

#python -u preprocess_csv_to_fasta.py
#python -u preprocess_fasta_to_df.py
#python -u rebuild_df2.py
#python -u rebuild_df3.py
# deepsramp predict \
#   --fasta queries/IVT_query_dna_250.fa \
#   --db ../db/hg38_mature \
#   --blast /users/aiyer51/data/aiyer51/RNAmod/scimodom/deepSRAMP/deepSRAMP/ncbi-blast-2.17.0+/bin \
#   --model ../models/full_400_mature.model \
#   --out deepsramp_preds_250.csv


# Step 1: Generate the FASTA
python -u preprocess_any.py

# Step 2: Run deepSRAMP on the 500-query FASTA
deepsramp predict \
  --fasta queries/WTAP_query_test_split.fa \
  --db ../db/hg38_mature \
  --blast /users/aiyer51/data/aiyer51/RNAmod/scimodom/deepSRAMP/deepSRAMP/ncbi-blast-2.17.0+/bin \
  --model ../models/full_400_mature.model \
  --out deepsramp_preds_WTAP_test.csv


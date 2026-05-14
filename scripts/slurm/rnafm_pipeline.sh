#!/bin/sh
#SBATCH -N 1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH --mem=180G
#SBATCH -t 24:00:00
#SBATCH -o logs/xrnafm%j.out


module load python/3.11

source /users/aiyer51/data/aiyer51/RNAmod/scimodom/new-env/bin/activate

#pip install torch
#pip install logomaker
cd /users/aiyer51/data/aiyer51/RNAmod/scimodom/RNAFM-CNN

#python -u get_embeddings_full.py

#python -u preprocessing.py
#python -u get_embeddings_rnafm.py
#python -u get_embeddings_rinalmo.py
#python -u rnafm_classifier.py
#python -u diagnosis.py
#python -u combining_chunks.py
#python -u rnafm_cnn_hybrid.py
#python -u get_embeddings_birnabert.py
#python -u birnabert_cnn_hybrid.py
#python -u birnabert_mlp_hybrid.py

#python -u preprocess_multi_bedrmod.py
# python -u preprocess_multi_bedrmod.py "STM2457_treated_HEK293T"
# python -u preprocess_multi_bedrmod.py "WTAP_knockdown_HeLA"
#python -u preprocess_multi_bedrmod.py "IVT_RNA"

# echo "one down"

# python -u get_embeddings_rnafm.py "STM2457_treated_HEK293T"
# # python -u get_embeddings_rnafm.py "WTAP_knockdown_HeLA"
#python -u get_embeddings_rnafm.py "IVT_RNA"

# echo "two down"

#python -u precompute_rnafold.py WTAP_knockdown_HeLA --window 80 --workers 8 --max_chunks 32
#python -u precompute_rnafold.py IVT_RNA --window 80 --workers 8 --max_chunks 32

# echo "three down"


python -u rnafm_cnn_hybrid_rnafold_shaps.py "IVT_RNA" "0"

# echo "that was without rnafold"

python -u rnafm_cnn_hybrid_rnafold.py "IVT_RNA" "1"

#python -u precompute_rnafold.py IVT_RNA --window 80 --workers 8
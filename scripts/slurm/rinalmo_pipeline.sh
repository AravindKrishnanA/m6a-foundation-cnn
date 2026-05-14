#!/bin/sh
#SBATCH -N 1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH --mem=180G
#SBATCH -t 24:00:00
#SBATCH -o logs/rinalmo%j.out


module load python/3.11


source ../new-env/bin/activate

#pip install logomaker
cd /users/aiyer51/data/aiyer51/RNAmod/scimodom/RINALMO-CNN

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
#python -u preprocess.py
#python -u cross_evaluate.py


python -u get_embeddings_rinalmo.py "IVT_RNA"
#python -u rinalmo_cnn_hybrid.py
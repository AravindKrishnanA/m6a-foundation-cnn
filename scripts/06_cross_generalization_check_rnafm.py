# evaluate_generalization.py
import torch, pickle, json, glob
import numpy as np
import os
from pathlib import Path
import sys
from torch.utils.data import DataLoader
from rnafm_cnn_hybrid import (
    RNAFM_CNN_Predictor, RNAFM_CNN_Dataset,
    collate_rnafm_cnn, evaluate, load_embeddings_from_chunks
)

def run_generalization_eval(
    checkpoint_path: str,
    new_embedding_pattern: str,   # your other dataset's .pkl.chunk* files
    output_json: str = "generalization_results.json"
):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load checkpoint
    ckpt = torch.load(checkpoint_path, map_location=device)
    hp = ckpt['hyperparameters']
    threshold = ckpt['optimal_threshold']
    
    model = RNAFM_CNN_Predictor(
        rnafm_dim=hp['rnafm_dim'],
        rnafm_proj_dim=hp['rnafm_proj_dim'],
        context_dim=hp['context_dim'],
        context_proj_dim=hp['context_proj_dim'],
        hidden=hp['hidden'],
        depth=hp['depth'],
        kernel_size=hp['kernel_size'],
        dropout=hp['dropout'],
        fusion_mode=hp.get('fusion_mode', 'concat')
    ).to(device)
    
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print(f"Loaded model (val AUPRC at training: {ckpt['best_val_auprc']:.4f})")
    print(f"  Using threshold: {threshold:.4f}")
    
    # Load new dataset
    new_embeddings = load_embeddings_from_chunks(new_embedding_pattern)
    all_tx = list(new_embeddings.keys())
    
    new_dataset = RNAFM_CNN_Dataset(new_embeddings, all_tx)
    new_loader  = DataLoader(new_dataset, batch_size=32, shuffle=False,
                             collate_fn=collate_rnafm_cnn, num_workers=4)
    
    # Evaluate — no threshold retuning (that would be cheating)
    metrics = evaluate(model, new_loader, device, threshold=threshold)
    
    print(f"\nGeneralization Results on NEW dataset:")
    print(f"  n_eval:    {metrics['n_eval']:,}")
    print(f"  AUROC:     {metrics['auroc']:.4f}")
    print(f"  AUPRC:     {metrics['auprc']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1:        {metrics['f1']:.4f}")
    
    with open(output_json, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved to {output_json}")
    return metrics

INPUT_PATH= Path.home() / "scratch" / f"{sys.argv[1]}_bedrmod_processed"

if __name__ == "__main__":
    run_generalization_eval(
        checkpoint_path="m6a_predictor_rnafm_cnn.pth",
        new_embedding_pattern="/users/aiyer51/scratch/STM2457_treated_HEK293T_bedrmod_processed/embeddings*.chunk*"
    )

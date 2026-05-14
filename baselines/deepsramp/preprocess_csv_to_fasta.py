import pandas as pd

mol = pd.read_csv("/users/aiyer51/data/aiyer51/RNAmod/scimodom/IVT_RNA/IVT_RNA_derived_from_HEK293T_cells_with_GLORI_treatment_2_molecules.csv") 
with open("queries/IVT_query.fa", "w") as f:
    for tid, seq in zip(mol["transcript_id"], mol["seq_raw"]):
        if isinstance(seq, str) and len(seq) > 0:
            f.write(f">{tid}\n{seq}\n")
print("Wrote query.fa with", (mol["seq_raw"].astype(str).str.len()>0).sum(), "records")
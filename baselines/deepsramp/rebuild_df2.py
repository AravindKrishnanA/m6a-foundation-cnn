from Bio import SeqIO
import pandas as pd

records = list(SeqIO.parse("hg38_mature_recovered.fa", "fasta"))

# Check actual header format
print(records[0].id)          # e.g., gnl|BL_ORD_ID|0 or ENST...
print(records[0].description) # full header — Ensembl ID might be here

df = pd.DataFrame({
    "id": [r.description.split()[0] for r in records],  # adjust if needed
    "sequence": [str(r.seq) for r in records]
})
df = df.set_index("id")
print(df.index[:3])  # verify Ensembl IDs appear
df.to_pickle("../database/hg38_mature.df")

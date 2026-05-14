import pandas as pd

df = pd.read_csv(
    "hg38_mature_seqs.tsv",
    sep="\t",
    header=None,
    names=["id", "sequence"]
)

# Strip version suffixes if needed (e.g., ENST00000543719.5 -> ENST00000543719.5)
# The index MUST match BLAST hit IDs exactly
df = df.set_index("id")

df.to_pickle("../database/hg38_mature.df")
print(df.head())
print(df.index[:5])  # verify it's transcript IDs, not integers

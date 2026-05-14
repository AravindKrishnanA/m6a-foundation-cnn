import pandas as pd
import subprocess
import os


base = "/users/aiyer51/data/aiyer51/RNAmod/scimodom/Human_bedrmod"
bedrmod_files = [os.path.join(base, "STM2457_treated_HEK293T_cells_with_GLORI_treatment_2.bedrmod")]


cols = ["chrom","chromStart","chromEnd","name","score","strand",
        "thickStart","thickEnd","itemRgb","coverage","frequency"]


dfs = []
for f in bedrmod_files:
    df = pd.read_csv(f, sep="\t", comment="#", header=None, names=cols)
    dfs.append(df)


mol = pd.concat(dfs, ignore_index=True)


# Filter by high-confidence m6A sites
mol = mol[(mol["name"] == "m6A") & (mol["coverage"] >= 10) & (mol["frequency"] >= 10)]


# Sample 20% of the filtered dataset
mol_sample = mol.sample(frac=0.2, random_state=42).reset_index(drop=True)
print(f"Total filtered sites: {len(mol)} | 20% sample size: {len(mol_sample)}")


# Write a BED6 window (±100nt around each site) for bedtools getfasta
window = 100
bed_out = "queries/STM2457_20pct_sites.bed"
os.makedirs("queries", exist_ok=True)


with open(bed_out, "w") as f:
    for i, row in mol_sample.iterrows():
        start = max(0, int(row["chromStart"]) - window)
        end = int(row["chromEnd"]) + window
        name = f"site_{i}_freq{int(row['frequency'])}_cov{int(row['coverage'])}"
        f.write(f"chr{row['chrom']}\t{start}\t{end}\t{name}\t0\t{row['strand']}\n")


# Extract sequences using bedtools getfasta
hg38 = "/oscar/data/kchellap/aiyer51/refs/hg38/hg38.fa"
fa_out = "queries/STM2457_query_20pct.fa"


subprocess.run([
    "bedtools", "getfasta",
    "-fi", hg38,
    "-bed", bed_out,
    "-fo", fa_out,
    "-s",
    "-name"
], check=True)


mol_sample.to_csv("queries/STM2457_query_20pct_meta.csv", index=False)
print(f"Done: {fa_out}")
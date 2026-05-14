import pandas as pd
import subprocess
import os
import glob
import pickle
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# =============================================================================
# PATHS — update GTF if your GENCODE version differs
# =============================================================================
SEED          = 46
CHUNK_PATTERN = "/users/aiyer51/data/aiyer51/RNAmod/scimodom/RINALMO-CNN/rinalmo_embeddings_WTAP/embeddings_rinalmo_per_base.pkl.chunk*"
GTF = "/oscar/data/kchellap/aiyer51/refs/hg38/gencode.v45.annotation.gtf"
HG38          = "/oscar/data/kchellap/aiyer51/refs/hg38/hg38.fa"
BASE          = "/oscar/data/kchellap/aiyer51/RNAmod/scimodom/WTAP_knockdown_HeLA"
BEDRMOD_FILES = [os.path.join(BASE, "WTAP_knockdown_HeLa_cells_with_GLORI_treatment_1.bedrmod")]
os.makedirs("queries", exist_ok=True)


# =============================================================================
# STEP 1 — Reproduce exact test split from train_rinalmo_cnn_hybrid.py
# =============================================================================
tx_to_chunk = {}
chunk_files = sorted(glob.glob(CHUNK_PATTERN))
if not chunk_files:
    raise FileNotFoundError(f"No chunk files found:\n  {CHUNK_PATTERN}")

print(f"Scanning {len(chunk_files)} chunk file(s)…")
for chunk_file in tqdm(chunk_files, desc="  Indexing"):
    with open(chunk_file, "rb") as fh:
        chunk_data = pickle.load(fh)
    for tx_id in chunk_data:
        tx_to_chunk[tx_id] = chunk_file
    del chunk_data

all_tx = list(tx_to_chunk.keys())
print(f"Total transcripts indexed: {len(all_tx):,}")

# Print a few keys so we know the format (ENST vs NM_ etc.)
print(f"Sample transcript IDs: {all_tx[:5]}")

train_tx, test_tx = train_test_split(all_tx, test_size=0.2, random_state=SEED)
train_tx, val_tx  = train_test_split(train_tx, test_size=0.1, random_state=SEED)
test_tx_set = set(test_tx)
print(f"Split → Train: {len(train_tx):,}  Val: {len(val_tx):,}  Test: {len(test_tx):,}")


# =============================================================================
# STEP 2 — Load + quality-filter bedrmod sites
# =============================================================================
cols = ["chrom","chromStart","chromEnd","name","score","strand",
        "thickStart","thickEnd","itemRgb","coverage","frequency"]

mol = pd.concat(
    [pd.read_csv(f, sep="\t", comment="#", header=None, names=cols)
     for f in BEDRMOD_FILES],
    ignore_index=True
)
mol = mol[
    (mol["name"] == "m6A") &
    (mol["coverage"] >= 10) &
    (mol["frequency"] >= 10)
].reset_index(drop=True)
print(f"\nHigh-confidence m6A sites: {len(mol):,}")

# Write all sites as a BED file (add 'chr' prefix if missing)
sites_bed = "queries/all_m6a_sites.bed"
with open(sites_bed, "w") as fh:
    for i, row in mol.iterrows():
        chrom = str(row["chrom"])
        if not chrom.startswith("chr"):
            chrom = "chr" + chrom
        fh.write(
            f"{chrom}\t{int(row['chromStart'])}\t{int(row['chromEnd'])}\t"
            f"site_{i}\t{int(row['score'])}\t{row['strand']}\n"
        )
print(f"Wrote {len(mol):,} sites → {sites_bed}")


# =============================================================================
# STEP 3 — Build a BED of TEST-SET transcript genomic spans from GTF
# =============================================================================
print("\nParsing GTF for test-set transcript coordinates…")
tx_bed   = "queries/test_transcripts.bed"
matched  = 0

with open(GTF) as gin, open(tx_bed, "w") as gout:
    for line in gin:
        if line.startswith("#"):
            continue
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 9 or parts[2] != "transcript":
            continue

        chrom  = parts[0]
        start  = int(parts[3]) - 1   # GTF is 1-based → convert to 0-based
        end    = int(parts[4])
        strand = parts[6]
        attrs  = parts[8]

        # Parse transcript_id (handles quoted and bare values)
        tx_id = None
        for field in attrs.split(";"):
            field = field.strip()
            if field.startswith("transcript_id"):
                tx_id = field.split(None, 1)[1].strip().strip('"')
                break
        if tx_id is None:
            continue

        tx_id_noversion = tx_id.split(".")[0]   # strip ".2" version suffix

        # Write a BED row for whichever form matches the chunk keys
        for tid in set([tx_id, tx_id_noversion]):
            if tid in test_tx_set:
                gout.write(f"{chrom}\t{start}\t{end}\t{tid}\t0\t{strand}\n")
                matched += 1
                break   # avoid writing the same transcript twice

print(f"  Test-set transcript BED rows written: {matched:,}")

if matched == 0:
    raise ValueError(
        "No test-set transcript IDs matched the GTF.\n"
        "Check that the chunk keys printed above are Ensembl IDs (ENST…).\n"
        "If they are RefSeq (NM_…), use a RefSeq GTF instead of GENCODE."
    )


# =============================================================================
# STEP 4 — Intersect m6A sites with test-transcript regions
# =============================================================================
print("\nIntersecting m6A sites with test-transcript windows (bedtools)…")
intersect_out = "queries/sites_x_test_transcripts.bed"

with open(intersect_out, "w") as out_fh:
    subprocess.run([
        "bedtools", "intersect",
        "-a", sites_bed,
        "-b", tx_bed,
        "-wa", "-wb",    # full site row + matched transcript row
        "-s",            # strand-aware match
        "-f", "1.0",     # site must be fully within transcript
    ], stdout=out_fh, check=True)

isect = pd.read_csv(
    intersect_out, sep="\t", header=None,
    names=["s_chrom","s_start","s_end","s_name","s_score","s_strand",
           "t_chrom","t_start","t_end","t_id","t_score","t_strand"]
)
print(f"  Intersection rows: {len(isect):,}")

if len(isect) == 0:
    raise ValueError(
        "bedtools intersect returned 0 rows.\n"
        "Possible causes:\n"
        "  1. chr-prefix mismatch between bedrmod and GTF\n"
        "     (check: head queries/all_m6a_sites.bed vs head queries/test_transcripts.bed)\n"
        "  2. Strand mismatch — try removing '-s' flag to debug\n"
        "  3. No test-set transcripts overlap the filtered m6A sites"
    )

# One transcript per site (deduplicate; all are test-set by construction)
isect["site_idx"] = isect["s_name"].str.extract(r"site_(\d+)").astype(int)
isect_dedup = isect.drop_duplicates(subset="site_idx").set_index("site_idx")

mol_test = mol.loc[isect_dedup.index].copy().reset_index(drop=True)
mol_test["transcript_id"] = isect_dedup["t_id"].values
print(f"  Unique test-split m6A sites: {len(mol_test):,}")


# =============================================================================
# STEP 5 — Write ±100 nt BED windows + extract FASTA
# =============================================================================
window  = 100
bed_out = "queries/WTAP_test_split_sites.bed"
fa_out  = "queries/WTAP_query_test_split.fa"

with open(bed_out, "w") as fh:
    for i, row in mol_test.iterrows():
        chrom = str(row["chrom"])
        if not chrom.startswith("chr"):
            chrom = "chr" + chrom
        start = max(0, int(row["chromStart"]) - window)
        end   = int(row["chromEnd"]) + window
        name  = (f"site_{i}_tx{row['transcript_id']}"
                 f"_freq{int(row['frequency'])}_cov{int(row['coverage'])}")
        fh.write(f"{chrom}\t{start}\t{end}\t{name}\t0\t{row['strand']}\n")

subprocess.run([
    "bedtools", "getfasta",
    "-fi", HG38, "-bed", bed_out, "-fo", fa_out,
    "-s", "-name"
], check=True)

mol_test.to_csv("queries/WTAP_query_test_split_meta.csv", index=False)
print(f"\n✓ FASTA:  {fa_out}")
print(f"✓ Meta:   queries/WTAP_query_test_split_meta.csv")
print(f"✓ {len(mol_test):,} test-split sites written")
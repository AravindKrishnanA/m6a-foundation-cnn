import sys
sys.path.insert(0, '/oscar/data/kchellap/aiyer51/RNAmod/scimodom/new-env/lib/python3.11/site-packages')

from deepsramp.preprocess import read_seq
import pandas as pd

seqs = read_seq("../run/hg38_mature_recovered.fa")
print(list(seqs.keys())[:5])  # verify version suffixes are present

df = pd.DataFrame({"seq": seqs}).rename_axis("id")
df.to_pickle("../database/hg38_mature.df")
print("Done. Shape:", df.shape)

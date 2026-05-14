# Data preparation

## Inputs

| Source | What | Where to get it |
|---|---|---|
| **Sci-ModoM bedRMod** | per-site m6A annotations (one BED-like file per condition) | <https://scimodom.dieterichlab.org/> |
| **Ensembl 110 cDNA FASTA** | `Homo_sapiens.GRCh38.cdna.all.fa` | <https://ftp.ensembl.org/pub/release-110/fasta/homo_sapiens/cdna/> |
| **Ensembl 110 GTF** | `Homo_sapiens.GRCh38.110.gtf` | <https://ftp.ensembl.org/pub/release-110/gtf/homo_sapiens/> |

The three conditions used in the paper:

- **IVT** — in-vitro transcribed RNA, ground-truth-negative reference
- **WTAP-knockdown HeLa** — global m6A depletion via complex disruption
- **STM2457-treated HEK293T** — catalytic METTL3 inhibition

## Pipeline

`src/m6a/data/preprocess.py` does the full mapping:

1. Reads the bedRMod sites (1-based inclusive genomic coords).
2. Parses the GTF to extract per-transcript exon structure, sorts exons in
   5′→3′ transcript order (asc on `+` strand, desc on `-`).
3. Builds a strand-stratified `IntervalTree` over all exons, keyed by
   `(transcript_id, exon_genomic_start, exon_genomic_end, exon_5prime_offset, gene_id)`.
4. For each site, queries the tree → enumerates *every* transcript isoform
   whose exon covers the genomic position (not just the first match). This
   prevents alternative-isoform false negatives.
5. Converts genomic position to transcript coordinate per strand:

   ```
   pos_tx = exon_offset + (g - exon_start),                if strand == '+'
            exon_offset + ((exon_end - 1) - g),            if strand == '-'
   ```
6. Writes:
   - `transcripts_base.fasta` — cDNA sequences (T→U conversion is done
     downstream, in the embedding step, so the FASTA stays canonical)
   - `labels_m6a.json` — `{transcript_id: [m6A positions]}`, 0-based
   - `valid_mask.json` — adenosine positions only (per-position bool)
   - `preprocess_summary.json` — counts, isoform multiplicity, etc.

## Notes

- 1-based ↔ 0-based: GTF uses 1-based inclusive intervals; bedRMod uses
  0-based half-open. We convert both to 0-based half-open at parse time and
  emit 0-based labels.
- Only sites passing per-condition coverage / frequency thresholds (set in the
  bedRMod metadata) are included. The thresholds match those used by the
  Sci-ModoM curators.
- Adenosines outside any annotated transcript are dropped; the remaining
  positions populate `valid_mask.json`.

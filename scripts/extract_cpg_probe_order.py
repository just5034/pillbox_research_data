"""
Extract the ordered CpG probe-to-index mapping from CpGPT preprocessed data.

CpGPT drops 3 probes (10000 → 9997) during preprocessing. This script
reconstructs which probe ID maps to which row in the embedding tensor
by cross-referencing the Illumina metadata DB with our input probe list.

Output:
  embeddings/cpgpt_cpg_probe_order.csv
    Columns: embedding_idx, cpg_id, chrom, position, in_cpgpt
"""
import numpy as np
import pandas as pd
import sqlite3
import pickle
from pathlib import Path

DROPPED = {"cg11478607", "cg15254640", "cg24336839"}

# Load input CpG IDs (original 10K, sorted — same order as input to CpGPT)
df = pd.read_csv("data/processed/ml_with_gene_expr.csv.gz", index_col=0, nrows=0)
input_cpgs = sorted([c for c in df.columns if c.startswith("cg")])
print(f"Input CpGs: {len(input_cpgs)}")

# Load Illumina metadata to get genomic coordinates for each probe
illumina_db = Path("cpgpt_deps/illumina_metadata.db")
if not illumina_db.exists():
    print(f"ERROR: {illumina_db} not found. Run this on Delta.")
    exit(1)

import sqlitedict
with sqlitedict.SqliteDict(str(illumina_db), flag="r") as db:
    illumina = db["homo_sapiens"]

print(f"Illumina metadata: {len(illumina)} probes")

# Load genomic locations from CpGPT preprocessed data to get the actual order
geo_db = Path("tmp_cpgpt_processed/genomic_locations.db")
conn = sqlite3.connect(str(geo_db))
cursor = conn.cursor()
cursor.execute("SELECT key, value FROM unnamed")
rows = cursor.fetchall()
conn.close()

# Parse the ordered location list
cpgpt_locations = None
for key, value in rows:
    locs = pickle.loads(value)
    if isinstance(locs, list):
        cpgpt_locations = [str(l) for l in locs]
        print(f"CpGPT genomic locations: {len(cpgpt_locations)} (from key '{key}')")
        break

if cpgpt_locations is None:
    print("ERROR: Could not extract ordered locations from genomic_locations.db")
    exit(1)

# Build reverse mapping: "chrom:position" → CpG probe ID
loc_to_cpg = {}
for cpg_id in input_cpgs:
    if cpg_id in illumina:
        meta = illumina[cpg_id]
        # Value is "chrom:position" string (e.g., "16:53434199")
        if isinstance(meta, str) and ":" in meta:
            loc_to_cpg[meta] = cpg_id
        elif isinstance(meta, dict):
            chrom = meta.get("chrom", meta.get("CHR", ""))
            pos = meta.get("position", meta.get("MAPINFO", ""))
            chrom_str = str(chrom).replace("chr", "")
            loc_to_cpg[f"{chrom_str}:{pos}"] = cpg_id
        elif isinstance(meta, (list, tuple)):
            loc_to_cpg[f"{meta[0]}:{meta[1]}"] = cpg_id

print(f"Mapped {len(loc_to_cpg)} input CpGs to chrom:position")
print(f"Sample mappings: {list(loc_to_cpg.items())[:3]}")

# Match CpGPT's ordered locations to probe IDs
records = []
matched = 0
unmatched_locs = []
for idx, loc in enumerate(cpgpt_locations):
    cpg_id = loc_to_cpg.get(loc, None)
    if cpg_id:
        # Parse chrom and position from location string
        parts = loc.split(":")
        records.append({
            "embedding_idx": idx,
            "cpg_id": cpg_id,
            "chrom": parts[0],
            "position": int(parts[1]),
            "in_cpgpt": True,
        })
        matched += 1
    else:
        unmatched_locs.append(loc)

print(f"\nMatched: {matched}/{len(cpgpt_locations)}")
if unmatched_locs:
    print(f"Unmatched locations: {len(unmatched_locs)}")
    print(f"  First 5: {unmatched_locs[:5]}")

# Add dropped probes (not in CpGPT) at the end for reference
for cpg_id in sorted(DROPPED):
    records.append({
        "embedding_idx": -1,
        "cpg_id": cpg_id,
        "chrom": "",
        "position": -1,
        "in_cpgpt": False,
    })

# Save
out = pd.DataFrame(records)
out_path = Path("embeddings/cpgpt_cpg_probe_order.csv")
out.to_csv(out_path, index=False)
print(f"\nSaved: {out_path}")
print(f"  Total rows: {len(out)} ({matched} mapped + {len(DROPPED)} dropped)")
print(f"  Columns: {list(out.columns)}")

# Sanity check
mapped_df = out[out["in_cpgpt"]]
print(f"\nSanity checks:")
print(f"  Mapped probes: {len(mapped_df)} (expect 9997)")
print(f"  Unique probe IDs: {mapped_df['cpg_id'].nunique()} (expect 9997)")
print(f"  Index range: [{mapped_df['embedding_idx'].min()}, {mapped_df['embedding_idx'].max()}]")
print(f"  Dropped probes: {sorted(out[~out['in_cpgpt']]['cpg_id'].tolist())}")

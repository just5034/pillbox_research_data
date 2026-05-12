"""Build driver-mutation panel for sparse bio augmentation — Tier 0 Subtask A.

Reads the pre-built binary mutation matrix (`data/processed/mutation_matrix.csv.gz`,
produced by `build_mutation_features.py` from DepMap 24Q4), selects the 20
canonical oncogenic driver genes, aligns to the 901-cell training cohort
ordering, and saves the binary (901, <=20) matrix + provenance.

Binary channel (mutations) is NOT z-score normalized — kept as 0/1 per the
Tier 0 spec in `.claude/IMPROVEMENT_DEV_PLAN.md`.

Hotspot-specific columns (KRAS G12, BRAF V600E, EGFR L858R, etc.) are not
included in this v1 — the pre-built matrix is gene-level binary only. If the
channel shows signal in Tier 2 Step 3, a v2 with hotspot parsing can pull
variant-level ProteinChange from the full DepMap OmicsSomaticMutations.csv
(which is not local; must be downloaded via build_mutation_features.py).

Usage:
    python scripts/curate_driver_mutations.py
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd


DRIVER_GENES = [
    ("TP53",    "pan-cancer driver, master regulator of DNA damage response"),
    ("KRAS",    "RAS-MAPK signaling; G12 hotspots druggable (sotorasib, adagrasib)"),
    ("NRAS",    "RAS-MAPK; melanoma, leukemia"),
    ("BRAF",    "MAPK; V600E predicts BRAF inhibitor response"),
    ("PIK3CA",  "PI3K-mTOR signaling; E545 and H1047 hotspots"),
    ("PTEN",    "PI3K negative regulator; loss-of-function tumor suppressor"),
    ("EGFR",    "RTK; exon19 del and L858R predict EGFR-TKI response"),
    ("APC",     "WNT pathway; colorectal cancer"),
    ("RB1",     "cell-cycle checkpoint; CDK4/6i response modifier"),
    ("CDKN2A",  "p16; cell-cycle checkpoint; frequently silenced"),
    ("MYC",     "pan-cancer proliferation driver"),
    ("BRCA1",   "homologous recombination; PARPi response"),
    ("BRCA2",   "homologous recombination; PARPi response"),
    ("STK11",   "lung adenocarcinoma; immune evasion"),
    ("NF1",     "RAS-MAPK negative regulator"),
    ("ATM",     "DNA damage response; radiation/PARPi response"),
    ("IDH1",    "glioma, AML; R132 hotspot creates 2-hydroxyglutarate"),
    ("IDH2",    "AML; R140 and R172 hotspots"),
    ("SMAD4",   "TGF-beta pathway; pancreatic, colorectal"),
    ("VHL",     "hypoxia response; renal cell carcinoma"),
]


def load_matrix(path):
    df = pd.read_csv(path, index_col=0)
    df.columns = [c[4:] if c.startswith("mut_") else c for c in df.columns]
    idx_is_genes = str(df.index[0]).upper() in {g for g, _ in DRIVER_GENES}
    col_is_genes = str(df.columns[0]).upper() in {g for g, _ in DRIVER_GENES}
    if idx_is_genes and not col_is_genes:
        df = df.T
        df.columns = [c[4:] if c.startswith("mut_") else c for c in df.columns]
    if df.dtypes.iloc[0] == object:
        df = df.apply(pd.to_numeric, errors="coerce")
    return df


def load_canonical_cell_order(path):
    df = pd.read_csv(path, usecols=["cell_line"])
    return [str(c) for c in df["cell_line"].tolist()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--matrix", default="data/processed/mutation_matrix.csv.gz")
    p.add_argument("--wide_emb", default="data/training/wide_cell_embeddings_ic50.csv.gz")
    p.add_argument("--out_dir", default="data/sparse_bio_channel")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Loading mutation matrix from {args.matrix}")
    df_mut = load_matrix(args.matrix)
    print(f"  shape: {df_mut.shape}  (cells × genes)")
    print(f"  index sample: {list(df_mut.index[:5])}")
    print(f"  column sample: {list(df_mut.columns[:5])}")
    print(f"  dtype: {df_mut.dtypes.iloc[0]}")
    print(f"  overall mutation rate: {df_mut.values.mean():.3%}")

    present_genes = []
    missing_genes = []
    for gene, rationale in DRIVER_GENES:
        if gene in df_mut.columns:
            present_genes.append(gene)
        else:
            missing_genes.append(gene)
    print(f"\nDrivers in matrix: {len(present_genes)}/20")
    if missing_genes:
        print(f"  missing drivers: {missing_genes}")

    print(f"\nLoading canonical 901-cell ordering from {args.wide_emb}")
    canonical = load_canonical_cell_order(args.wide_emb)
    n_cells = len(canonical)
    print(f"  canonical: {n_cells} cells")

    available_cells = set(str(x) for x in df_mut.index)
    df_mut.index = df_mut.index.astype(str)
    matched = [c for c in canonical if c in available_cells]
    missing_cells = [c for c in canonical if c not in available_cells]
    print(f"  matched: {len(matched)}/{n_cells}")
    if missing_cells:
        preview = missing_cells[:10]
        suffix = "..." if len(missing_cells) > 10 else ""
        print(f"  missing from matrix ({len(missing_cells)}): {preview}{suffix}")

    mut = np.zeros((n_cells, len(present_genes)), dtype=np.float32)
    for i, cell in enumerate(canonical):
        if cell in available_cells:
            mut[i] = df_mut.loc[cell, present_genes].values.astype(np.float32)

    npy_path = os.path.join(args.out_dir, "driver_mutations.npy")
    np.save(npy_path, mut)
    print(f"\nSaved {npy_path} shape {mut.shape}")

    prov = []
    for gene, rationale in DRIVER_GENES:
        prov.append({
            "feature_name": gene,
            "channel": "driver_mutation",
            "gene": gene,
            "encoding": "binary (1 = any non-silent mutation, 0 = none)",
            "source": "DepMap 24Q4 via build_mutation_features.py -> mutation_matrix.csv.gz",
            "rationale": rationale,
            "in_output": gene in present_genes,
        })
    prov_path = os.path.join(args.out_dir, "feature_provenance_driver_mutations.csv")
    pd.DataFrame(prov).to_csv(prov_path, index=False)
    print(f"Saved {prov_path}")

    flag_rows = [{"cell_line": c, "channel": "driver_mutation", "missing": int(c not in available_cells)}
                 for c in canonical]
    flag_path = os.path.join(args.out_dir, "missing_flags_driver_mutations.csv")
    pd.DataFrame(flag_rows).to_csv(flag_path, index=False)
    print(f"Saved {flag_path}")

    order_path = os.path.join(args.out_dir, "cell_ordering.txt")
    if not os.path.exists(order_path):
        with open(order_path, "w") as f:
            for c in canonical:
                f.write(c + "\n")
        print(f"Saved {order_path}")

    meta = {
        "channel": "driver_mutation",
        "shape": list(mut.shape),
        "features": present_genes,
        "features_missing_from_source": missing_genes,
        "cells_missing_from_source": len(missing_cells),
        "fill_strategy_for_missing_cells": "0 (absence)",
        "normalization": "none (binary channel)",
    }
    meta_path = os.path.join(args.out_dir, "driver_mutations_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved {meta_path}")

    print("\n=== sanity checks ===")
    for j, gene in enumerate(present_genes):
        col = mut[:, j]
        pos_frac = col.mean()
        n_pos = int(col.sum())
        print(f"  {gene:7s}: {pos_frac:6.1%} mutation rate ({n_pos}/{n_cells} cells)")
    print("\nExpected rough prevalence (literature; pan-cancer cell lines):")
    print("  TP53 ~40-60%, KRAS ~15-25%, PIK3CA ~10-20%, CDKN2A ~15-25%, APC ~10-20%")
    print("  BRAF ~5-10%, EGFR ~5-10%, BRCA1/BRCA2 < 5%, IDH1/IDH2 < 5% (except in glioma/AML subsets)")
    print("\nDone.")


if __name__ == "__main__":
    main()

"""Build drug-target + metabolism + driver + transport expression panel
for sparse bio augmentation — Tier 0 Subtask C.

Sources:
  - GDSC drug targets from embeddings/drug_index.csv (comma-separated `target`)
  - Curated metabolism enzymes (CYP, UGT, GSTP, DPYD, TPMT, NAT)
  - Canonical drivers (same 20 as Subtask A, but expression here rather than mutation)
  - Efflux / transport genes (ABCB1, ABCG2, ABCC1, SLC22A1)

Filters to genes present in our 5K gene expression panel
(data/processed/ml_with_gene_expr.csv.gz). Aligns to 901-cell canonical
training order, z-scores per gene, saves (901, N) npy.

Usage:
    python scripts/curate_target_expression.py
"""

from __future__ import annotations

import argparse
import json
import os
import re

import numpy as np
import pandas as pd


METABOLISM_GENES = [
    "CYP3A4", "CYP3A5", "CYP2D6", "CYP2C9", "CYP2C19", "CYP1A2", "CYP2B6",
    "UGT1A1", "GSTP1", "DPYD", "TPMT", "NAT1", "NAT2",
]

DRIVER_GENES = [
    "TP53", "KRAS", "NRAS", "BRAF", "PIK3CA", "PTEN", "EGFR", "APC", "RB1",
    "CDKN2A", "MYC", "BRCA1", "BRCA2", "STK11", "NF1", "ATM", "IDH1", "IDH2",
    "SMAD4", "VHL",
]

TRANSPORT_GENES = [
    "ABCB1", "ABCG2", "ABCC1", "SLC22A1",
]

NON_GENE_TOKENS = {
    "UNKNOWN", "NOT APPLICABLE", "N/A", "NOT REPORTED", "NONE", "", "NAN",
}


def extract_drug_targets(drug_index_path):
    df = pd.read_csv(drug_index_path)
    genes = set()
    for t in df["target"].dropna().astype(str):
        for token in re.split(r"[,;/]", t):
            g = token.strip().upper()
            if not g or g in NON_GENE_TOKENS:
                continue
            if re.fullmatch(r"[A-Z][A-Z0-9]{1,20}", g):
                genes.add(g)
    return sorted(genes)


def load_expression_panel(ml_path):
    df = pd.read_csv(ml_path, index_col=0)
    expr_cols = [c for c in df.columns if c.startswith("expr_")]
    rename_map = {c: c[5:] for c in expr_cols}
    df = df.rename(columns=rename_map)
    gene_cols = sorted(rename_map.values())
    return df, gene_cols


def load_canonical_cell_order(path):
    df = pd.read_csv(path, usecols=["cell_line"])
    return [str(c) for c in df["cell_line"].tolist()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--drug_index", default="embeddings/drug_index.csv")
    p.add_argument("--ml_with_gene_expr", default="data/processed/ml_with_gene_expr.csv.gz")
    p.add_argument("--wide_emb", default="data/training/wide_cell_embeddings_ic50.csv.gz")
    p.add_argument("--out_dir", default="data/sparse_bio_channel")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Extracting drug targets from {args.drug_index}")
    drug_target_genes = extract_drug_targets(args.drug_index)
    print(f"  unique drug-target gene symbols: {len(drug_target_genes)}")
    print(f"  sample: {drug_target_genes[:10]}")

    all_requested = set(drug_target_genes) | set(METABOLISM_GENES) | set(DRIVER_GENES) | set(TRANSPORT_GENES)
    print(f"\nTotal requested gene panel: {len(all_requested)}")
    print(f"  drug targets: {len(drug_target_genes)}, metabolism: {len(METABOLISM_GENES)}, "
          f"drivers: {len(DRIVER_GENES)}, transport: {len(TRANSPORT_GENES)}")

    print(f"\nLoading expression matrix from {args.ml_with_gene_expr}")
    df_ml, gene_cols = load_expression_panel(args.ml_with_gene_expr)
    print(f"  ml_with_gene_expr shape: {df_ml.shape}")
    print(f"  gene columns available: {len(gene_cols)}")
    print(f"  cell sample: {list(df_ml.index[:5])}")

    available = set(gene_cols)
    present = sorted(g for g in all_requested if g in available)
    missing = sorted(g for g in all_requested if g not in available)
    print(f"\nGene panel coverage: {len(present)}/{len(all_requested)} found in expression matrix")

    categories = {"drug_target": set(drug_target_genes), "metabolism": set(METABOLISM_GENES),
                  "driver_expr": set(DRIVER_GENES), "transport": set(TRANSPORT_GENES)}
    per_category_present = {c: [g for g in sorted(s) if g in available] for c, s in categories.items()}
    per_category_missing = {c: [g for g in sorted(s) if g not in available] for c, s in categories.items()}
    for c, present_genes in per_category_present.items():
        missing_n = len(per_category_missing[c])
        total = len(categories[c])
        print(f"  {c}: {len(present_genes)}/{total} present"
              + (f"  (missing: {per_category_missing[c][:8]})" if missing_n and missing_n <= 8
                 else f"  ({missing_n} missing)"))

    gene_to_categories = {g: [c for c, s in categories.items() if g in s] for g in present}

    print(f"\nLoading canonical 901-cell ordering from {args.wide_emb}")
    canonical = load_canonical_cell_order(args.wide_emb)
    n_cells = len(canonical)
    print(f"  canonical: {n_cells} cells")

    ml_cells = set(str(c) for c in df_ml.index)
    df_ml.index = df_ml.index.astype(str)
    matched = [c for c in canonical if c in ml_cells]
    missing_cells = [c for c in canonical if c not in ml_cells]
    print(f"  matched to ml_with_gene_expr: {len(matched)}/{n_cells}")
    if missing_cells:
        preview = missing_cells[:10]
        suffix = "..." if len(missing_cells) > 10 else ""
        print(f"  missing from source ({len(missing_cells)}): {preview}{suffix}")

    expr = np.full((n_cells, len(present)), np.nan, dtype=np.float32)
    for i, cell in enumerate(canonical):
        if cell in ml_cells:
            expr[i] = df_ml.loc[cell, present].values.astype(np.float32)

    col_means = np.nanmean(expr, axis=0)
    for j in range(expr.shape[1]):
        nan_mask = np.isnan(expr[:, j])
        if nan_mask.any():
            expr[nan_mask, j] = col_means[j]

    mean = expr.mean(axis=0, keepdims=True)
    std = expr.std(axis=0, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    zscored = (expr - mean) / std

    npy_path = os.path.join(args.out_dir, "target_expression.npy")
    np.save(npy_path, zscored.astype(np.float32))
    print(f"\nSaved {npy_path} shape {zscored.shape}")

    norm = {
        "genes": present,
        "raw_mean": mean.squeeze(0).tolist(),
        "raw_std": std.squeeze(0).tolist(),
        "note": "z-score applied across canonical 901 cells. raw values are log-RMA expression.",
    }
    norm_path = os.path.join(args.out_dir, "normalization_target_expression.json")
    with open(norm_path, "w") as f:
        json.dump(norm, f, indent=2)
    print(f"Saved {norm_path}")

    prov_rows = []
    for g in present:
        cats = gene_to_categories[g]
        rationale_parts = []
        if "drug_target" in cats:
            rationale_parts.append("GDSC drug target")
        if "metabolism" in cats:
            rationale_parts.append("drug-metabolizing enzyme (Relling & Evans 2015)")
        if "driver_expr" in cats:
            rationale_parts.append("canonical oncogenic driver expression")
        if "transport" in cats:
            rationale_parts.append("efflux / drug transporter")
        prov_rows.append({
            "feature_name": g,
            "channel": "target_expression",
            "gene": g,
            "encoding": "z-scored log-RMA expression",
            "source": "GDSC RMA via ml_with_gene_expr.csv.gz",
            "categories": "|".join(cats),
            "rationale": "; ".join(rationale_parts),
        })
    prov_path = os.path.join(args.out_dir, "feature_provenance_target_expression.csv")
    pd.DataFrame(prov_rows).to_csv(prov_path, index=False)
    print(f"Saved {prov_path}")

    flag_rows = [{"cell_line": c, "channel": "target_expression", "missing": int(c not in ml_cells)}
                 for c in canonical]
    flag_path = os.path.join(args.out_dir, "missing_flags_target_expression.csv")
    pd.DataFrame(flag_rows).to_csv(flag_path, index=False)
    print(f"Saved {flag_path}")

    meta = {
        "channel": "target_expression",
        "shape": list(zscored.shape),
        "n_features": len(present),
        "category_counts_in_output": {c: len(per_category_present[c]) for c in categories},
        "category_missing": {c: per_category_missing[c] for c in categories},
        "cells_missing_from_source": len(missing_cells),
        "fill_strategy_for_missing_cells": "channel-mean before z-score",
        "normalization": "per-gene z-score across canonical 901 cells",
    }
    meta_path = os.path.join(args.out_dir, "target_expression_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved {meta_path}")

    print("\n=== sanity: a few well-known genes (expression variance across cells) ===")
    for g in ["TP53", "CDKN2A", "MYC", "ABCB1", "CYP3A4", "BRCA1", "EGFR"]:
        if g in present:
            j = present.index(g)
            print(f"  {g:8s}: raw mean={mean[0, j]:.3f}, raw std={std[0, j]:.3f}, "
                  f"z-range [{zscored[:, j].min():+.2f}, {zscored[:, j].max():+.2f}]")

    print("\nDone.")


if __name__ == "__main__":
    main()

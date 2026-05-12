"""Build training datasets from pre-computed embeddings and IC50 values.

Produces two formats:
  - Wide: 901 cells × (metadata + cell embeddings + 375 IC50 columns)
  - Long: ~283K rows × (metadata + cell embedding + drug embedding + IC50)

Also generates pre-computed train/test splits:
  - Random 5-fold CV
  - Histology-blind (leave-one-histology-out)
  - Site-blind (leave-one-site-out)
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, LeaveOneGroupOut

SEED = 42
EMB_DIR = "embeddings"
OUT_DIR = "data/training"
SPLITS_DIR = os.path.join(OUT_DIR, "splits")


def load_embeddings():
    """Load all pre-computed embeddings and their metadata."""
    cpgpt = np.load(os.path.join(EMB_DIR, "cpgpt_sample_embeddings.npy"))
    pca128 = np.load(os.path.join(EMB_DIR, "pca_expr_128.npy"))
    pca_rmt = np.load(os.path.join(EMB_DIR, "pca_expr_rmt.npy"))

    with open(os.path.join(EMB_DIR, "cpgpt_metadata.json")) as f:
        cpgpt_meta = json.load(f)

    with open(os.path.join(EMB_DIR, "pca_expr_metadata.json")) as f:
        pca_meta = json.load(f)

    ecfp = np.load(os.path.join(EMB_DIR, "drug_ecfp.npy"))
    clamp = np.load(os.path.join(EMB_DIR, "drug_clamp.npy"))
    onehot = np.load(os.path.join(EMB_DIR, "drug_onehot.npy"))
    drug_index = pd.read_csv(os.path.join(EMB_DIR, "drug_index.csv"))

    with open(os.path.join(EMB_DIR, "drug_clamp_metadata.json")) as f:
        clamp_meta = json.load(f)

    return {
        "cpgpt": cpgpt,
        "pca128": pca128,
        "pca_rmt": pca_rmt,
        "cell_ids": cpgpt_meta["sample_ids"],
        "ecfp": ecfp,
        "clamp": clamp,
        "onehot": onehot,
        "drug_index": drug_index,
        "clamp_drug_names": clamp_meta["drug_names"],
    }


def load_ic50_and_metadata():
    """Load IC50 matrix and cell metadata from drug response dataset."""
    df = pd.read_csv("data/processed/ML_dataset_methylation_drug_response.csv.gz")

    meta_cols = ["Unnamed: 0", "primary site", "primary histology", "cosmic_id"]
    cpg_cols = [c for c in df.columns if c.startswith("cg")]
    drug_cols = [c for c in df.columns if c not in meta_cols and not c.startswith("cg")]

    df_meta = df[meta_cols].rename(columns={"Unnamed: 0": "cell_line"})
    df_ic50 = df[drug_cols]
    df_ic50.index = df_meta["cell_line"].values

    return df_meta, df_ic50, drug_cols


def build_wide_format(emb, df_meta, df_ic50, drug_cols):
    """Build wide-format dataset: one row per cell line.

    Columns: cell_line, site, histology, cosmic_id,
             cpgpt_0..511, pca128_0..127, drug1_ic50..drug375_ic50
    """
    cell_ids = emb["cell_ids"]
    drug_cell_ids = set(df_ic50.index)

    # Find overlap and their indices in embedding arrays
    overlap_mask = [i for i, cid in enumerate(cell_ids) if cid in drug_cell_ids]
    overlap_ids = [cell_ids[i] for i in overlap_mask]

    print(f"Wide format: {len(overlap_ids)} cells (overlap of {len(cell_ids)} embedded × {len(drug_cell_ids)} with IC50)")

    # Cell embeddings
    cpgpt_sub = emb["cpgpt"][overlap_mask]
    pca_sub = emb["pca128"][overlap_mask]

    cpgpt_cols = [f"cpgpt_{i}" for i in range(cpgpt_sub.shape[1])]
    pca_cols = [f"pca128_{i}" for i in range(pca_sub.shape[1])]

    df_cpgpt = pd.DataFrame(cpgpt_sub, columns=cpgpt_cols)
    df_pca = pd.DataFrame(pca_sub, columns=pca_cols)

    # Metadata for overlapping cells (preserve embedding order)
    df_meta_indexed = df_meta.set_index("cell_line")
    meta_rows = df_meta_indexed.loc[overlap_ids].reset_index()

    # IC50 for overlapping cells (preserve embedding order)
    ic50_rows = df_ic50.loc[overlap_ids].reset_index(drop=True)

    # Combine
    df_wide = pd.concat([
        meta_rows.reset_index(drop=True),
        df_cpgpt.reset_index(drop=True),
        df_pca.reset_index(drop=True),
        ic50_rows.reset_index(drop=True),
    ], axis=1)

    return df_wide


def build_long_format(emb, df_meta, df_ic50, drug_cols):
    """Build long-format dataset: one row per valid (cell, drug) pair.

    Columns: cell_line, drug_name, site, histology,
             cpgpt_0..511, pca128_0..127, ic50
    Drug embeddings stored separately (lookup by drug_name).
    """
    cell_ids = emb["cell_ids"]
    drug_cell_ids = set(df_ic50.index)

    overlap_mask = [i for i, cid in enumerate(cell_ids) if cid in drug_cell_ids]
    overlap_ids = [cell_ids[i] for i in overlap_mask]

    cpgpt_sub = emb["cpgpt"][overlap_mask]
    pca_sub = emb["pca128"][overlap_mask]

    df_meta_indexed = df_meta.set_index("cell_line")

    rows = []
    for local_idx, cell_id in enumerate(overlap_ids):
        ic50_vals = df_ic50.loc[cell_id]
        valid_drugs = ic50_vals.dropna()

        if len(valid_drugs) == 0:
            continue

        cell_meta = df_meta_indexed.loc[cell_id]
        cell_emb = np.concatenate([cpgpt_sub[local_idx], pca_sub[local_idx]])

        for drug_name, ic50_val in valid_drugs.items():
            rows.append({
                "cell_line": cell_id,
                "drug_name": drug_name,
                "primary_site": cell_meta["primary site"],
                "primary_histology": cell_meta["primary histology"],
                "ic50": ic50_val,
                **{f"cpgpt_{i}": cell_emb[i] for i in range(512)},
                **{f"pca128_{i}": cell_emb[512 + i] for i in range(128)},
            })

    df_long = pd.DataFrame(rows)
    print(f"Long format: {len(df_long):,} (cell, drug) pairs from {len(overlap_ids)} cells × {len(drug_cols)} drugs")

    return df_long


def build_drug_lookup(emb):
    """Build drug embedding lookup tables."""
    drug_index = emb["drug_index"]

    # ECFP lookup: drug_name -> row in ecfp array
    ecfp_names = drug_index.loc[drug_index["ecfp_row_idx"].notna(), "drug_name"].tolist()
    ecfp_rows = drug_index.loc[drug_index["ecfp_row_idx"].notna(), "ecfp_row_idx"].astype(int).tolist()

    ecfp_df = pd.DataFrame(
        emb["ecfp"][ecfp_rows],
        columns=[f"ecfp_{i}" for i in range(emb["ecfp"].shape[1])],
    )
    ecfp_df.insert(0, "drug_name", ecfp_names)

    # CLAMP lookup
    clamp_names = emb["clamp_drug_names"]
    clamp_df = pd.DataFrame(
        emb["clamp"],
        columns=[f"clamp_{i}" for i in range(emb["clamp"].shape[1])],
    )
    clamp_df.insert(0, "drug_name", clamp_names)

    # One-hot lookup
    all_drug_names = drug_index["drug_name"].tolist()
    onehot_df = pd.DataFrame(
        emb["onehot"],
        columns=[f"onehot_{i}" for i in range(emb["onehot"].shape[1])],
    )
    onehot_df.insert(0, "drug_name", all_drug_names)

    return ecfp_df, clamp_df, onehot_df


def build_splits(df_wide):
    """Generate train/test split indices."""
    n = len(df_wide)
    splits = {}

    # Random 5-fold CV
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    splits["random_5fold"] = {
        f"fold_{i}": {"train": train.tolist(), "test": test.tolist()}
        for i, (train, test) in enumerate(kf.split(range(n)))
    }

    # Histology-blind (leave-one-group-out)
    histologies = df_wide["primary histology"].values
    unique_hist = sorted(set(histologies))
    splits["histology_blind"] = {}
    for hist in unique_hist:
        test_idx = np.where(histologies == hist)[0]
        train_idx = np.where(histologies != hist)[0]
        if len(test_idx) >= 5:  # skip tiny groups
            splits["histology_blind"][hist] = {
                "train": train_idx.tolist(),
                "test": test_idx.tolist(),
            }

    # Site-blind (leave-one-group-out)
    sites = df_wide["primary site"].values
    unique_sites = sorted(set(sites))
    splits["site_blind"] = {}
    for site in unique_sites:
        test_idx = np.where(sites == site)[0]
        train_idx = np.where(sites != site)[0]
        if len(test_idx) >= 5:
            splits["site_blind"][site] = {
                "train": train_idx.tolist(),
                "test": test_idx.tolist(),
            }

    return splits


def main():
    os.makedirs(SPLITS_DIR, exist_ok=True)

    print("Loading embeddings...")
    emb = load_embeddings()

    print("Loading IC50 and metadata...")
    df_meta, df_ic50, drug_cols = load_ic50_and_metadata()

    # --- Wide format ---
    print("\n=== Building wide format ===")
    df_wide = build_wide_format(emb, df_meta, df_ic50, drug_cols)
    wide_path = os.path.join(OUT_DIR, "wide_cell_embeddings_ic50.csv.gz")
    df_wide.to_csv(wide_path, index=False, compression="gzip")
    print(f"Saved: {wide_path} ({df_wide.shape})")

    # --- Long format ---
    print("\n=== Building long format ===")
    df_long = build_long_format(emb, df_meta, df_ic50, drug_cols)
    long_path = os.path.join(OUT_DIR, "long_cell_drug_pairs.csv.gz")
    df_long.to_csv(long_path, index=False, compression="gzip")
    print(f"Saved: {long_path} ({df_long.shape})")

    # --- Drug embedding lookup tables ---
    print("\n=== Building drug embedding lookups ===")
    ecfp_df, clamp_df, onehot_df = build_drug_lookup(emb)
    ecfp_df.to_csv(os.path.join(OUT_DIR, "drug_ecfp_lookup.csv.gz"), index=False, compression="gzip")
    clamp_df.to_csv(os.path.join(OUT_DIR, "drug_clamp_lookup.csv.gz"), index=False, compression="gzip")
    onehot_df.to_csv(os.path.join(OUT_DIR, "drug_onehot_lookup.csv.gz"), index=False, compression="gzip")
    print(f"Saved drug lookups: ECFP ({ecfp_df.shape}), CLAMP ({clamp_df.shape}), one-hot ({onehot_df.shape})")

    # --- Splits ---
    print("\n=== Building train/test splits ===")
    splits = build_splits(df_wide)
    for split_name, split_data in splits.items():
        path = os.path.join(SPLITS_DIR, f"{split_name}.json")
        with open(path, "w") as f:
            json.dump(split_data, f, indent=2)
        n_folds = len(split_data)
        print(f"Saved: {path} ({n_folds} splits)")

    # --- Summary ---
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Wide format:  {df_wide.shape[0]} cells × {df_wide.shape[1]} columns")
    print(f"  Metadata:   cell_line, primary site, primary histology, cosmic_id")
    print(f"  CpGPT:      cpgpt_0..{emb['cpgpt'].shape[1]-1} ({emb['cpgpt'].shape[1]} dims)")
    print(f"  PCA:        pca128_0..{emb['pca128'].shape[1]-1} ({emb['pca128'].shape[1]} dims)")
    print(f"  IC50:       {len(drug_cols)} drugs")
    ic50_block = df_wide[drug_cols]
    valid = ic50_block.notna().sum().sum()
    total = ic50_block.shape[0] * ic50_block.shape[1]
    print(f"  IC50 fill:  {valid:,} / {total:,} ({100*valid/total:.1f}%)")
    print(f"\nLong format:  {len(df_long):,} rows × {df_long.shape[1]} columns")
    print(f"  Cell emb:   cpgpt (512) + pca128 (128) = 640 dims")
    print(f"  Drug emb:   separate lookup tables (ECFP/CLAMP/one-hot)")
    print(f"\nSplits:")
    print(f"  Random:     5-fold CV")
    print(f"  Histology:  {len(splits['histology_blind'])} groups (>=5 cells each)")
    print(f"  Site:       {len(splits['site_blind'])} groups (>=5 cells each)")


if __name__ == "__main__":
    main()

"""Per-fold PCA ablation — quantify the M2 leak from global expression PCA.

The current pipeline fits StandardScaler + PCA-128 on all 987 cell lines
*before* train/test split (scripts/encode_gene_expr.py). Per Asiaee 2026
mode M2 ("Pre-CV Normalization") this is a leakage vector.

This script:
  1. Loads a single fold definition (split + seed + fold) from
     data/training/splits/<split>.json
  2. Refits StandardScaler + PCA-128 on TRAIN cells only
  3. Transforms all 987 cells using the train-only PCA
  4. Refits PCA components for the gene_loadings matrix (5000 x 128)
     using train-only standardized expression
  5. Writes a per-fold copy of the pipeline's static assets:
       data/training_perfold/<split>_seed<seed>_<fold>/
         wide_cell_embeddings_ic50.csv.gz   (pca128_* swapped)
         drug_clamp_lookup.csv.gz           (hardlinked, unchanged)
         drug_ecfp_lookup.csv.gz            (hardlinked)
         drug_onehot_lookup.csv.gz          (hardlinked)
         long_cell_drug_pairs.csv.gz        (hardlinked, unchanged
                                             at the per-cell pca128
                                             columns it contains; the
                                             trainer reads pca128 only
                                             from wide_cell_embeddings,
                                             not from long, so the long
                                             file's pca128 cols are not
                                             load-bearing for training)
         splits/<split>.json                (hardlinked)
       embeddings_perfold/<split>_seed<seed>_<fold>/
         pca_gene_loadings_128.npy          (per-fold PCA components.T)

  6. Prints the env-overridden train_gnn.py command:
       PILLBOX_TRAIN_DIR=data/training_perfold/<...>
       PILLBOX_EMB_DIR=embeddings_perfold/<...>
       python train_gnn.py --arch i --split <split> --seed <seed> --fold <fold> ...

Together with the env-override patch in src/data/graph_dataset.py, this lets
us run an Arch I ablation under per-fold-clean preprocessing without
restructuring the whole pipeline.

Usage:
    python scripts/per_fold_pca_ablation.py \
        --split random_5fold --seed 42 --fold fold_0
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
TRAIN_DIR = DATA / "training"
EMB_DIR = REPO / "embeddings"
PROC_DIR = DATA / "processed"
RANDOM_STATE = 42
N_COMPONENTS = 128


def load_train_test_cells(split: str, fold: str) -> tuple[list[int], list[int]]:
    """Return (train_cell_idx, test_cell_idx) into wide_cell_embeddings_ic50 row order.

    Cell indices in the splits JSON are integer indices into the wide table's
    cell_line column ordering — confirmed in build_training_data.py and
    src/data/graph_dataset.py.
    """
    path = TRAIN_DIR / "splits" / f"{split}.json"
    with open(path) as f:
        split_data = json.load(f)
    if fold not in split_data:
        raise SystemExit(f"Fold '{fold}' not in {path}. Available: {list(split_data)[:5]}...")
    fold_def = split_data[fold]
    return list(map(int, fold_def["train"])), list(map(int, fold_def["test"]))


def fit_per_fold_pca(expr_full: np.ndarray, train_idx_in_expr_order: np.ndarray):
    """Fit StandardScaler + PCA-128 on train cells only (in expression-matrix order).

    Returns:
        scaler          fitted StandardScaler
        pca             fitted PCA(n_components=128)
        embeddings_all  (n_cells_total, 128) — transformed for ALL cells (train+val+test)
                        using the train-only basis. Each cell sees only train statistics.
    """
    X_train = expr_full[train_idx_in_expr_order]
    log.info(f"  Train cell count: {len(train_idx_in_expr_order)}; full count: {expr_full.shape[0]}")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    pca = PCA(n_components=N_COMPONENTS, random_state=RANDOM_STATE)
    pca.fit(X_train_scaled)

    # Transform every cell with train-only basis
    X_all_scaled = scaler.transform(expr_full)
    embeddings_all = pca.transform(X_all_scaled)

    cumvar = float(pca.explained_variance_ratio_.sum())
    log.info(f"  Per-fold PCA-128 cumulative variance: {cumvar:.4f}")
    return scaler, pca, embeddings_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, help="random_5fold | histology_blind | site_blind")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--fold", required=True, help="random_5fold uses fold_0..fold_4; hist/site use tissue/site names")
    ap.add_argument("--out_root", default="data/training_perfold")
    ap.add_argument("--emb_out_root", default="embeddings_perfold")
    args = ap.parse_args()

    tag = f"{args.split}_seed{args.seed}_{args.fold}"
    out_train = REPO / args.out_root / tag
    out_emb = REPO / args.emb_out_root / tag
    out_train.mkdir(parents=True, exist_ok=True)
    (out_train / "splits").mkdir(parents=True, exist_ok=True)
    out_emb.mkdir(parents=True, exist_ok=True)

    log.info("=" * 70)
    log.info(f"Per-fold PCA ablation: {tag}")
    log.info("=" * 70)

    # 1. Load fold definition (cell indices in WIDE-TABLE order)
    train_wide_idx, test_wide_idx = load_train_test_cells(args.split, args.fold)
    n_val = max(1, len(train_wide_idx) // 10)
    val_wide_idx = train_wide_idx[-n_val:]
    train_only_wide_idx = train_wide_idx[:-n_val]
    log.info(f"  train={len(train_only_wide_idx)}  val={len(val_wide_idx)}  test={len(test_wide_idx)}")

    # 2. Load wide table to map wide-cell-line-order -> expression-matrix-order
    df_wide = pd.read_csv(TRAIN_DIR / "wide_cell_embeddings_ic50.csv.gz")
    wide_cell_lines = df_wide["cell_line"].tolist()
    pca128_cols = sorted([c for c in df_wide.columns if c.startswith("pca128_")],
                         key=lambda x: int(x.split("_")[1]))
    if len(pca128_cols) != N_COMPONENTS:
        raise SystemExit(f"Expected {N_COMPONENTS} pca128 cols; found {len(pca128_cols)}")

    # 3. Load raw expression and align to wide order
    log.info(f"  Loading raw expression from {PROC_DIR / 'ml_with_gene_expr.csv.gz'} ...")
    df_proc = pd.read_csv(PROC_DIR / "ml_with_gene_expr.csv.gz", index_col=0)
    # gene cols = those starting with the same prefixes used in ml_with_gene_expr
    # but easier: drop CpG cols (start with 'cg') and any obvious non-gene cols
    # Actually inspect columns to find gene names. Genes have no "cg" prefix and
    # no "_ic50" suffix. The processed file's expression cols are HUGO symbols.
    # Build expr matrix:
    cpg_mask = df_proc.columns.str.startswith("cg")
    ic50_mask = df_proc.columns.str.endswith("_ic50")
    meta_mask = df_proc.columns.isin(["primary site", "primary histology", "cosmic_id"])
    gene_cols = df_proc.columns[~(cpg_mask | ic50_mask | meta_mask)]
    log.info(f"  Detected {len(gene_cols)} gene columns")

    # Reindex expression rows to match wide_cell_lines order
    missing = [c for c in wide_cell_lines if c not in df_proc.index]
    if missing:
        raise SystemExit(f"{len(missing)} wide cells missing from processed data; example: {missing[:3]}")
    expr_full = df_proc.loc[wide_cell_lines, gene_cols].values.astype(np.float64)
    nan_count = np.isnan(expr_full).sum()
    if nan_count > 0:
        log.warning(f"  Filling {nan_count} NaN expression values with column means")
        col_means = np.nanmean(expr_full, axis=0)
        nan_mask = np.isnan(expr_full)
        expr_full[nan_mask] = np.take(col_means, np.where(nan_mask)[1])

    # 4. Fit per-fold PCA on TRAIN-ONLY (excludes val per Asiaee discipline; the
    #    val carve-out happens inside the trainer separately, but the PCA fit
    #    must not see val OR test since both are held-out at preprocess time).
    log.info("  Fitting per-fold StandardScaler + PCA-128 on train cells only ...")
    train_only_in_expr_order = np.array(train_only_wide_idx, dtype=np.int64)
    scaler, pca, embeddings_all = fit_per_fold_pca(expr_full, train_only_in_expr_order)

    # 5. Replace pca128_* columns in the wide table with per-fold transforms
    log.info("  Building per-fold wide table ...")
    df_wide_perfold = df_wide.copy()
    for j, col in enumerate(pca128_cols):
        df_wide_perfold[col] = embeddings_all[:, j].astype(np.float32)

    out_wide_path = out_train / "wide_cell_embeddings_ic50.csv.gz"
    df_wide_perfold.to_csv(out_wide_path, index=False, compression="gzip")
    log.info(f"  Wrote {out_wide_path}")

    # 6. Save per-fold gene_loadings_128 (PCA components.T = (n_genes, 128))
    gene_loadings = pca.components_.T.astype(np.float32)  # (n_genes, 128)
    if gene_loadings.shape[0] != 5000:
        log.warning(f"  Expected gene_loadings shape (5000, 128); got {gene_loadings.shape}")
    np.save(out_emb / "pca_gene_loadings_128.npy", gene_loadings)
    log.info(f"  Wrote {out_emb / 'pca_gene_loadings_128.npy'}  shape={gene_loadings.shape}")

    # Also save the per-fold per-cell embeddings for sanity
    np.save(out_emb / "pca_expr_128.npy", embeddings_all.astype(np.float32))

    # 7. Hardlink unchanged static files
    static_files = [
        "drug_clamp_lookup.csv.gz",
        "drug_ecfp_lookup.csv.gz",
        "drug_onehot_lookup.csv.gz",
        "long_cell_drug_pairs.csv.gz",
    ]
    for fn in static_files:
        src = TRAIN_DIR / fn
        dst = out_train / fn
        if dst.exists():
            dst.unlink()
        try:
            os.link(src, dst)  # hardlink (no copy)
            log.info(f"  Hardlinked {fn}")
        except OSError:
            shutil.copy2(src, dst)
            log.info(f"  Copied {fn}")

    # 8. Hardlink the splits dir
    splits_src = TRAIN_DIR / "splits"
    splits_dst = out_train / "splits"
    splits_dst.mkdir(exist_ok=True)
    for splits_file in splits_src.glob("*.json"):
        dst = splits_dst / splits_file.name
        if dst.exists():
            dst.unlink()
        try:
            os.link(splits_file, dst)
        except OSError:
            shutil.copy2(splits_file, dst)
    log.info(f"  Linked splits dir -> {splits_dst}")

    # 9. Print env-overridden command
    log.info("")
    log.info("=" * 70)
    log.info("To run Arch I training on this per-fold-clean fold (PowerShell):")
    log.info("=" * 70)
    log.info(f'  $env:PILLBOX_TRAIN_DIR = "{out_train.relative_to(REPO)}"')
    log.info(f'  $env:PILLBOX_EMB_DIR = "{out_emb.relative_to(REPO)}"')
    log.info(f'  python train_gnn.py --arch i --hidden_dim 64 --num_layers 3 --lr 1e-3 \\')
    log.info(f'      --sim_k 5 --sim_alpha 0.5 --use_propagation --no_cpgpt_context \\')
    log.info(f'      --device cuda --split {args.split} --seed {args.seed} --fold {args.fold} \\')
    log.info(f'      --out_dir results/per_fold_pca_ablation/{tag}')
    log.info("")
    log.info("Bash equivalent:")
    log.info(f'  PILLBOX_TRAIN_DIR={out_train.relative_to(REPO)} \\')
    log.info(f'  PILLBOX_EMB_DIR={out_emb.relative_to(REPO)} \\')
    log.info(f'  python train_gnn.py --arch i ... (same flags as above)')


if __name__ == "__main__":
    main()

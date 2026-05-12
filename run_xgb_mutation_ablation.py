"""XGB ablation: validate that mutation features add signal.

Runs XGB paired baseline with 4 configurations:
  1. CpGPT+PCA only (existing baseline)
  2. CpGPT+PCA+Mutations
  3. Mutations only
  4. CpGPT+PCA+Mutations (random-shuffled mutations = negative control)

If mutations add real signal, config 2 should beat config 1, and config 4
should match config 1 (shuffled mutations = noise).

Usage:
    python run_xgb_mutation_ablation.py
"""

from __future__ import annotations

import json
import logging
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import RobustScaler
from scipy.stats import pearsonr

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

SEED = 42
TRAIN_DIR = "data/training"
EMB_DIR = "embeddings"
OUT_DIR = "results/xgb_mutation_ablation"


def run_config(name, X_all, y_all, cell_arr, wide_cell_lines, n_scale_cols, split_name, split_data):
    """Run one XGB config on all folds of a split. Returns per-fold metrics dict."""
    fold_metrics = {}
    for fold_name, fold_def in split_data.items():
        train_cells = set(wide_cell_lines[fold_def["train"]])
        test_cells = set(wide_cell_lines[fold_def["test"]])

        tr = np.array([c in train_cells for c in cell_arr])
        te = np.array([c in test_cells for c in cell_arr])
        if te.sum() == 0:
            continue

        X_tr, X_te = X_all[tr].copy(), X_all[te].copy()
        y_tr, y_te = y_all[tr], y_all[te]

        scaler = RobustScaler()
        X_tr[:, :n_scale_cols] = scaler.fit_transform(X_tr[:, :n_scale_cols])
        X_te[:, :n_scale_cols] = scaler.transform(X_te[:, :n_scale_cols])

        model = HistGradientBoostingRegressor(
            max_iter=200, max_depth=6, learning_rate=0.1,
            random_state=SEED, verbose=0,
        )
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_te)

        fold_metrics[fold_name] = {
            "r2": round(float(r2_score(y_te, y_pred)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y_te, y_pred))), 4),
            "pcc": round(float(pearsonr(y_te, y_pred)[0]), 4),
        }

    return fold_metrics


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    log.info("=" * 60)
    log.info("XGB Mutation Ablation")
    log.info("=" * 60)

    # Load base data
    df_long = pd.read_csv(os.path.join(TRAIN_DIR, "long_cell_drug_pairs.csv.gz"))
    df_wide = pd.read_csv(os.path.join(TRAIN_DIR, "wide_cell_embeddings_ic50.csv.gz"))
    wide_cell_lines = df_wide["cell_line"].values

    drug_df = pd.read_csv(os.path.join(TRAIN_DIR, "drug_clamp_lookup.csv.gz"))
    drug_feat_cols = [c for c in drug_df.columns if c != "drug_name"]
    drug_names_avail = set(drug_df["drug_name"].values)
    drug_emb_map = {
        row["drug_name"]: row[drug_feat_cols].values.astype(np.float32)
        for _, row in drug_df.iterrows()
    }

    cell_emb_cols = [c for c in df_long.columns if c.startswith("cpgpt_") or c.startswith("pca128_")]
    mask = df_long["drug_name"].isin(drug_names_avail)
    df_long = df_long[mask].copy()

    cell_emb = df_long[cell_emb_cols].values.astype(np.float32)
    drug_emb = np.array([drug_emb_map[d] for d in df_long["drug_name"].values])
    y_all = df_long["ic50"].values.astype(np.float32)
    cell_arr = df_long["cell_line"].values

    # Load mutation features
    mut_path = os.path.join(EMB_DIR, "mutation_features.npy")
    if not os.path.exists(mut_path):
        log.error(f"Mutation features not found: {mut_path}")
        log.error("Run build_mutation_features.py first.")
        return

    mut_features_aligned = np.load(mut_path)  # (n_wide_cells, n_mut_genes)
    n_mut_genes = mut_features_aligned.shape[1]
    log.info(f"Mutation features: {mut_features_aligned.shape}")

    # Build cell_line -> wide_idx mapping
    cell_to_wide = {cl: i for i, cl in enumerate(wide_cell_lines)}

    # Expand mutation features to long format
    mut_long = np.zeros((len(df_long), n_mut_genes), dtype=np.float32)
    matched = 0
    for i, cl in enumerate(cell_arr):
        if cl in cell_to_wide:
            mut_long[i] = mut_features_aligned[cell_to_wide[cl]]
            matched += 1
    log.info(f"Mutation features matched: {matched}/{len(cell_arr)} pairs")

    # Check how many cells actually have mutations
    has_any_mut = (mut_long.sum(axis=1) > 0).sum()
    log.info(f"Pairs with ≥1 mutation: {has_any_mut}/{len(cell_arr)}")

    # Shuffled mutations (negative control)
    rng = np.random.RandomState(SEED)
    mut_shuffled = mut_long.copy()
    for j in range(n_mut_genes):
        rng.shuffle(mut_shuffled[:, j])

    # Build 4 feature configurations
    configs = {
        "baseline": (np.hstack([cell_emb, drug_emb]), len(cell_emb_cols)),
        "with_mutations": (np.hstack([cell_emb, mut_long, drug_emb]), len(cell_emb_cols) + n_mut_genes),
        "mutations_only": (np.hstack([mut_long, drug_emb]), n_mut_genes),
        "shuffled_mutations": (np.hstack([cell_emb, mut_shuffled, drug_emb]), len(cell_emb_cols) + n_mut_genes),
    }

    log.info(f"\nFeature dimensions:")
    for name, (X, ns) in configs.items():
        log.info(f"  {name}: {X.shape[1]}d (scale first {ns})")

    # Run on random_5fold only (quick validation)
    split_name = "random_5fold"
    with open(os.path.join(TRAIN_DIR, "splits", f"{split_name}.json")) as f:
        split_data = json.load(f)

    log.info(f"\nRunning {split_name} ({len(split_data)} folds)...")

    all_results = {}
    for name, (X, n_scale) in configs.items():
        t0 = time.time()
        fold_metrics = run_config(name, X, y_all, cell_arr, wide_cell_lines, n_scale, split_name, split_data)
        elapsed = time.time() - t0

        r2s = [m["r2"] for m in fold_metrics.values()]
        pccs = [m["pcc"] for m in fold_metrics.values()]

        all_results[name] = {
            "per_fold": fold_metrics,
            "mean_r2": round(float(np.mean(r2s)), 4),
            "std_r2": round(float(np.std(r2s)), 4),
            "mean_pcc": round(float(np.mean(pccs)), 4),
        }

        log.info(f"  {name:25s}: R²={np.mean(r2s):+.4f}±{np.std(r2s):.4f}  "
                 f"PCC={np.mean(pccs):.4f}  ({elapsed:.0f}s)")

    # Save
    out_path = os.path.join(OUT_DIR, f"{split_name}_results.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    log.info(f"\nSaved: {out_path}")

    # Also run hard splits for the two key configs
    for split_name in ["histology_blind", "site_blind"]:
        with open(os.path.join(TRAIN_DIR, "splits", f"{split_name}.json")) as f:
            split_data = json.load(f)

        log.info(f"\n{split_name} ({len(split_data)} folds)...")
        hard_results = {}
        for name in ["baseline", "with_mutations"]:
            X, n_scale = configs[name]
            t0 = time.time()
            fold_metrics = run_config(name, X, y_all, cell_arr, wide_cell_lines, n_scale, split_name, split_data)
            elapsed = time.time() - t0

            r2s = [m["r2"] for m in fold_metrics.values()]
            pccs = [m["pcc"] for m in fold_metrics.values()]

            hard_results[name] = {
                "per_fold": fold_metrics,
                "mean_r2": round(float(np.mean(r2s)), 4),
                "std_r2": round(float(np.std(r2s)), 4),
                "mean_pcc": round(float(np.mean(pccs)), 4),
            }

            log.info(f"  {name:25s}: R²={np.mean(r2s):+.4f}±{np.std(r2s):.4f}  "
                     f"PCC={np.mean(pccs):.4f}  ({elapsed:.0f}s)")

        out_path = os.path.join(OUT_DIR, f"{split_name}_results.json")
        with open(out_path, "w") as f:
            json.dump(hard_results, f, indent=2)
        log.info(f"  Saved: {out_path}")

    log.info("\nDone.")


if __name__ == "__main__":
    main()

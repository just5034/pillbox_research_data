"""Run XGB paired baseline on hard splits (histology-blind, site-blind).

Fair comparison to GNN results. Uses same data pipeline as Phase 2:
[CpGPT+PCA cell embedding; CLAMP drug embedding] → XGB → IC50

Usage:
    python run_xgb_hard_splits.py --device gpu
    python run_xgb_hard_splits.py --device cpu
"""

from __future__ import annotations

import json
import logging
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import RobustScaler
from scipy.stats import pearsonr

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

SEED = 42
TRAIN_DIR = "data/training"
OUT_DIR = "results/xgb_paired"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # --- Load data ---
    log.info("Loading data...")

    df_long = pd.read_csv(os.path.join(TRAIN_DIR, "long_cell_drug_pairs.csv.gz"))
    log.info(f"  Long format: {df_long.shape}")

    df_wide = pd.read_csv(os.path.join(TRAIN_DIR, "wide_cell_embeddings_ic50.csv.gz"))
    wide_cell_lines = df_wide["cell_line"].values

    # Load CLAMP drug embeddings
    drug_df = pd.read_csv(os.path.join(TRAIN_DIR, "drug_clamp_lookup.csv.gz"))
    drug_feat_cols = [c for c in drug_df.columns if c != "drug_name"]
    drug_names_avail = set(drug_df["drug_name"].values)
    drug_emb_map = {
        row["drug_name"]: row[drug_feat_cols].values.astype(np.float32)
        for _, row in drug_df.iterrows()
    }

    # Cell embedding columns (CpGPT + PCA)
    cell_emb_cols = [c for c in df_long.columns if c.startswith("cpgpt_") or c.startswith("pca128_")]

    # Filter to drugs with CLAMP embeddings
    mask = df_long["drug_name"].isin(drug_names_avail)
    df_long = df_long[mask].copy()
    log.info(f"  Filtered to CLAMP drugs: {df_long.shape}")

    # Pre-build feature matrix
    cell_emb = df_long[cell_emb_cols].values.astype(np.float32)
    drug_emb = np.array([drug_emb_map[d] for d in df_long["drug_name"].values])
    X_all = np.hstack([cell_emb, drug_emb])
    y_all = df_long["ic50"].values.astype(np.float32)
    cell_arr = df_long["cell_line"].values
    n_cell_dim = len(cell_emb_cols)

    log.info(f"  Features: {X_all.shape} (cell {n_cell_dim}d + drug {drug_emb.shape[1]}d)")

    log.info(f"  Model: HistGradientBoosting (sklearn, no XGBoost dependency)")

    # --- Run each split ---
    for split_name in ["random_5fold", "histology_blind", "site_blind"]:
        with open(os.path.join(TRAIN_DIR, "splits", f"{split_name}.json")) as f:
            split_data = json.load(f)

        log.info(f"\n{'='*60}")
        log.info(f"Split: {split_name} ({len(split_data)} folds)")
        log.info(f"{'='*60}")

        fold_metrics = {}
        t_start = time.time()

        for fold_name, fold_def in split_data.items():
            t0 = time.time()
            # Mirror GNN val carve-out: last 10% of train_idx (cell-level, not pair-level)
            train_idx_cell = np.asarray(fold_def["train"], dtype=int)
            test_idx_cell = np.asarray(fold_def["test"], dtype=int)
            n_val_cell = max(1, len(train_idx_cell) // 10)
            val_idx_cell = train_idx_cell[-n_val_cell:]
            train_idx_cell = train_idx_cell[:-n_val_cell]
            train_cells = set(wide_cell_lines[train_idx_cell])
            val_cells = set(wide_cell_lines[val_idx_cell])
            test_cells = set(wide_cell_lines[test_idx_cell])

            tr = np.array([c in train_cells for c in cell_arr])
            va = np.array([c in val_cells for c in cell_arr])
            te = np.array([c in test_cells for c in cell_arr])

            if te.sum() == 0:
                continue

            X_tr, X_va, X_te = X_all[tr].copy(), X_all[va].copy(), X_all[te].copy()
            y_tr, y_va, y_te = y_all[tr], y_all[va], y_all[te]

            # Scale cell embeddings only
            scaler = RobustScaler()
            X_tr[:, :n_cell_dim] = scaler.fit_transform(X_tr[:, :n_cell_dim])
            if X_va.shape[0] > 0:
                X_va[:, :n_cell_dim] = scaler.transform(X_va[:, :n_cell_dim])
            X_te[:, :n_cell_dim] = scaler.transform(X_te[:, :n_cell_dim])

            model = HistGradientBoostingRegressor(
                max_iter=200, max_depth=6, learning_rate=0.1,
                random_state=SEED, verbose=0,
            )
            model.fit(X_tr, y_tr)
            y_pred_te = model.predict(X_te)
            y_pred_va = model.predict(X_va) if X_va.shape[0] > 0 else np.array([], dtype=np.float32)

            r2 = float(r2_score(y_te, y_pred_te))
            rmse = float(np.sqrt(mean_squared_error(y_te, y_pred_te)))
            pcc = float(pearsonr(y_te, y_pred_te)[0])

            fold_metrics[fold_name] = {"r2": round(r2, 4), "rmse": round(rmse, 4), "pcc": round(pcc, 4)}
            elapsed = time.time() - t0

            log.info(f"  {fold_name}: R²={r2:+.4f}, RMSE={rmse:.4f}, PCC={pcc:.4f} ({elapsed:.0f}s)")

            # Dump per-fold predictions for ensembling. Cell + drug indices are
            # global (into df_long) so the ensemble script can join with GNN preds.
            te_global = np.where(te)[0]
            va_global = np.where(va)[0]
            preds_path = os.path.join(OUT_DIR, f"{split_name}_{fold_name}_preds.npz")
            np.savez(
                preds_path,
                val_long_idx=va_global, val_true=y_va, val_pred=y_pred_va,
                val_cell=cell_arr[va], val_drug=df_long["drug_name"].values[va],
                test_long_idx=te_global, test_true=y_te, test_pred=y_pred_te,
                test_cell=cell_arr[te], test_drug=df_long["drug_name"].values[te],
            )

        # Aggregate
        total_time = time.time() - t_start
        r2s = [m["r2"] for m in fold_metrics.values()]
        rmses = [m["rmse"] for m in fold_metrics.values()]
        pccs = [m["pcc"] for m in fold_metrics.values()]

        summary = {
            "mean_r2": round(float(np.mean(r2s)), 4),
            "std_r2": round(float(np.std(r2s)), 4),
            "mean_rmse": round(float(np.mean(rmses)), 4),
            "mean_pcc": round(float(np.mean(pccs)), 4),
            "pct_r2_positive": round(100 * sum(1 for r in r2s if r > 0) / len(r2s), 1),
        }

        log.info(f"\n  SUMMARY: {split_name}")
        log.info(f"    Mean R²:  {summary['mean_r2']:+.4f} ± {summary['std_r2']:.4f}")
        log.info(f"    Mean RMSE: {summary['mean_rmse']:.4f}")
        log.info(f"    Mean PCC:  {summary['mean_pcc']:.4f}")
        log.info(f"    R²>0: {sum(1 for r in r2s if r > 0)}/{len(r2s)} folds ({total_time:.0f}s)")

        result = {
            "model": "XGB_paired_CLAMP",
            "split": split_name,
            "n_folds": len(fold_metrics),
            "per_fold": fold_metrics,
            "summary": summary,
        }
        out_path = os.path.join(OUT_DIR, f"{split_name}_results.json")
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        log.info(f"  Saved: {out_path}")

    log.info("\nDone.")


if __name__ == "__main__":
    main()

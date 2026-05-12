"""DummyDrugAvg baseline — predict each drug's training-set mean ln(IC50).

This is the trivial baseline that, per Codicè/Pancotti et al. 2025
(J. Cheminformatics 17, 2025) and Garai et al. 2026 (Commun Chem 9:106),
already gets pair-pooled Pearson r ≈ 0.85 on warm-start GDSC random splits
— matching most published "SOTA" numbers despite knowing nothing about
cells, drugs, or biology beyond drug identity. Including this row in our
headline table reframes the field's reported numbers as "barely above
drug-mean" and makes our hard-split numbers stand out.

For each (split, fold):
  1. Compute the mean ln(IC50) per drug across train cells.
  2. For each test (cell, drug) pair, predict that drug's training mean.
  3. Drugs unseen in train fall back to the global training mean.

Reports R² / Pearson r / RMSE pair-pooled across folds, per split.

Usage:
    python scripts/baseline_dummy_drug_avg.py
    python scripts/baseline_dummy_drug_avg.py --splits histology_blind site_blind
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error, r2_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parent.parent
TRAIN_DIR = REPO / "data" / "training"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+",
                    default=["random_5fold", "histology_blind", "site_blind"])
    ap.add_argument("--out", default="results/baseline_dummy_drug_avg.json")
    args = ap.parse_args()

    # 1. Load long pair table — has cell_line, drug_name, ic50
    log.info("Loading long_cell_drug_pairs.csv.gz ...")
    df_long = pd.read_csv(TRAIN_DIR / "long_cell_drug_pairs.csv.gz",
                          usecols=["cell_line", "drug_name", "ic50"])
    log.info(f"  {len(df_long):,} pairs, {df_long['cell_line'].nunique()} cells, "
             f"{df_long['drug_name'].nunique()} drugs")

    # 2. Load wide cell ordering — split JSONs use integer indices into this
    df_wide = pd.read_csv(TRAIN_DIR / "wide_cell_embeddings_ic50.csv.gz",
                          usecols=["cell_line"])
    wide_cells = df_wide["cell_line"].tolist()

    # Build cell-line -> long-table-row-mask once
    long_cells = df_long["cell_line"].values

    summary = {}
    for split in args.splits:
        path = TRAIN_DIR / "splits" / f"{split}.json"
        with open(path) as f:
            split_data = json.load(f)

        log.info(f"\n=== {split} ({len(split_data)} folds) ===")
        per_fold = []
        all_y_true, all_y_pred = [], []

        for fold_name, fold_def in split_data.items():
            train_idx = np.asarray(fold_def["train"], dtype=int)
            test_idx = np.asarray(fold_def["test"], dtype=int)
            train_cells = set(wide_cells[i] for i in train_idx)
            test_cells_set = set(wide_cells[i] for i in test_idx)

            tr = np.array([c in train_cells for c in long_cells])
            te = np.array([c in test_cells_set for c in long_cells])

            if te.sum() == 0:
                continue

            # Per-drug training means
            train_df = df_long[tr]
            drug_means = train_df.groupby("drug_name")["ic50"].mean()
            global_mean = float(train_df["ic50"].mean())

            test_df = df_long[te]
            y_true = test_df["ic50"].values.astype(np.float64)
            y_pred = test_df["drug_name"].map(drug_means).fillna(global_mean).values

            r2 = float(r2_score(y_true, y_pred))
            rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
            pcc = float(pearsonr(y_true, y_pred)[0])

            per_fold.append({
                "fold": fold_name, "r2": r2, "rmse": rmse, "pcc": pcc,
                "n_test": int(len(y_true)),
                "n_drugs_unseen_in_train": int(test_df["drug_name"].isin(drug_means.index).sum() == 0),
            })
            all_y_true.append(y_true); all_y_pred.append(y_pred)

            log.info(f"  {fold_name}: R²={r2:+.4f}  PCC={pcc:+.4f}  RMSE={rmse:.4f}  n={len(y_true)}")

        # Pooled across folds
        y_true_pool = np.concatenate(all_y_true)
        y_pred_pool = np.concatenate(all_y_pred)
        pooled = {
            "r2": float(r2_score(y_true_pool, y_pred_pool)),
            "pcc": float(pearsonr(y_true_pool, y_pred_pool)[0]),
            "rmse": float(np.sqrt(mean_squared_error(y_true_pool, y_pred_pool))),
            "n_pooled": int(len(y_true_pool)),
        }
        # Mean of fold metrics (matches how Arch I reports)
        mean_metrics = {
            "r2_mean": float(np.mean([f["r2"] for f in per_fold])),
            "r2_std": float(np.std([f["r2"] for f in per_fold])),
            "pcc_mean": float(np.mean([f["pcc"] for f in per_fold])),
            "pcc_std": float(np.std([f["pcc"] for f in per_fold])),
            "rmse_mean": float(np.mean([f["rmse"] for f in per_fold])),
        }
        log.info(f"  Across folds: R² = {mean_metrics['r2_mean']:+.4f} ± {mean_metrics['r2_std']:.4f}  "
                 f"PCC = {mean_metrics['pcc_mean']:+.4f} ± {mean_metrics['pcc_std']:.4f}")
        log.info(f"  Pair-pooled: R² = {pooled['r2']:+.4f}  PCC = {pooled['pcc']:+.4f}  "
                 f"RMSE = {pooled['rmse']:.4f}  (n={pooled['n_pooled']:,})")

        summary[split] = {
            "per_fold": per_fold,
            "across_folds_mean": mean_metrics,
            "pair_pooled": pooled,
        }

    # Final report card
    print("\n" + "=" * 78)
    print("DummyDrugAvg baseline summary (predict each drug's training mean ln(IC50))")
    print("=" * 78)
    print(f"{'Split':<20} {'Mean-of-folds R²':>20} {'Pair-pooled PCC':>20}")
    for split in args.splits:
        if split not in summary:
            continue
        m = summary[split]["across_folds_mean"]
        p = summary[split]["pair_pooled"]
        print(f"{split:<20} {m['r2_mean']:+12.4f} ± {m['r2_std']:.4f}  {p['pcc']:+18.4f}")

    out_path = REPO / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()

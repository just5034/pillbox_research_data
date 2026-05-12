"""CpGPT representation probing.

Tests whether frozen CpGPT cell embeddings linearly encode:
  1. Primary tissue site (13 classes)
  2. Histology (multiple classes)
  3. Mutation status of key driver genes (TP53, BRAF, KRAS, PIK3CA, ...)
  4. Mean methylation level (sanity regression)

A high probe accuracy supports the claim that CpGPT implicitly captures
genetic and tissue identity. Critical for the mutation redundancy story.

Usage:
    python probe_cpgpt_representations.py
"""

from __future__ import annotations

import json
import logging
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, r2_score
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.preprocessing import LabelEncoder, StandardScaler

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

EMB_DIR = "embeddings"
TRAIN_DIR = "data/training"
DATA_DIR = "data/processed"
OUT_DIR = "results/cpgpt_probing"

SEED = 42


def load_cpgpt_embeddings():
    """Load CpGPT cell embeddings aligned to wide format cell lines."""
    df_wide = pd.read_csv(
        os.path.join(TRAIN_DIR, "wide_cell_embeddings_ic50.csv.gz"),
        usecols=["cell_line", "primary site", "primary histology", "cosmic_id"],
    )
    cpgpt_cols = [f"cpgpt_{i}" for i in range(512)]
    df_full = pd.read_csv(
        os.path.join(TRAIN_DIR, "wide_cell_embeddings_ic50.csv.gz"),
        usecols=["cell_line"] + cpgpt_cols,
    )
    df = df_wide.merge(df_full, on="cell_line", how="inner")
    cpgpt = df[cpgpt_cols].values.astype(np.float32)
    log.info(f"Loaded CpGPT embeddings: {cpgpt.shape} for {len(df)} cells")
    return df, cpgpt


def probe_classification(X, y, label_name, n_folds=5):
    """5-fold CV linear probe accuracy + F1 for a categorical label."""
    if isinstance(y[0], str):
        le = LabelEncoder()
        y = le.fit_transform(y)
        n_classes = len(le.classes_)
    else:
        n_classes = len(set(y))

    # Filter classes with too few samples
    counts = np.bincount(y)
    valid = counts >= n_folds
    if valid.sum() < n_classes:
        valid_classes = np.where(valid)[0]
        mask = np.isin(y, valid_classes)
        X = X[mask]
        y = y[mask]
        log.info(f"  {label_name}: filtered to {valid.sum()} classes ({mask.sum()}/{len(mask)} samples)")

    if len(X) < 20 or len(set(y)) < 2:
        return None

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    accs, f1s = [], []
    for tr, te in skf.split(X, y):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr])
        X_te = scaler.transform(X[te])
        clf = LogisticRegression(max_iter=2000, C=1.0, random_state=SEED)
        clf.fit(X_tr, y[tr])
        pred = clf.predict(X_te)
        accs.append(accuracy_score(y[te], pred))
        f1s.append(f1_score(y[te], pred, average="macro", zero_division=0))

    chance = 1.0 / len(set(y))
    return {
        "label": label_name,
        "n_classes": int(len(set(y))),
        "n_samples": int(len(X)),
        "accuracy": round(float(np.mean(accs)), 4),
        "f1_macro": round(float(np.mean(f1s)), 4),
        "chance": round(float(chance), 4),
        "fold_above_chance_ratio": round(float(np.mean(accs) / chance), 2),
    }


def probe_binary(X, y, label_name, n_folds=5):
    """5-fold CV for binary mutation status (0/1)."""
    y = np.asarray(y, dtype=int)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)

    if n_pos < n_folds or n_neg < n_folds:
        return None

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    accs, f1s = [], []
    for tr, te in skf.split(X, y):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr])
        X_te = scaler.transform(X[te])
        clf = LogisticRegression(max_iter=2000, C=1.0, random_state=SEED)
        clf.fit(X_tr, y[tr])
        pred = clf.predict(X_te)
        accs.append(accuracy_score(y[te], pred))
        f1s.append(f1_score(y[te], pred, zero_division=0))

    return {
        "label": label_name,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "accuracy": round(float(np.mean(accs)), 4),
        "f1": round(float(np.mean(f1s)), 4),
        "majority_baseline": round(float(max(n_pos, n_neg) / len(y)), 4),
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    log.info("=" * 60)
    log.info("CpGPT Representation Probing")
    log.info("=" * 60)

    df, cpgpt = load_cpgpt_embeddings()
    results = {}

    # Probe 1: Tissue site
    log.info("\n--- Probe 1: Primary site ---")
    sites = df["primary site"].fillna("Unknown").values
    r = probe_classification(cpgpt, sites, "primary_site")
    if r:
        log.info(f"  acc={r['accuracy']:.4f}, F1={r['f1_macro']:.4f}, "
                 f"chance={r['chance']:.4f}, ratio={r['fold_above_chance_ratio']:.1f}x")
        results["primary_site"] = r

    # Probe 2: Histology
    log.info("\n--- Probe 2: Primary histology ---")
    histo = df["primary histology"].fillna("Unknown").values
    r = probe_classification(cpgpt, histo, "primary_histology")
    if r:
        log.info(f"  acc={r['accuracy']:.4f}, F1={r['f1_macro']:.4f}, "
                 f"chance={r['chance']:.4f}, ratio={r['fold_above_chance_ratio']:.1f}x")
        results["primary_histology"] = r

    # Probe 3: Mutation status of key driver genes
    log.info("\n--- Probe 3: Driver gene mutation status ---")
    mut_path = os.path.join(EMB_DIR, "mutation_features.npy")
    mut_genes_path = os.path.join(EMB_DIR, "mutation_gene_list.json")

    if os.path.exists(mut_path) and os.path.exists(mut_genes_path):
        mut_features = np.load(mut_path)  # (n_wide_cells, n_mut_genes)
        with open(mut_genes_path) as f:
            mut_gene_list = json.load(f)
        log.info(f"  Mutation matrix: {mut_features.shape}, {len(mut_gene_list)} genes")

        # Check that mut_features rows align to df (wide_cell_embeddings_ic50 row order)
        df_wide = pd.read_csv(
            os.path.join(TRAIN_DIR, "wide_cell_embeddings_ic50.csv.gz"),
            usecols=["cell_line"],
        )
        wide_cells = df_wide["cell_line"].tolist()
        df_idx_map = {c: i for i, c in enumerate(df["cell_line"].tolist())}
        wide_to_df = np.array([df_idx_map.get(c, -1) for c in wide_cells])
        valid = wide_to_df >= 0
        cpgpt_aligned = cpgpt[wide_to_df[valid]]
        mut_aligned = mut_features[valid]

        driver_genes = ["TP53", "KRAS", "BRAF", "PIK3CA", "PTEN", "EGFR",
                        "APC", "RB1", "CDKN2A", "MYC", "BRCA1", "BRCA2",
                        "NRAS", "STK11", "NF1", "ATM", "CDH1"]

        gene_results = []
        for gene in driver_genes:
            if gene not in mut_gene_list:
                continue
            gi = mut_gene_list.index(gene)
            y = mut_aligned[:, gi]
            r = probe_binary(cpgpt_aligned, y, gene)
            if r:
                lift = r["accuracy"] - r["majority_baseline"]
                log.info(f"  {gene:8s}: acc={r['accuracy']:.4f} (+{lift:+.4f} vs majority "
                         f"{r['majority_baseline']:.4f}), F1={r['f1']:.4f}, "
                         f"n_pos={r['n_pos']}/{r['n_pos']+r['n_neg']}")
                gene_results.append(r)
        results["driver_mutations"] = gene_results
    else:
        log.info("  Mutation features not found locally — skip")
        log.info("  (Run on Delta where embeddings/mutation_features.npy exists)")

    # Save
    out_path = os.path.join(OUT_DIR, "probing_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    log.info(f"\nSaved: {out_path}")

    log.info("\nDone.")


if __name__ == "__main__":
    main()

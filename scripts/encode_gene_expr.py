"""
Encode Gene Expression: PCA Embeddings for GNN Node Features
=============================================================

Applies PCA to gene expression data from the multi-omics dataset to produce
per-cell-line embeddings for use as gene node features in the CpG-Gene
heterogeneous graph.

Two PCA variants are saved:
  1. RMT-optimal: Marchenko-Pastur cutoff selects the number of signal
     components automatically (typically 60-100 dims for this dataset).
  2. Fixed 128-dim: As specified in the development plan for GNN input.

Both use StandardScaler before PCA (recommended for expression data with
heterogeneous gene scales).

Outputs (in embeddings/):
  - pca_expr_128.npy          (987 x 128) fixed-dim embeddings
  - pca_expr_rmt.npy          (987 x K)   RMT-selected embeddings
  - pca_expr_metadata.json    fit parameters, explained variance, gene list
  - pca_model_128.pkl         fitted scaler + PCA (for transforming new data)
  - pca_model_rmt.pkl         fitted scaler + PCA (RMT variant)
  - figures/pca_expr_*.png    validation plots

Usage:
    python encode_gene_expr.py
    python encode_gene_expr.py --data-dir data --out-dir embeddings
    python encode_gene_expr.py --no-figures

Prerequisites:
    pip install numpy pandas scikit-learn matplotlib seaborn
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import sys
from pathlib import Path

# Resolve repo root (parent of scripts/)
ROOT_DIR = Path(__file__).resolve().parent.parent
os.chdir(ROOT_DIR)

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger("encode_gene_expr")

# =============================================================================
# CONSTANTS
# =============================================================================

FIXED_K = 128          # Fixed dimensionality for GNN pipeline
RANDOM_STATE = 42
FIGURE_DPI = 300

# =============================================================================
# LOGGING
# =============================================================================

def setup_logging(log_file: Path) -> None:
    """Configure dual logging to file and stdout."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    handlers = [
        logging.FileHandler(log_file, mode="w"),
        logging.StreamHandler(sys.stdout),
    ]
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=handlers,
    )


# =============================================================================
# DATA LOADING
# =============================================================================

def load_expression_data(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load gene expression matrix and metadata from multi-omics dataset.

    Parameters
    ----------
    data_dir : Path
        Root data directory containing processed/ subfolder.

    Returns
    -------
    expr_df : pd.DataFrame
        Gene expression matrix (N_samples x N_genes).
    meta_df : pd.DataFrame
        Sample metadata (primary site, histology, cosmic_id).
    """
    path = data_dir / "processed" / "ml_with_gene_expr.csv.gz"
    logger.info(f"Loading data from {path}")
    df = pd.read_csv(path, index_col=0)

    expr_cols = sorted([c for c in df.columns if c.startswith("expr_")])
    meta_cols = ["primary site", "primary histology", "cosmic_id"]
    meta_cols = [c for c in meta_cols if c in df.columns]

    expr_df = df[expr_cols]
    meta_df = df[meta_cols] if meta_cols else pd.DataFrame(index=df.index)

    logger.info(f"Expression matrix: {expr_df.shape[0]} samples x {expr_df.shape[1]} genes")
    logger.info(f"Missing values: {expr_df.isna().sum().sum()}")

    return expr_df, meta_df


# =============================================================================
# MARCHENKO-PASTUR THRESHOLD
# =============================================================================

def marchenko_pastur_k(eigenvalues: np.ndarray, n: int, p: int) -> int:
    """Determine number of signal components using Marchenko-Pastur law.

    Components with eigenvalues above the MP upper bound (lambda+) are
    considered signal rather than noise.

    Parameters
    ----------
    eigenvalues : np.ndarray
        Sorted eigenvalues from PCA (descending).
    n : int
        Number of samples.
    p : int
        Number of features.

    Returns
    -------
    k : int
        Number of signal components.
    """
    gamma = p / n
    lambda_plus = (1 + np.sqrt(gamma)) ** 2
    k = int(np.sum(eigenvalues > lambda_plus))
    logger.info(f"Marchenko-Pastur: gamma={gamma:.3f}, lambda+={lambda_plus:.3f}, K={k}")
    return max(k, 2)  # minimum 2 components


# =============================================================================
# PCA ENCODING
# =============================================================================

def fit_pca(
    expr_matrix: np.ndarray,
    n_components: int | None = None,
) -> tuple[np.ndarray, StandardScaler, PCA]:
    """Fit StandardScaler + PCA and return embeddings.

    Parameters
    ----------
    expr_matrix : np.ndarray
        Raw expression matrix (N x P).
    n_components : int or None
        Number of PCA components. None fits full PCA for eigenvalue analysis.

    Returns
    -------
    embeddings : np.ndarray
        Transformed data (N x n_components).
    scaler : StandardScaler
        Fitted scaler.
    pca : PCA
        Fitted PCA model.
    """
    scaler = StandardScaler()
    scaled = scaler.fit_transform(expr_matrix)

    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    embeddings = pca.fit_transform(scaled)

    var_explained = pca.explained_variance_ratio_.sum()
    logger.info(
        f"PCA({n_components}): {embeddings.shape[1]} components, "
        f"{var_explained:.1%} variance explained"
    )
    return embeddings, scaler, pca


# =============================================================================
# VALIDATION
# =============================================================================

def validate_embeddings(embeddings: np.ndarray, label: str) -> None:
    """Run sanity checks on produced embeddings."""
    assert embeddings.ndim == 2, f"{label}: expected 2D array"
    assert not np.isnan(embeddings).any(), f"{label}: contains NaN"
    assert not np.isinf(embeddings).any(), f"{label}: contains Inf"
    logger.info(
        f"{label}: shape={embeddings.shape}, "
        f"range=[{embeddings.min():.3f}, {embeddings.max():.3f}], "
        f"mean={embeddings.mean():.4f}, std={embeddings.std():.4f}"
    )


# =============================================================================
# FIGURES
# =============================================================================

def plot_validation(
    pca_full: PCA,
    embeddings_128: np.ndarray,
    embeddings_rmt: np.ndarray,
    rmt_k: int,
    meta_df: pd.DataFrame,
    fig_dir: Path,
) -> None:
    """Generate validation plots."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig_dir.mkdir(parents=True, exist_ok=True)

    # --- Fig 1: Scree plot with MP threshold ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    eigenvalues = pca_full.explained_variance_
    n_show = min(200, len(eigenvalues))
    ax = axes[0]
    ax.plot(range(1, n_show + 1), eigenvalues[:n_show], "b-", linewidth=1.5)
    n, p = embeddings_128.shape[0], len(eigenvalues)
    gamma = p / n
    lambda_plus = (1 + np.sqrt(gamma)) ** 2
    ax.axhline(y=lambda_plus, color="r", linestyle="--", label=f"MP λ+ = {lambda_plus:.2f}")
    ax.axvline(x=rmt_k, color="g", linestyle="--", alpha=0.7, label=f"RMT K = {rmt_k}")
    ax.axvline(x=FIXED_K, color="orange", linestyle="--", alpha=0.7, label=f"Fixed K = {FIXED_K}")
    ax.set_xlabel("Component")
    ax.set_ylabel("Eigenvalue")
    ax.set_title("Scree Plot with Marchenko-Pastur Threshold")
    ax.legend()
    ax.set_xlim(0, n_show)

    # Cumulative variance
    ax = axes[1]
    cumvar = np.cumsum(pca_full.explained_variance_ratio_)
    ax.plot(range(1, len(cumvar) + 1), cumvar, "b-", linewidth=1.5)
    ax.axvline(x=rmt_k, color="g", linestyle="--", alpha=0.7, label=f"RMT K={rmt_k} ({cumvar[rmt_k-1]:.1%})")
    ax.axvline(x=FIXED_K, color="orange", linestyle="--", alpha=0.7, label=f"K=128 ({cumvar[FIXED_K-1]:.1%})")
    ax.axhline(y=0.95, color="gray", linestyle=":", alpha=0.5, label="95% variance")
    ax.set_xlabel("Number of Components")
    ax.set_ylabel("Cumulative Variance Explained")
    ax.set_title("Cumulative Variance")
    ax.legend()
    ax.set_xlim(0, min(500, len(cumvar)))

    plt.tight_layout()
    plt.savefig(fig_dir / "pca_expr_scree.png", dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {fig_dir / 'pca_expr_scree.png'}")

    # --- Fig 2: PCA scatter colored by primary site ---
    if "primary site" in meta_df.columns:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        for ax, emb, title in [
            (axes[0], embeddings_128, f"PCA-128 (PC1 vs PC2)"),
            (axes[1], embeddings_rmt, f"PCA-RMT-{rmt_k} (PC1 vs PC2)"),
        ]:
            sites = meta_df["primary site"].values
            unique_sites = sorted(set(sites))
            # Top 10 sites by frequency
            from collections import Counter
            site_counts = Counter(sites)
            top_sites = [s for s, _ in site_counts.most_common(10)]

            for site in top_sites:
                mask = sites == site
                ax.scatter(
                    emb[mask, 0], emb[mask, 1],
                    label=site, alpha=0.6, s=20,
                )
            other_mask = ~np.isin(sites, top_sites)
            if other_mask.any():
                ax.scatter(
                    emb[other_mask, 0], emb[other_mask, 1],
                    label="Other", alpha=0.3, s=15, color="gray",
                )
            ax.set_xlabel("PC1")
            ax.set_ylabel("PC2")
            ax.set_title(title)
            ax.legend(fontsize=7, loc="best", ncol=2)

        plt.tight_layout()
        plt.savefig(fig_dir / "pca_expr_scatter_by_site.png", dpi=FIGURE_DPI, bbox_inches="tight")
        plt.close()
        logger.info(f"Saved: {fig_dir / 'pca_expr_scatter_by_site.png'}")

    # --- Fig 3: Reconstruction error vs K ---
    fig, ax = plt.subplots(figsize=(8, 5))
    ks = list(range(2, min(300, len(pca_full.components_)), 5))
    recon_errors = []
    full_components = pca_full.components_
    full_mean = pca_full.mean_
    # Use the scaled data we already have (from full PCA)
    # Reconstruction MSE = sum of eigenvalues of dropped components
    total_var = pca_full.explained_variance_.sum()
    for k in ks:
        residual_var = pca_full.explained_variance_[k:].sum()
        recon_errors.append(residual_var / len(pca_full.explained_variance_))

    ax.plot(ks, recon_errors, "b-", linewidth=1.5)
    ax.axvline(x=rmt_k, color="g", linestyle="--", alpha=0.7, label=f"RMT K={rmt_k}")
    ax.axvline(x=FIXED_K, color="orange", linestyle="--", alpha=0.7, label=f"Fixed K={FIXED_K}")
    ax.set_xlabel("Number of Components (K)")
    ax.set_ylabel("Mean Residual Variance")
    ax.set_title("Reconstruction Error vs Dimensionality")
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "pca_expr_reconstruction.png", dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {fig_dir / 'pca_expr_reconstruction.png'}")


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="PCA gene expression encoding")
    parser.add_argument("--data-dir", type=Path, default=Path("data"),
                        help="Root data directory (default: data)")
    parser.add_argument("--out-dir", type=Path, default=Path("embeddings"),
                        help="Output directory for embeddings (default: embeddings)")
    parser.add_argument("--no-figures", action="store_true",
                        help="Skip figure generation")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = Path("figures")

    setup_logging(out_dir / "pca_expr_encoding.log")
    logger.info("=" * 60)
    logger.info("Gene Expression PCA Encoding")
    logger.info("=" * 60)

    # --- Load data ---
    expr_df, meta_df = load_expression_data(args.data_dir)
    expr_matrix = expr_df.values.astype(np.float64)
    gene_names = list(expr_df.columns)
    sample_ids = list(expr_df.index)
    n_samples, n_genes = expr_matrix.shape

    # Handle any missing values
    nan_count = np.isnan(expr_matrix).sum()
    if nan_count > 0:
        logger.warning(f"Filling {nan_count} NaN values with column means")
        col_means = np.nanmean(expr_matrix, axis=0)
        nan_mask = np.isnan(expr_matrix)
        expr_matrix[nan_mask] = np.take(col_means, np.where(nan_mask)[1])

    # --- Step 1: Fit full PCA to get eigenvalues for RMT ---
    logger.info("Fitting full PCA for eigenvalue analysis...")
    scaler_full = StandardScaler()
    scaled_full = scaler_full.fit_transform(expr_matrix)
    pca_full = PCA(random_state=RANDOM_STATE)
    pca_full.fit(scaled_full)

    rmt_k = marchenko_pastur_k(pca_full.explained_variance_, n_samples, n_genes)

    # --- Step 2: Fit RMT-optimal PCA ---
    logger.info(f"Fitting RMT-optimal PCA (K={rmt_k})...")
    embeddings_rmt, scaler_rmt, pca_rmt = fit_pca(expr_matrix, n_components=rmt_k)
    validate_embeddings(embeddings_rmt, "PCA-RMT")

    # --- Step 3: Fit fixed 128-dim PCA ---
    logger.info(f"Fitting fixed PCA (K={FIXED_K})...")
    embeddings_128, scaler_128, pca_128 = fit_pca(expr_matrix, n_components=FIXED_K)
    validate_embeddings(embeddings_128, "PCA-128")

    # --- Save embeddings ---
    np.save(out_dir / "pca_expr_128.npy", embeddings_128)
    np.save(out_dir / "pca_expr_rmt.npy", embeddings_rmt)
    logger.info(f"Saved: {out_dir / 'pca_expr_128.npy'} {embeddings_128.shape}")
    logger.info(f"Saved: {out_dir / 'pca_expr_rmt.npy'} {embeddings_rmt.shape}")

    # --- Save fitted models (for transforming new data) ---
    with open(out_dir / "pca_model_128.pkl", "wb") as f:
        pickle.dump({"scaler": scaler_128, "pca": pca_128}, f)
    with open(out_dir / "pca_model_rmt.pkl", "wb") as f:
        pickle.dump({"scaler": scaler_rmt, "pca": pca_rmt}, f)
    logger.info("Saved fitted PCA models (.pkl)")

    # --- Save metadata ---
    cumvar_128 = pca_128.explained_variance_ratio_.sum()
    cumvar_rmt = pca_rmt.explained_variance_ratio_.sum()

    metadata = {
        "dataset": "ml_with_gene_expr.csv.gz",
        "n_samples": n_samples,
        "n_genes": n_genes,
        "gene_names": gene_names,
        "sample_ids": [str(s) for s in sample_ids],
        "random_state": RANDOM_STATE,
        "preprocessing": "StandardScaler (zero mean, unit variance)",
        "pca_128": {
            "n_components": FIXED_K,
            "variance_explained": float(cumvar_128),
            "shape": list(embeddings_128.shape),
        },
        "pca_rmt": {
            "n_components": rmt_k,
            "mp_lambda_plus": float((1 + np.sqrt(n_genes / n_samples)) ** 2),
            "variance_explained": float(cumvar_rmt),
            "shape": list(embeddings_rmt.shape),
        },
    }
    with open(out_dir / "pca_expr_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"Saved: {out_dir / 'pca_expr_metadata.json'}")

    # --- Summary ---
    logger.info("")
    logger.info("=" * 60)
    logger.info("SUMMARY")
    logger.info("=" * 60)
    logger.info(f"  Input:  {n_samples} samples x {n_genes} genes")
    logger.info(f"  PCA-128:  {embeddings_128.shape} ({cumvar_128:.1%} variance)")
    logger.info(f"  PCA-RMT:  {embeddings_rmt.shape} ({cumvar_rmt:.1%} variance)")
    logger.info(f"  RMT K:    {rmt_k} (Marchenko-Pastur cutoff)")
    logger.info(f"  Files saved to: {out_dir}/")

    # --- Figures ---
    if not args.no_figures:
        logger.info("Generating validation figures...")
        plot_validation(
            pca_full, embeddings_128, embeddings_rmt, rmt_k,
            meta_df, fig_dir,
        )
        logger.info("Figures saved.")

    logger.info("Done.")


if __name__ == "__main__":
    main()

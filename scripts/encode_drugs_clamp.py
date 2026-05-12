"""
Encode Drugs: CLAMP Contrastive Embeddings
============================================

Extracts frozen molecular embeddings from CLAMP (Contrastive Language-Assay
Molecule Pre-Training, Seidl et al., ICML 2023) for use as drug features
in the CpG-Gene heterogeneous graph pipeline.

CLAMP ranked 1st out of 24 molecular encoders in a comprehensive benchmark
(arXiv:2508.06199), the only model that statistically beats ECFP fingerprints.

Inputs:
  - data/processed/drug_smiles.csv    (drug_name, smiles columns)
    OR
  - embeddings/drug_index.csv         (fallback — from encode_drugs.py output)

Outputs (in embeddings/):
  - drug_clamp.npy              (N_drugs x 768) CLAMP embeddings
  - drug_clamp_metadata.json    drug names, SMILES, model info

Requirements (install in a Python 3.10 conda env — NOT 3.13):
    conda create -n clamp python=3.10
    conda activate clamp
    pip install git+https://github.com/ml-jku/clamp.git

    Dependencies pulled automatically:
      torch, rdkit, transformers, mhnreact (from ml-jku/mhn-react),
      clip (from openai/CLIP), nltk, scipy, scikit-learn, wandb, mlflow

    KNOWN ISSUE: CLAMP's setup.py imports `pkg_resources` which was removed
    in Python 3.12+. It will NOT install on Python 3.13. Use Python 3.10.

Usage:
    python scripts/encode_drugs_clamp.py
    python scripts/encode_drugs_clamp.py --device cuda:0
    python scripts/encode_drugs_clamp.py --no-figures

Notes:
  - CLAMP converts SMILES internally to 8192-dim concatenated fingerprints
    (Morgan count + RDKit count + MACCS), then projects via MLP to 768-dim
    contrastive embedding space (aligned with bioassay text via ChEMBL).
  - Model weights auto-download on first use (~100 MB).
  - CPU is fine for 314 drugs (seconds). GPU optional.
  - encode_smiles() uses torch.no_grad() by default (frozen encoder).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

# Resolve repo root (parent of scripts/)
ROOT_DIR = Path(__file__).resolve().parent.parent
os.chdir(ROOT_DIR)

import numpy as np
import pandas as pd

logger = logging.getLogger("encode_drugs_clamp")

# =============================================================================
# CONSTANTS
# =============================================================================

CLAMP_EMBED_DIM = 768   # CLAMP output dimension
FIGURE_DPI = 300
RANDOM_STATE = 42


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

def load_drug_smiles(data_dir: Path, embed_dir: Path) -> pd.DataFrame:
    """Load drug names and SMILES strings.

    Tries data/processed/drug_smiles.csv first, falls back to
    embeddings/drug_index.csv (output of encode_drugs.py).

    Returns
    -------
    df : pd.DataFrame
        DataFrame with 'drug_name' and 'smiles' columns.
    """
    # Primary source
    primary = data_dir / "processed" / "drug_smiles.csv"
    if primary.exists():
        df = pd.read_csv(primary)
        # Normalize column names
        col_map = {}
        for c in df.columns:
            cl = c.lower().strip()
            if "smiles" in cl:
                col_map[c] = "smiles"
            elif "drug" in cl or "name" in cl or "compound" in cl:
                col_map[c] = "drug_name"
        df = df.rename(columns=col_map)
        if "smiles" in df.columns:
            df = df.dropna(subset=["smiles"])
            logger.info(f"Loaded {len(df)} drugs from {primary}")
            return df

    # Fallback: drug_index.csv from encode_drugs.py
    fallback = embed_dir / "drug_index.csv"
    if fallback.exists():
        df = pd.read_csv(fallback)
        col_map = {}
        for c in df.columns:
            cl = c.lower().strip()
            if "smiles" in cl:
                col_map[c] = "smiles"
            elif "drug" in cl or "name" in cl:
                col_map[c] = "drug_name"
        df = df.rename(columns=col_map)
        if "smiles" in df.columns:
            df = df.dropna(subset=["smiles"])
            logger.info(f"Loaded {len(df)} drugs from {fallback}")
            return df

    logger.error(
        f"No drug SMILES found. Expected:\n"
        f"  {primary}\n"
        f"  {fallback}"
    )
    sys.exit(1)


# =============================================================================
# CLAMP ENCODING
# =============================================================================

def extract_clamp_embeddings(
    smiles_list: list[str],
    device: str = "cpu",
) -> np.ndarray:
    """Extract CLAMP embeddings for a list of SMILES strings.

    Parameters
    ----------
    smiles_list : list[str]
        SMILES strings for each drug.
    device : str
        'cpu' or 'cuda:0'.

    Returns
    -------
    embeddings : np.ndarray
        (N_drugs x 768) CLAMP embeddings.
    """
    try:
        import clamp
    except ImportError:
        logger.error(
            "CLAMP not installed. Install with:\n"
            "  pip install git+https://github.com/ml-jku/clamp.git\n"
            "\n"
            "Recommended: use a Python 3.10 conda environment:\n"
            "  conda create -n clamp python=3.10\n"
            "  conda activate clamp\n"
            "  pip install git+https://github.com/ml-jku/clamp.git"
        )
        sys.exit(1)

    logger.info(f"Loading CLAMP model (device={device})...")
    model = clamp.CLAMP(device=device)
    model.eval()

    logger.info(f"Encoding {len(smiles_list)} SMILES strings...")

    # CLAMP's encode_smiles handles batching internally
    # no_grad=True by default (frozen encoder)
    import torch
    embeddings_tensor = model.encode_smiles(smiles_list)

    embeddings = embeddings_tensor.detach().cpu().numpy()
    logger.info(f"CLAMP embeddings: {embeddings.shape}")

    return embeddings


# =============================================================================
# VALIDATION
# =============================================================================

def validate_embeddings(embeddings: np.ndarray, label: str) -> None:
    """Run sanity checks on produced embeddings."""
    assert embeddings.ndim == 2, f"{label}: expected 2D array"
    assert embeddings.shape[1] == CLAMP_EMBED_DIM, (
        f"{label}: expected {CLAMP_EMBED_DIM}-dim, got {embeddings.shape[1]}"
    )
    nan_count = np.isnan(embeddings).sum()
    if nan_count > 0:
        logger.warning(f"{label}: {nan_count} NaN values detected!")
    else:
        logger.info(f"{label}: no NaN values")
    logger.info(
        f"{label}: shape={embeddings.shape}, "
        f"range=[{embeddings.min():.3f}, {embeddings.max():.3f}], "
        f"mean={embeddings.mean():.4f}, std={embeddings.std():.4f}"
    )


# =============================================================================
# FIGURES
# =============================================================================

def plot_validation(
    embeddings: np.ndarray,
    drug_names: list[str],
    fig_dir: Path,
) -> None:
    """Generate validation plots for CLAMP embeddings."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # t-SNE of CLAMP embeddings
    ax = axes[0]
    if len(embeddings) > 5:
        perplexity = min(30, len(embeddings) - 1)
        tsne = TSNE(n_components=2, random_state=RANDOM_STATE, perplexity=perplexity)
        coords = tsne.fit_transform(embeddings)
        ax.scatter(coords[:, 0], coords[:, 1], alpha=0.5, s=15, c="steelblue")
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        ax.set_title(f"CLAMP Drug Embeddings (t-SNE, n={len(embeddings)})")

    # Embedding dimension variance
    ax = axes[1]
    dim_vars = np.var(embeddings, axis=0)
    ax.bar(range(min(50, len(dim_vars))), sorted(dim_vars, reverse=True)[:50],
           color="steelblue", edgecolor="none")
    ax.set_xlabel("Dimension (sorted by variance)")
    ax.set_ylabel("Variance")
    ax.set_title("Top-50 CLAMP Dimensions by Variance")

    plt.tight_layout()
    plt.savefig(fig_dir / "clamp_drug_embeddings.png", dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {fig_dir / 'clamp_drug_embeddings.png'}")

    # Compare CLAMP vs ECFP if both exist
    ecfp_path = Path("embeddings") / "drug_ecfp.npy"
    if ecfp_path.exists():
        ecfp = np.load(ecfp_path)
        if len(ecfp) == len(embeddings):
            fig, axes = plt.subplots(1, 2, figsize=(14, 6))

            # PCA of ECFP
            pca = PCA(n_components=2, random_state=RANDOM_STATE)
            ecfp_2d = pca.fit_transform(ecfp.astype(float))
            axes[0].scatter(ecfp_2d[:, 0], ecfp_2d[:, 1], alpha=0.5, s=15, c="coral")
            axes[0].set_title("ECFP-4 (PCA)")
            axes[0].set_xlabel("PC1")
            axes[0].set_ylabel("PC2")

            # PCA of CLAMP
            clamp_2d = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(embeddings)
            axes[1].scatter(clamp_2d[:, 0], clamp_2d[:, 1], alpha=0.5, s=15, c="steelblue")
            axes[1].set_title("CLAMP (PCA)")
            axes[1].set_xlabel("PC1")
            axes[1].set_ylabel("PC2")

            plt.suptitle("Drug Embedding Comparison: ECFP vs CLAMP")
            plt.tight_layout()
            plt.savefig(fig_dir / "clamp_vs_ecfp_comparison.png",
                        dpi=FIGURE_DPI, bbox_inches="tight")
            plt.close()
            logger.info(f"Saved: {fig_dir / 'clamp_vs_ecfp_comparison.png'}")


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="CLAMP drug encoding")
    parser.add_argument("--data-dir", type=Path, default=Path("data"),
                        help="Root data directory (default: data)")
    parser.add_argument("--out-dir", type=Path, default=Path("embeddings"),
                        help="Output directory (default: embeddings)")
    parser.add_argument("--device", default="cpu",
                        help="Device: cpu or cuda:0 (default: cpu)")
    parser.add_argument("--no-figures", action="store_true",
                        help="Skip figure generation")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = Path("figures")

    setup_logging(out_dir / "clamp_encoding.log")
    logger.info("=" * 60)
    logger.info("CLAMP Drug Encoding")
    logger.info("=" * 60)

    # --- Load drug SMILES ---
    drug_df = load_drug_smiles(args.data_dir, out_dir)

    drug_names = drug_df["drug_name"].tolist() if "drug_name" in drug_df.columns else []
    smiles_list = drug_df["smiles"].tolist()
    logger.info(f"Drugs to encode: {len(smiles_list)}")

    # --- Extract CLAMP embeddings ---
    embeddings = extract_clamp_embeddings(smiles_list, device=args.device)
    validate_embeddings(embeddings, "CLAMP")

    # --- Check for failed encodings (NaN rows) ---
    nan_rows = np.isnan(embeddings).any(axis=1)
    if nan_rows.any():
        n_failed = nan_rows.sum()
        logger.warning(f"{n_failed} drugs failed CLAMP encoding (NaN)")
        failed_names = [drug_names[i] for i in np.where(nan_rows)[0]] if drug_names else []
        if failed_names:
            logger.warning(f"Failed drugs: {failed_names[:10]}")

    # --- Save ---
    np.save(out_dir / "drug_clamp.npy", embeddings)
    logger.info(f"Saved: {out_dir / 'drug_clamp.npy'} {embeddings.shape}")

    metadata = {
        "model": "CLAMP (Seidl et al., ICML 2023)",
        "repo": "github.com/ml-jku/clamp",
        "embed_dim": CLAMP_EMBED_DIM,
        "n_drugs": len(smiles_list),
        "n_failed": int(nan_rows.sum()),
        "drug_names": drug_names,
        "smiles": smiles_list,
        "notes": [
            "Frozen encoder (no_grad=True), no fine-tuning",
            "Input: SMILES -> 8192-dim concat fingerprints (Morgan+RDKit+MACCS)",
            "Output: 768-dim contrastive embedding (aligned with bioassay text)",
            "Ranked 1/24 molecular encoders (arXiv:2508.06199)",
        ],
    }
    with open(out_dir / "drug_clamp_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    # --- Summary ---
    logger.info("")
    logger.info("=" * 60)
    logger.info("SUMMARY")
    logger.info("=" * 60)
    logger.info(f"  Input:     {len(smiles_list)} drugs with SMILES")
    logger.info(f"  Output:    {embeddings.shape} ({CLAMP_EMBED_DIM}-dim)")
    logger.info(f"  Failed:    {nan_rows.sum()}")
    logger.info(f"  Saved to:  {out_dir}/")

    # --- Figures ---
    if not args.no_figures:
        logger.info("Generating validation figures...")
        plot_validation(embeddings, drug_names, fig_dir)

    logger.info("Done.")


if __name__ == "__main__":
    main()

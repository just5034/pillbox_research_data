"""
Encode Methylation: CpGPT Foundation Model Embeddings
======================================================

Extracts per-sample embeddings from the CpGPT-100M methylation foundation
model for use as CpG node features (or sample-level representations) in the
CpG-Gene heterogeneous graph.

CpGPT (Camillo et al., bioRxiv 2024) is trained on 150K+ methylation
samples across 2000+ datasets from Illumina 450K/EPIC arrays.

Inputs:
  - data/processed/ml_with_gene_expr.csv.gz  (987 x 10K CpG beta values)

Outputs (in embeddings/):
  - cpgpt_sample_embeddings.npy   (987 x 512) per-sample CLS embeddings
  - cpgpt_metadata.json           probe mapping info, model config
  - figures/cpgpt_*.png           validation plots

Requirements (install on Delta HPC):
  pip install CpGPT       # requires Python >=3.10,<3.14
                           # pulls torch>=2.2, lightning, transformers,
                           # torchtune==0.3.1, pyarrow==20.0.0, boto3

Usage:
    python scripts/encode_methylation_cpgpt.py
    python scripts/encode_methylation_cpgpt.py --model large   # 100M params, 512-dim
    python scripts/encode_methylation_cpgpt.py --model small   # 2M params, 128-dim
    python scripts/encode_methylation_cpgpt.py --no-figures
    python scripts/encode_methylation_cpgpt.py --batch-size 32

Notes:
  - CpGPT maps CpG probe IDs (cg########) to genomic coordinates internally
    via the Illumina manifest. Our probes are from 450K arrays (fully supported).
  - The model retrieves pre-computed DNA language model embeddings (Nucleotide
    Transformer v2 500M) for flanking sequences. These are downloaded
    automatically on first run (~several GB).
  - Missing values are handled natively (no imputation needed).
  - GPU recommended but CPU works (slowly).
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

logger = logging.getLogger("encode_methylation")

# =============================================================================
# CONSTANTS
# =============================================================================

RANDOM_STATE = 42
FIGURE_DPI = 300
MAX_INPUT_LENGTH = 10_000  # CpGPT default; matches our 10K CpG sites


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
# DATA LOADING & PREPARATION
# =============================================================================

def load_methylation_data(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Load CpG methylation matrix from multi-omics dataset.

    Returns
    -------
    meth_df : pd.DataFrame
        Methylation beta values (N_samples x N_CpGs), columns are probe IDs.
    meta_df : pd.DataFrame
        Sample metadata.
    cpg_ids : list[str]
        CpG probe IDs (e.g., 'cg00000029').
    """
    path = data_dir / "processed" / "ml_with_gene_expr.csv.gz"
    logger.info(f"Loading data from {path}")
    df = pd.read_csv(path, index_col=0)

    cpg_cols = sorted([c for c in df.columns if c.startswith("cg")])
    meta_cols = [c for c in ["primary site", "primary histology", "cosmic_id"]
                 if c in df.columns]

    meth_df = df[cpg_cols]
    meta_df = df[meta_cols] if meta_cols else pd.DataFrame(index=df.index)

    logger.info(f"Methylation matrix: {meth_df.shape[0]} samples x {meth_df.shape[1]} CpGs")
    logger.info(f"Beta value range: [{meth_df.min().min():.4f}, {meth_df.max().max():.4f}]")
    logger.info(f"Missing values: {meth_df.isna().sum().sum()}")

    return meth_df, meta_df, cpg_cols


def prepare_cpgpt_input(meth_df: pd.DataFrame, tmp_dir: Path) -> Path:
    """Convert methylation DataFrame to Arrow format for CpGPT.

    CpGPT expects input as an Apache Arrow/Feather file with:
      - Rows: samples (indexed by sample ID)
      - Columns: CpG probe IDs (e.g., 'cg00000029')
      - Values: beta values (0-1)

    Parameters
    ----------
    meth_df : pd.DataFrame
        Methylation beta values.
    tmp_dir : Path
        Directory for temporary files.

    Returns
    -------
    arrow_path : Path
        Path to the saved Arrow file.
    """
    tmp_dir.mkdir(parents=True, exist_ok=True)
    arrow_path = tmp_dir / "methylation_input.arrow"
    meth_df.to_feather(arrow_path)
    logger.info(f"Saved Arrow input: {arrow_path} ({arrow_path.stat().st_size / 1e6:.1f} MB)")
    return arrow_path


# =============================================================================
# CpGPT INFERENCE
# =============================================================================

def setup_cpgpt_data(
    arrow_path: Path,
    processed_dir: Path,
    dependencies_dir: Path,
) -> None:
    """Preprocess Arrow file through CpGPT's data pipeline.

    CpGPT requires data to go through CpGPTDataSaver which:
      1. Maps CpG probe IDs to genomic coordinates (via Illumina manifest)
      2. Links each CpG to pre-computed DNA language model embeddings
      3. Creates memory-mapped files for efficient loading

    Parameters
    ----------
    arrow_path : Path
        Path to Arrow file with methylation beta values.
    processed_dir : Path
        Directory for processed output files.
    dependencies_dir : Path
        Directory for downloaded CpGPT dependencies.
    """
    from cpgpt.data.components.cpgpt_datasaver import CpGPTDataSaver
    from cpgpt.data.components.dna_llm_embedder import DNALLMEmbedder
    from cpgpt.data.components.illumina_methylation_prober import IlluminaMethylationProber

    logger.info("Setting up CpGPT data pipeline...")

    # Initialize components (these use the downloaded dependencies)
    embedder = DNALLMEmbedder(dependencies_dir=str(dependencies_dir))
    prober = IlluminaMethylationProber(
        dependencies_dir=str(dependencies_dir),
        embedder=embedder,
    )

    # Process the Arrow file
    datasaver = CpGPTDataSaver(
        data_paths=str(arrow_path),
        processed_dir=str(processed_dir),
    )
    datasaver.process_files(prober=prober, embedder=embedder)
    logger.info(f"Data processed to: {processed_dir}")


def extract_cpgpt_embeddings(
    processed_dir: Path,
    dependencies_dir: Path,
    model_size: str = "large",
    batch_size: int = 16,
    device: str = "auto",
) -> np.ndarray:
    """Run CpGPT inference to extract per-sample embeddings.

    Uses the CpGPTInferencer → CpGPTTrainer → CpGPTLitModule pipeline.
    The trainer.predict() method with predict_mode="forward" and
    return_keys=["sample_embedding"] extracts the CLS-token embedding.

    Parameters
    ----------
    processed_dir : Path
        Directory containing preprocessed data (from setup_cpgpt_data).
    dependencies_dir : Path
        Directory containing model weights and dependencies.
    model_size : str
        'large' (100M params, 512-dim) or 'small' (2M params, 128-dim).
    batch_size : int
        Inference batch size.
    device : str
        'auto', 'cuda', or 'cpu'.

    Returns
    -------
    embeddings : np.ndarray
        Per-sample embeddings (N_samples x embed_dim).
    """
    try:
        from cpgpt.infer.cpgpt_inferencer import CpGPTInferencer
    except ImportError:
        logger.error(
            "CpGPT not installed. Install with: pip install CpGPT\n"
            "Requires Python >=3.10,<3.14 and PyTorch >=2.2"
        )
        sys.exit(1)

    import torch

    # Determine accelerator
    if device == "auto":
        accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    else:
        accelerator = "gpu" if device.startswith("cuda") else "cpu"

    logger.info(f"Using accelerator: {accelerator}")

    # --- Step 1: Load model from local files (must be pre-downloaded) ---
    # Downloads should happen on the login node via download_cpgpt_model.py
    # Compute nodes typically have no internet access.
    weights_dir = Path(dependencies_dir) / "model" / "weights"
    config_dir = Path(dependencies_dir) / "model" / "config"
    ckpt_path = weights_dir / f"{model_size}.ckpt"
    config_path = config_dir / f"{model_size}.yaml"

    if not ckpt_path.exists() or not config_path.exists():
        logger.error(
            f"Model files not found:\n"
            f"  {ckpt_path} (exists={ckpt_path.exists()})\n"
            f"  {config_path} (exists={config_path.exists()})\n"
            f"\nDownload first on login node:\n"
            f"  python scripts/download_cpgpt_model.py --model {model_size}"
        )
        sys.exit(1)

    logger.info(f"Loading CpGPT model from {ckpt_path}...")

    # Try loading via CpGPTInferencer (may fail without S3 credentials — that's OK)
    try:
        inferencer = CpGPTInferencer(
            dependencies_dir=str(dependencies_dir),
            data_dir=str(processed_dir),
        )
        config = inferencer.load_cpgpt_config(str(config_path))
        model = inferencer.load_cpgpt_model(config, model_ckpt_path=str(ckpt_path))
    except Exception as e:
        logger.warning(f"CpGPTInferencer init warning (S3 access not needed for inference): {e}")
        # Load model directly via hydra
        import hydra
        from omegaconf import OmegaConf
        config = OmegaConf.load(str(config_path))
        from cpgpt.model.cpgpt_module import CpGPTLitModule
        model = hydra.utils.instantiate(config.model)
        ckpt = torch.load(str(ckpt_path), map_location=device)
        model.load_state_dict(ckpt.get("state_dict", ckpt), strict=False)
        model.to(device)
    model.eval()

    # --- Step 3: Create DataModule for prediction ---
    from cpgpt.data.cpgpt_datamodule import CpGPTDataModule

    datamodule = CpGPTDataModule(
        predict_dir=str(processed_dir),
        dependencies_dir=str(dependencies_dir),
        batch_size=batch_size,
        max_length=MAX_INPUT_LENGTH,
        num_workers=0,  # safe default for all platforms
    )

    # --- Step 4: Run prediction via CpGPTTrainer ---
    from cpgpt.trainer.cpgpt_trainer import CpGPTTrainer

    trainer = CpGPTTrainer(
        accelerator=accelerator,
        devices=1,
        precision="16-mixed" if accelerator == "gpu" else "32-true",
        logger=False,
    )

    logger.info("Running CpGPT inference (predict_mode='forward')...")
    # CpGPTTrainer.predict() injects kwargs as model attributes with "_predict" suffix
    # Output key is "sample_embedding" (singular, verified from source)
    results = trainer.predict(
        model=model,
        datamodule=datamodule,
        predict_mode="forward",
        return_keys=["sample_embedding"],
    )

    # results is a dict of concatenated tensors: {"sample_embedding": Tensor}
    if isinstance(results, dict):
        emb = results["sample_embedding"]
        if isinstance(emb, torch.Tensor):
            emb = emb.detach().cpu().numpy()
        embeddings = emb
    else:
        # Fallback: list of batch dicts (older API versions)
        all_embeddings = []
        for batch_output in results:
            if isinstance(batch_output, dict):
                e = batch_output["sample_embedding"]
            else:
                e = batch_output
            if isinstance(e, torch.Tensor):
                e = e.detach().cpu().numpy()
            all_embeddings.append(e)
        embeddings = np.concatenate(all_embeddings, axis=0)

    logger.info(f"Extracted embeddings: {embeddings.shape}")
    return embeddings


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
    embeddings: np.ndarray,
    meta_df: pd.DataFrame,
    fig_dir: Path,
) -> None:
    """Generate validation plots for CpGPT embeddings."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA

    fig_dir.mkdir(parents=True, exist_ok=True)

    # PCA of embeddings colored by primary site
    if "primary site" in meta_df.columns:
        fig, ax = plt.subplots(figsize=(10, 8))

        pca = PCA(n_components=2, random_state=RANDOM_STATE)
        coords = pca.fit_transform(embeddings)

        sites = meta_df["primary site"].values
        from collections import Counter
        site_counts = Counter(sites)
        top_sites = [s for s, _ in site_counts.most_common(10)]

        for site in top_sites:
            mask = sites == site
            ax.scatter(coords[mask, 0], coords[mask, 1],
                       label=site, alpha=0.6, s=25)

        other_mask = ~np.isin(sites, top_sites)
        if other_mask.any():
            ax.scatter(coords[other_mask, 0], coords[other_mask, 1],
                       label="Other", alpha=0.3, s=15, color="gray")

        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
        ax.set_title(f"CpGPT Embeddings ({embeddings.shape[1]}-dim) — PCA")
        ax.legend(fontsize=7, loc="best", ncol=2)

        plt.tight_layout()
        plt.savefig(fig_dir / "cpgpt_pca_by_site.png", dpi=FIGURE_DPI, bbox_inches="tight")
        plt.close()
        logger.info(f"Saved: {fig_dir / 'cpgpt_pca_by_site.png'}")

    # Embedding dimension statistics
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    dim_vars = np.var(embeddings, axis=0)
    ax.bar(range(min(50, len(dim_vars))), sorted(dim_vars, reverse=True)[:50])
    ax.set_xlabel("Dimension (sorted by variance)")
    ax.set_ylabel("Variance")
    ax.set_title("Top-50 Embedding Dimensions by Variance")

    ax = axes[1]
    ax.hist(embeddings.flatten(), bins=100, edgecolor="none", alpha=0.7)
    ax.set_xlabel("Embedding Value")
    ax.set_ylabel("Count")
    ax.set_title("Embedding Value Distribution")

    plt.tight_layout()
    plt.savefig(fig_dir / "cpgpt_embedding_stats.png", dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {fig_dir / 'cpgpt_embedding_stats.png'}")


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="CpGPT methylation encoding")
    parser.add_argument("--data-dir", type=Path, default=Path("data"),
                        help="Root data directory (default: data)")
    parser.add_argument("--out-dir", type=Path, default=Path("embeddings"),
                        help="Output directory (default: embeddings)")
    parser.add_argument("--model", choices=["large", "small"], default="large",
                        help="CpGPT model size: large=100M/512d, small=2M/128d (default: large)")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Inference batch size (default: 16)")
    parser.add_argument("--device", default="auto",
                        help="Device: auto, cuda, cpu (default: auto)")
    parser.add_argument("--deps-dir", type=Path, default=Path("cpgpt_deps"),
                        help="CpGPT dependencies dir for model weights + DNA embeddings (default: cpgpt_deps)")
    parser.add_argument("--no-figures", action="store_true",
                        help="Skip figure generation")
    parser.add_argument("--skip-preprocess", action="store_true",
                        help="Skip data preprocessing (use if already done)")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = Path("figures")
    processed_dir = Path("tmp_cpgpt_processed")
    deps_dir = args.deps_dir

    setup_logging(out_dir / "cpgpt_encoding.log")
    logger.info("=" * 60)
    logger.info("CpGPT Methylation Encoding")
    logger.info("=" * 60)

    # --- Load data ---
    meth_df, meta_df, cpg_ids = load_methylation_data(args.data_dir)

    # --- Step 1: Save as Arrow format ---
    arrow_dir = Path("tmp_cpgpt_arrow")
    arrow_path = prepare_cpgpt_input(meth_df, arrow_dir)

    # --- Step 2: Preprocess through CpGPT data pipeline ---
    if not args.skip_preprocess:
        logger.info("Preprocessing data through CpGPT pipeline...")
        logger.info("  (This downloads DNA LLM embeddings on first run — several GB)")
        setup_cpgpt_data(arrow_path, processed_dir, deps_dir)
    else:
        logger.info(f"Skipping preprocessing (using existing: {processed_dir})")

    # --- Step 3: Run CpGPT inference ---
    embeddings = extract_cpgpt_embeddings(
        processed_dir=processed_dir,
        dependencies_dir=deps_dir,
        model_size=args.model,
        batch_size=args.batch_size,
        device=args.device,
    )
    validate_embeddings(embeddings, f"CpGPT-{args.model}")

    # --- Save ---
    np.save(out_dir / "cpgpt_sample_embeddings.npy", embeddings)
    logger.info(f"Saved: {out_dir / 'cpgpt_sample_embeddings.npy'} {embeddings.shape}")

    embed_dim = embeddings.shape[1]
    metadata = {
        "model": f"CpGPT-{args.model}",
        "model_params": "100M" if args.model == "large" else "2M",
        "embed_dim": embed_dim,
        "n_samples": embeddings.shape[0],
        "n_cpgs_input": len(cpg_ids),
        "cpg_ids": cpg_ids,
        "sample_ids": [str(s) for s in meth_df.index.tolist()],
        "dataset": "ml_with_gene_expr.csv.gz",
        "array_platform": "Illumina HumanMethylation450K",
        "notes": [
            "Per-sample CLS embedding from frozen CpGPT",
            "No imputation — CpGPT ignores missing values natively",
            "Probe IDs mapped to genomic coordinates via Illumina manifest",
            "Data preprocessed via CpGPTDataSaver (probe mapping + DNA LLM embeddings)",
        ],
    }
    with open(out_dir / "cpgpt_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    # --- Summary ---
    logger.info("")
    logger.info("=" * 60)
    logger.info("SUMMARY")
    logger.info("=" * 60)
    logger.info(f"  Model:     CpGPT-{args.model} ({metadata['model_params']} params)")
    logger.info(f"  Input:     {meth_df.shape[0]} samples x {len(cpg_ids)} CpGs")
    logger.info(f"  Output:    {embeddings.shape} ({embed_dim}-dim embeddings)")
    logger.info(f"  Saved to:  {out_dir}/")

    # --- Figures ---
    if not args.no_figures:
        logger.info("Generating validation figures...")
        plot_validation(embeddings, meta_df, fig_dir)

    # --- Cleanup Arrow temp (keep processed for reruns) ---
    import shutil
    if arrow_dir.exists():
        shutil.rmtree(arrow_dir)
        logger.info(f"Cleaned up Arrow temp dir: {arrow_dir}")

    logger.info("Done.")
    logger.info(f"  NOTE: Processed data kept at {processed_dir} (use --skip-preprocess to reuse)")


if __name__ == "__main__":
    main()

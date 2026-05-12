"""
Extract Per-CpG Embeddings from CpGPT
======================================

CpGPT's encode_sample() pools per-CpG token embeddings into a single
sample embedding (CLS token). This script hooks into the transformer
encoder to capture the per-CpG embeddings BEFORE pooling.

Architecture (from model/components/model.py):
  1. locus_embeddings = encode_sequence(dna_embeddings)  # genomic context
  2. meth_embedding = meth_encoder(beta_values)           # methylation signal
  3. cpg_embeddings = locus_embeddings + meth_embedding   # combined
  4. cpg_embeddings = [CLS; cpg_embeddings]               # prepend CLS
  5. cpg_embeddings = transformer_encoder(cpg_embeddings)  # contextualize
  6. sample_embedding = cpg_embeddings[:, 0, :]            # CLS pooling (discards per-CpG)

We hook after step 5 and extract cpg_embeddings[:, 1:, :] (all tokens except CLS).

Output:
  - cpgpt_cpg_embeddings.npy   (987 x 10000 x 512) float16 (~9.5 GB)
  - cpgpt_cpg_embeddings_mean.npy (10000 x 512) float32 — mean across samples

Usage (SLURM GPU job):
    python scripts/extract_cpg_embeddings.py \
        --model large --batch-size 8 --device cuda:0 --skip-preprocess
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
os.chdir(ROOT_DIR)

logger = logging.getLogger("extract_cpg_emb")

MAX_INPUT_LENGTH = 10_000


def setup_logging(log_file: Path) -> None:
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract per-CpG embeddings from CpGPT")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("embeddings"))
    parser.add_argument("--model", choices=["large", "small"], default="large")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="Batch size (lower than sample extraction — more memory per batch)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--deps-dir", type=Path, default=Path("cpgpt_deps"))
    parser.add_argument("--skip-preprocess", action="store_true")
    parser.add_argument("--save-full", action="store_true", default=True,
                        help="Save full (N_samples x N_cpgs x embed_dim) tensor (default: True)")
    parser.add_argument("--no-save-full", action="store_false", dest="save_full",
                        help="Skip saving the full tensor, only save mean")
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(out_dir / "cpgpt_cpg_encoding.log")

    logger.info("=" * 60)
    logger.info("Per-CpG Embedding Extraction from CpGPT")
    logger.info("=" * 60)

    import torch
    from omegaconf import OmegaConf
    import hydra

    # Determine device
    if args.device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
        accelerator = "gpu" if device.startswith("cuda") else "cpu"
    logger.info(f"Device: {device} (accelerator: {accelerator})")

    # Load model
    weights_dir = args.deps_dir / "model" / "weights"
    config_dir = args.deps_dir / "model" / "config"
    ckpt_path = weights_dir / f"{args.model}.ckpt"
    config_path = config_dir / f"{args.model}.yaml"

    if not ckpt_path.exists() or not config_path.exists():
        logger.error(f"Model files not found: {ckpt_path}, {config_path}")
        sys.exit(1)

    logger.info(f"Loading CpGPT-{args.model} from {ckpt_path}...")
    config = OmegaConf.load(str(config_path))
    from cpgpt.model.cpgpt_module import CpGPTLitModule
    model = hydra.utils.instantiate(config.model)
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    model.load_state_dict(ckpt.get("state_dict", ckpt), strict=False)
    model.to(device)
    model.eval()

    # Identify the transformer encoder to hook
    net = model.net  # CpGPTModel backbone
    has_transformer = hasattr(net, "transformer_encoder")
    has_mamba = hasattr(net, "mamba_fwd_encoder")
    logger.info(f"Backbone: {type(net).__name__}, transformer={has_transformer}, mamba={has_mamba}")

    if not has_transformer:
        logger.error("Model does not have transformer_encoder — cannot hook. Aborting.")
        sys.exit(1)

    # Register forward hook to capture transformer output
    captured = {}

    def hook_fn(module, input, output):
        # output is cpg_embeddings after transformer: (batch, 1+N_cpgs, embed_dim)
        # [:, 1:, :] strips CLS token
        captured["cpg_embeddings"] = output[:, 1:, :].detach().cpu().to(torch.float16)

    hook = net.transformer_encoder.register_forward_hook(hook_fn)
    logger.info("Hook registered on transformer_encoder")

    # Create DataModule
    from cpgpt.data.cpgpt_datamodule import CpGPTDataModule

    processed_dir = Path("tmp_cpgpt_processed")
    datamodule = CpGPTDataModule(
        predict_dir=str(processed_dir),
        dependencies_dir=str(args.deps_dir),
        batch_size=args.batch_size,
        max_length=MAX_INPUT_LENGTH,
        num_workers=0,
    )
    datamodule.setup(stage="predict")
    dl = datamodule.predict_dataloader()
    logger.info(f"DataLoader: {len(dl)} batches, batch_size={args.batch_size}")

    # Run inference and collect per-CpG embeddings
    all_cpg_emb = []
    all_sample_emb = []

    logger.info("Running inference...")
    with torch.no_grad():
        for i, batch in enumerate(dl):
            # Move batch to device
            batch_device = {}
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch_device[k] = v.to(device)
                else:
                    batch_device[k] = v

            # Derive mask_na from NaN values in meth (same as model._get_meth_and_na_mask)
            meth = batch_device["meth"]
            mask_na = torch.isnan(meth)
            meth = meth.clone()
            meth[mask_na] = 0.0  # zero out NaNs before passing to model

            # encode_sequence converts raw DNA embeddings to sequence embeddings
            sequence_embeddings = net.encode_sequence(batch_device["dna_embeddings"])

            # encode_sample triggers the transformer (and our hook)
            _ = net.encode_sample(
                meth=meth,
                sequence_embeddings=sequence_embeddings,
                chroms=batch_device["chroms"],
                positions=batch_device["positions"],
                mask_na=mask_na,
            )

            cpg_emb = captured["cpg_embeddings"]  # (B, N_cpgs, embed_dim), float16
            all_cpg_emb.append(cpg_emb.numpy())

            if (i + 1) % 10 == 0 or (i + 1) == len(dl):
                logger.info(f"  Batch {i+1}/{len(dl)}, shape={cpg_emb.shape}")

    hook.remove()

    # Stack all batches
    cpg_embeddings = np.concatenate(all_cpg_emb, axis=0)
    logger.info(f"Per-CpG embeddings: {cpg_embeddings.shape} dtype={cpg_embeddings.dtype}")
    logger.info(f"  Size: {cpg_embeddings.nbytes / 1e9:.2f} GB")
    logger.info(f"  Range: [{cpg_embeddings.min():.4f}, {cpg_embeddings.max():.4f}]")
    logger.info(f"  NaN: {np.isnan(cpg_embeddings).sum()}, Inf: {np.isinf(cpg_embeddings).sum()}")

    # Save full tensor
    if args.save_full:
        full_path = out_dir / "cpgpt_cpg_embeddings.npy"
        np.save(full_path, cpg_embeddings)
        logger.info(f"Saved: {full_path} ({os.path.getsize(full_path) / 1e9:.2f} GB)")

    # Save mean across samples (compact, useful as static CpG node features)
    cpg_mean = cpg_embeddings.astype(np.float32).mean(axis=0)  # (N_cpgs, embed_dim)
    mean_path = out_dir / "cpgpt_cpg_embeddings_mean.npy"
    np.save(mean_path, cpg_mean)
    logger.info(f"Saved: {mean_path} shape={cpg_mean.shape}")

    # Save metadata
    # Load CpG IDs from existing metadata
    existing_meta_path = out_dir / "cpgpt_metadata.json"
    cpg_ids = []
    sample_ids = []
    if existing_meta_path.exists():
        with open(existing_meta_path) as f:
            existing = json.load(f)
        cpg_ids = existing.get("cpg_ids", [])
        sample_ids = existing.get("sample_ids", [])

    meta = {
        "model": f"CpGPT-{args.model}",
        "extraction": "per-CpG token embeddings (post-transformer, pre-CLS-pooling)",
        "shape_full": list(cpg_embeddings.shape),
        "shape_mean": list(cpg_mean.shape),
        "dtype_full": "float16",
        "dtype_mean": "float32",
        "embed_dim": int(cpg_embeddings.shape[-1]),
        "n_samples": int(cpg_embeddings.shape[0]),
        "n_cpgs": int(cpg_embeddings.shape[1]),
        "cpg_ids": cpg_ids,
        "sample_ids": sample_ids,
        "hook_target": "net.transformer_encoder",
        "notes": [
            "cpg_embeddings[:, 1:, :] from transformer output (CLS token excluded)",
            "Full tensor: per-sample per-CpG (changes with each cell line's methylation)",
            "Mean tensor: averaged across 987 samples (static CpG features)",
        ],
    }
    meta_path = out_dir / "cpgpt_cpg_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    logger.info(f"Saved: {meta_path}")

    logger.info("")
    logger.info("=" * 60)
    logger.info("SUMMARY")
    logger.info("=" * 60)
    logger.info(f"  Full: {cpg_embeddings.shape} float16 ({cpg_embeddings.nbytes / 1e9:.1f} GB)")
    logger.info(f"  Mean: {cpg_mean.shape} float32 ({cpg_mean.nbytes / 1e6:.1f} MB)")
    logger.info("Done.")


if __name__ == "__main__":
    main()

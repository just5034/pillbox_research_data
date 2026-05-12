"""Evaluate Architecture I on PRISM cross-dataset test pairs.

Loads a trained Arch I checkpoint, runs predictions on (cell, drug) pairs from
PRISM, and reports R², PCC, RMSE both globally and per-drug. Also reports the
correlation BETWEEN GDSC IC50 (training labels) and PRISM IC50 (test labels)
for the matched pairs — this gives an upper bound on cross-screen performance.

Usage:
    python evaluate_arch_i_on_prism.py \
        --checkpoint results/arch_i_combined/random_5fold_fold_0_best.pt \
        --eval_set data/processed/prism_eval_pairs.csv.gz
"""

from __future__ import annotations

import argparse
import json
import logging
import os

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_squared_error, r2_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

TRAIN_DIR = "data/training"
PROC_DIR = "data/processed"
GRAPH_DIR = "data/graphs"
EMB_DIR = "embeddings"
OUT_DIR = "results/prism_validation"


def load_arch_i_for_inference(checkpoint_path, drug_emb_dim, n_modules=20, device="cuda"):
    """Load Arch I checkpoint into a fresh model instance for inference."""
    from src.models.arch_i_film import ArchitectureI

    log.info(f"Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    else:
        state = ckpt

    # Strip torch.compile prefix
    state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}

    # Standard Arch I config used in our runs (from slurm/run_arch_i_combined_5fold.sbatch)
    model = ArchitectureI(
        gene_feat_dim=130,        # 1 expr + 128 PCA loadings + 1 propagation
        drug_emb_dim=drug_emb_dim,
        hidden_dim=64, num_layers=3, heads=4,
        dropout=0.3, n_modules=n_modules,
        cpgpt_dim=512, use_cpgpt_context=False,
    )
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        log.warning(f"  Missing keys: {len(missing)}")
    if unexpected:
        log.warning(f"  Unexpected keys: {len(unexpected)}")

    model.eval()
    model.to(device)
    return model


def build_data(device):
    """Load all required data: cells, drugs, embeddings, graph, modules."""
    log.info("Loading inference data...")
    from src.data.graph_dataset import DataCache
    cache = DataCache(drug_emb_name="clamp")

    expr_by_wide = cache.expr_matrix[cache.wide_to_expr].to(device)
    edge_index = cache.edge_index.to(device)
    n_genes = cache.n_genes

    # PCA gene loadings
    gene_loadings = cache.gene_loadings.to(device)
    gene_feat_dim = 1 + gene_loadings.shape[1]

    # RWR propagation
    prop_path = os.path.join(EMB_DIR, "propagation_features.npy")
    prop_raw = np.load(prop_path)
    row_max = prop_raw.max(axis=1, keepdims=True)
    row_max[row_max == 0] = 1.0
    propagation_by_wide = torch.tensor(prop_raw / row_max, dtype=torch.float32).to(device)

    # Augmented expression (same approach as Arch I training)
    expr_aug = torch.cat([expr_by_wide, propagation_by_wide], dim=1)

    n_genes_local = n_genes

    def _build_gene_features(cell_expr_aug):
        # cell_expr_aug: (n_cells, n_genes*2)
        if cell_expr_aug.dim() == 1:
            raw_expr = cell_expr_aug[:n_genes_local]
            base = torch.cat([raw_expr.unsqueeze(1), gene_loadings], dim=1)
            prop = cell_expr_aug[n_genes_local:2 * n_genes_local].unsqueeze(1)
            return torch.cat([base, prop], dim=1)
        else:
            n_cells = cell_expr_aug.shape[0]
            raw_expr = cell_expr_aug[:, :n_genes_local]
            expr_flat = raw_expr.reshape(-1, 1)
            loadings_rep = gene_loadings.unsqueeze(0).expand(n_cells, -1, -1).reshape(-1, gene_loadings.shape[1])
            base = torch.cat([expr_flat, loadings_rep], dim=1)
            prop = cell_expr_aug[:, n_genes_local:2 * n_genes_local].reshape(-1, 1)
            return torch.cat([base, prop], dim=1)

    # Module labels
    mod_path = os.path.join(GRAPH_DIR, "gene_module_labels.npy")
    module_labels_np = np.load(mod_path)
    n_modules = int(module_labels_np.max()) + 1
    module_labels_t = torch.tensor(module_labels_np, dtype=torch.long).to(device)

    # Drug-target module mask (inferred — same as training config)
    inferred_path = os.path.join(GRAPH_DIR, "drug_target_module_mask_inferred.npy")
    drug_target_module_mask = torch.tensor(
        np.load(inferred_path), dtype=torch.float32,
    ).to(device)

    return {
        "cache": cache,
        "expr_aug": expr_aug,
        "edge_index": edge_index,
        "n_genes": n_genes,
        "build_feat_fn": _build_gene_features,
        "module_labels": module_labels_t,
        "drug_target_module_mask": drug_target_module_mask,
        "n_modules": n_modules,
        "gene_feat_dim": gene_feat_dim,  # 129 (no propagation column)
    }


def predict_pairs(model, data, eval_pairs, device, chunk_size=4):
    """Run Arch I on PRISM eval pairs. Returns array of predictions."""
    cache = data["cache"]

    # Map cell line names → wide indices
    wide_cells = cache.wide_cell_lines
    wide_idx = {c: i for i, c in enumerate(wide_cells)}

    # Map drug names → drug embedding indices
    drug_idx_map = cache.drug_name_to_emb_idx

    # Filter eval_pairs to those whose cell and drug are in our model
    eval_pairs = eval_pairs.copy()
    eval_pairs["cell_idx"] = eval_pairs["cell_line"].map(wide_idx)
    eval_pairs["drug_idx"] = eval_pairs["drug_name"].map(drug_idx_map)

    n_before = len(eval_pairs)
    eval_pairs = eval_pairs.dropna(subset=["cell_idx", "drug_idx"])
    log.info(f"  Eval pairs after final filtering: {len(eval_pairs)}/{n_before}")

    if len(eval_pairs) == 0:
        return None

    eval_pairs["cell_idx"] = eval_pairs["cell_idx"].astype(int)
    eval_pairs["drug_idx"] = eval_pairs["drug_idx"].astype(int)

    # Encode all cells once
    log.info("  Encoding cells via Arch I GAT...")
    with torch.no_grad():
        node_embs = model.encode_all_cells(
            data["expr_aug"], data["edge_index"], data["n_genes"],
            chunk_size=chunk_size, build_feat_fn=data["build_feat_fn"],
        )
    log.info(f"  Cell node embeddings: {tuple(node_embs.shape)}")

    # Run prediction on all pairs in batches
    cell_idx_t = torch.tensor(eval_pairs["cell_idx"].values, dtype=torch.long, device=device)
    drug_idx_t = torch.tensor(eval_pairs["drug_idx"].values, dtype=torch.long, device=device)

    drug_emb_matrix = cache.drug_emb_matrix.to(device)

    preds = []
    batch_size = 2048
    n_batches = (len(eval_pairs) + batch_size - 1) // batch_size
    log.info(f"  Predicting on {len(eval_pairs)} pairs ({n_batches} batches)...")
    with torch.no_grad():
        for start in range(0, len(eval_pairs), batch_size):
            end = min(start + batch_size, len(eval_pairs))
            ci = cell_idx_t[start:end]
            di = drug_idx_t[start:end]
            pred = model.predict(
                node_embs, drug_emb_matrix, ci, di,
                module_labels=data["module_labels"],
                drug_target_module_mask=data["drug_target_module_mask"],
            )
            preds.append(pred.cpu().numpy())

    eval_pairs["arch_i_pred"] = np.concatenate(preds)
    return eval_pairs


def compute_metrics(y_true, y_pred, label=""):
    """Standard regression metrics."""
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    pcc, _ = pearsonr(y_true, y_pred)
    scc, _ = spearmanr(y_true, y_pred)
    out = {
        "r2": round(float(r2), 4),
        "rmse": round(float(rmse), 4),
        "pcc": round(float(pcc), 4),
        "scc": round(float(scc), 4),
        "n": int(len(y_true)),
    }
    log.info(f"  {label}: R²={r2:+.4f}, RMSE={rmse:.4f}, PCC={pcc:.4f}, SCC={scc:.4f}, n={len(y_true)}")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Arch I .pt checkpoint")
    parser.add_argument("--eval_set", default=os.path.join(PROC_DIR, "prism_eval_pairs.csv.gz"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out_dir", default=OUT_DIR)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)

    log.info("=" * 60)
    log.info("PRISM Cross-Dataset Evaluation of Architecture I")
    log.info("=" * 60)

    # Load PRISM eval pairs
    if not os.path.exists(args.eval_set):
        log.error(f"Eval set not found: {args.eval_set}")
        log.error("Run build_prism_evaluation_set.py first.")
        return 1

    eval_pairs = pd.read_csv(args.eval_set)
    log.info(f"PRISM eval pairs: {len(eval_pairs)}")

    # Build inference data
    data = build_data(device)
    cache = data["cache"]

    # Load model
    model = load_arch_i_for_inference(
        args.checkpoint, drug_emb_dim=cache.drug_emb_dim,
        n_modules=data["n_modules"], device=device,
    )

    # Run predictions
    eval_pairs_out = predict_pairs(model, data, eval_pairs, device)
    if eval_pairs_out is None:
        log.error("No matchable pairs after final filtering")
        return 1

    # Save predictions
    pred_path = os.path.join(args.out_dir, "prism_predictions.csv.gz")
    eval_pairs_out.to_csv(pred_path, index=False, compression="gzip")
    log.info(f"Saved predictions: {pred_path}")

    # Filter out inf/nan values (drugs that never reached IC50 get inf in PRISM)
    valid_mask = (
        np.isfinite(eval_pairs_out["prism_ic50"].values) &
        np.isfinite(eval_pairs_out["arch_i_pred"].values)
    )
    n_filtered = (~valid_mask).sum()
    if n_filtered > 0:
        log.info(f"\n  Filtered {n_filtered}/{len(eval_pairs_out)} pairs with inf/nan IC50")
        eval_pairs_out = eval_pairs_out[valid_mask].copy()

    # Global metrics
    log.info("\n--- Global metrics: Arch I (trained on GDSC) → PRISM IC50 ---")
    global_metrics = compute_metrics(
        eval_pairs_out["prism_ic50"].values,
        eval_pairs_out["arch_i_pred"].values,
        label="Global cross-screen",
    )

    # Also report the GDSC↔PRISM measurement consistency for these pairs
    # by joining with the GDSC IC50 ground truth
    df_long = pd.read_csv(os.path.join(TRAIN_DIR, "long_cell_drug_pairs.csv.gz"),
                          usecols=["cell_line", "drug_name", "ic50"])
    df_long = df_long.rename(columns={"ic50": "gdsc_ic50"})
    matched_with_gdsc = eval_pairs_out.merge(df_long, on=["cell_line", "drug_name"], how="inner")
    log.info(f"\nPairs with both GDSC and PRISM IC50: {len(matched_with_gdsc)}")
    if len(matched_with_gdsc) > 10:
        log.info("\n--- Upper bound: GDSC IC50 ↔ PRISM IC50 (measurement reproducibility) ---")
        gdsc_prism_corr = compute_metrics(
            matched_with_gdsc["prism_ic50"].values,
            matched_with_gdsc["gdsc_ic50"].values,
            label="GDSC↔PRISM",
        )
    else:
        gdsc_prism_corr = None

    # Per-drug metrics
    log.info("\n--- Per-drug PCC distribution ---")
    drug_metrics = []
    for drug, group in eval_pairs_out.groupby("drug_name"):
        if len(group) < 5:
            continue
        try:
            pcc, _ = pearsonr(group["prism_ic50"].values, group["arch_i_pred"].values)
            drug_metrics.append({
                "drug": drug, "n": int(len(group)), "pcc": round(float(pcc), 4),
            })
        except Exception:
            continue

    drug_metrics.sort(key=lambda x: x["pcc"], reverse=True)
    if drug_metrics:
        pccs = [d["pcc"] for d in drug_metrics if not np.isnan(d["pcc"])]
        log.info(f"  Drugs with ≥5 pairs: {len(drug_metrics)}")
        log.info(f"  Mean per-drug PCC: {np.mean(pccs):.4f}")
        log.info(f"  Median per-drug PCC: {np.median(pccs):.4f}")
        log.info(f"  Top 10 drugs by PCC:")
        for d in drug_metrics[:10]:
            log.info(f"    {d['drug']:30s} PCC={d['pcc']:+.4f} (n={d['n']})")

    # Save full results
    results = {
        "checkpoint": args.checkpoint,
        "global_metrics": global_metrics,
        "gdsc_prism_consistency": gdsc_prism_corr,
        "per_drug_metrics": drug_metrics,
        "n_eval_pairs": len(eval_pairs_out),
    }
    results_path = os.path.join(args.out_dir, "prism_evaluation_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    log.info(f"\nSaved: {results_path}")

    log.info("\nDone.")
    return 0


if __name__ == "__main__":
    exit(main())

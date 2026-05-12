"""Dump per-fold val + test predictions from existing Arch I random_5fold checkpoints.

Re-loads the .pt files in results/arch_i_multiseed/seed{7,123}/ and re-runs
inference on the same val/test splits used at training time, without
retraining. Emits a *_preds.npz next to each .pt with global cell_idx,
drug_idx, ground-truth ic50, predicted ic50, and resolved cell_line +
drug_name strings (so XGB-side predictions can be joined by name pair).

Val carve-out rule mirrors run_hard_splits.py / train_gnn.py: last 10% of
the fold's train_idx (cell-level) is the val set; the remaining 90% is
training. We don't actually re-train — we just need val predictions to fit
the ensemble mixing weight in scripts/run_ensemble_arch_i_xgb.py.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from torch.utils.data import DataLoader

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def build_arch_i(cache, args, arch_extras, device):
    from src.models.arch_i_film import ArchitectureI

    n_modules = arch_extras["n_modules"]
    use_cpgpt = arch_extras.get("use_cpgpt", False)

    prop_path = os.path.join("embeddings", "propagation_features.npy")
    extra_feat_dim = 0
    propagation_by_wide = None
    if args["use_propagation"] and os.path.exists(prop_path):
        prop_raw = np.load(prop_path)
        row_max = prop_raw.max(axis=1, keepdims=True)
        row_max[row_max == 0] = 1.0
        propagation_by_wide = torch.tensor(
            prop_raw / row_max, dtype=torch.float32
        ).to(device)
        extra_feat_dim += 1

    gene_loadings = None
    if cache.gene_loadings is not None and not args["no_pca_loadings"]:
        gene_loadings = cache.gene_loadings.to(device)
    gene_feat_dim = 1 + (gene_loadings.shape[1] if gene_loadings is not None else 0)
    total_gene_feat_dim = gene_feat_dim + extra_feat_dim

    model = ArchitectureI(
        gene_feat_dim=total_gene_feat_dim,
        drug_emb_dim=cache.drug_emb_dim,
        hidden_dim=args["hidden_dim"],
        num_layers=args["num_layers"],
        heads=args["heads"],
        dropout=args["dropout"],
        n_modules=n_modules,
        cpgpt_dim=512,
        use_cpgpt_context=use_cpgpt,
    ).to(device)

    return model, gene_loadings, propagation_by_wide


def make_encode_fns(model, cache, args, gene_loadings, propagation_by_wide, device):
    edge_index = cache.edge_index.to(device)
    n_genes = cache.n_genes
    expr_by_wide = cache.expr_matrix[cache.wide_to_expr].to(device)

    def _build_gene_features(cell_expr):
        if gene_loadings is None:
            return cell_expr.unsqueeze(1) if cell_expr.dim() == 1 else cell_expr.reshape(-1, 1)
        if cell_expr.dim() == 1:
            return torch.cat([cell_expr.unsqueeze(1), gene_loadings], dim=1)
        n_cells = cell_expr.shape[0]
        expr_flat = cell_expr.reshape(-1, 1)
        loadings_rep = gene_loadings.unsqueeze(0).expand(n_cells, -1, -1).reshape(-1, gene_loadings.shape[1])
        return torch.cat([expr_flat, loadings_rep], dim=1)

    expr_by_wide_local = expr_by_wide
    if args["sim_k"] > 0:
        from sklearn.neighbors import NearestNeighbors
        expr_np = expr_by_wide.cpu().numpy()
        nn_model = NearestNeighbors(n_neighbors=args["sim_k"] + 1, metric="cosine")
        nn_model.fit(expr_np)
        _, knn_idx = nn_model.kneighbors(expr_np)
        knn_idx = knn_idx[:, 1:]
        neighbor_mean = expr_np[knn_idx].mean(axis=1)
        smoothed = args["sim_alpha"] * expr_np + (1 - args["sim_alpha"]) * neighbor_mean
        expr_by_wide_local = torch.tensor(smoothed, dtype=torch.float32, device=device)

    if propagation_by_wide is not None:
        expr_aug_local = torch.cat([expr_by_wide_local, propagation_by_wide], dim=1)
        n_genes_loc = n_genes

        def feat_fn(cell_expr_aug):
            if cell_expr_aug.dim() == 1:
                raw_expr = cell_expr_aug[:n_genes_loc]
                base = _build_gene_features(raw_expr)
                prop = cell_expr_aug[n_genes_loc:2 * n_genes_loc].unsqueeze(1)
                return torch.cat([base, prop], dim=1)
            raw_expr = cell_expr_aug[:, :n_genes_loc]
            base = _build_gene_features(raw_expr)
            prop = cell_expr_aug[:, n_genes_loc:2 * n_genes_loc].reshape(-1, 1)
            return torch.cat([base, prop], dim=1)
    else:
        expr_aug_local = expr_by_wide_local
        feat_fn = _build_gene_features

    def encode_fn():
        return model.encode_all_cells(
            expr_aug_local, edge_index, n_genes,
            chunk_size=4, build_feat_fn=feat_fn,
        )

    return encode_fn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 123])
    parser.add_argument("--out_root", default="results/arch_i_multiseed")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cli_args = parser.parse_args()

    device = torch.device(cli_args.device)

    from src.data.graph_dataset import (
        DataCache, DrugResponseGraphDataset, collate_fn, load_split,
    )
    from src.models.trainer import Trainer

    cache = DataCache(drug_emb_name="clamp")

    # drug_idx → drug_name lookup
    emb_idx_to_drug = {v: k for k, v in cache.drug_name_to_emb_idx.items()}

    # Arch I extras. The multi-seed runs used --no_cpgpt_context and the
    # default explicit drug-target mask (NOT --infer_targets), per
    # results/arch_i_multiseed/seed*/random_5fold_fold_0_results.json args.
    dt_edge_path = os.path.join("data/graphs", "drug_target_edge_index.npy")
    mod_path = os.path.join("data/graphs", "gene_module_labels.npy")
    module_labels_np = np.load(mod_path)
    n_modules = int(module_labels_np.max()) + 1
    module_labels_t = torch.tensor(module_labels_np, dtype=torch.long).to(device)

    n_drugs_total = cache.drug_emb_matrix.shape[0]
    dt_edges = np.load(dt_edge_path)
    drug_target_module_mask = torch.zeros(n_drugs_total, n_modules, dtype=torch.float32)
    for i in range(dt_edges.shape[1]):
        drug_target_module_mask[dt_edges[0, i], module_labels_np[dt_edges[1, i]]] = 1.0
    drug_target_module_mask = drug_target_module_mask.to(device)
    arch_extras = {
        "n_modules": n_modules,
        "module_labels": module_labels_t,
        "drug_target_module_mask": drug_target_module_mask,
        "use_cpgpt": False,
        "cpgpt_by_wide": None,
    }

    # Hyperparams matching the original multi-seed runs (--no_cpgpt_context,
    # --use_propagation, --sim_k 5 --sim_alpha 0.5, hidden 64, num_layers 3)
    hparams = {
        "hidden_dim": 64, "num_layers": 3, "heads": 4, "dropout": 0.3,
        "use_propagation": True, "no_pca_loadings": False,
        "sim_k": 5, "sim_alpha": 0.5,
    }

    for seed in cli_args.seeds:
        seed_dir = os.path.join(cli_args.out_root, f"seed{seed}")
        if not os.path.isdir(seed_dir):
            log.warning(f"Skipping seed {seed}: {seed_dir} not found")
            continue

        for fold in range(5):
            fold_name = f"fold_{fold}"
            ckpt = os.path.join(seed_dir, f"random_5fold_{fold_name}_best.pt")
            if not os.path.exists(ckpt):
                log.warning(f"Skipping {ckpt}: not found")
                continue

            preds_out = os.path.join(seed_dir, f"random_5fold_{fold_name}_preds.npz")
            if os.path.exists(preds_out):
                log.info(f"  {preds_out} already exists, skipping")
                continue

            log.info(f"== seed={seed}, fold={fold_name} ==")
            train_idx, test_idx = load_split("random_5fold", fold_name)
            n_val = max(1, len(train_idx) // 10)
            val_idx = train_idx[-n_val:]

            val_ds = DrugResponseGraphDataset(cache, val_idx)
            test_ds = DrugResponseGraphDataset(cache, test_idx)
            val_loader = DataLoader(val_ds, batch_size=2048, shuffle=False, collate_fn=collate_fn)
            test_loader = DataLoader(test_ds, batch_size=2048, shuffle=False, collate_fn=collate_fn)

            model, gene_loadings, propagation_by_wide = build_arch_i(cache, hparams, arch_extras, device)
            state = torch.load(ckpt, map_location=device, weights_only=True)
            # Strip torch.compile's _orig_mod. prefix if present
            if any(k.startswith("_orig_mod.") for k in state.keys()):
                state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
            model.load_state_dict(state)
            log.info(f"  Loaded checkpoint: {ckpt}")

            encode_fn = make_encode_fns(model, cache, hparams, gene_loadings, propagation_by_wide, device)
            trainer = Trainer(
                model=model, device=device, encode_fn=encode_fn,
                encode_subset_fn=encode_fn,
                drug_emb_matrix=cache.drug_emb_matrix,
                use_amp=(device.type == "cuda"),
                lr_schedule="plateau",
            )
            trainer.extra_predict_kwargs = {
                "module_labels": arch_extras["module_labels"],
                "drug_target_module_mask": arch_extras["drug_target_module_mask"],
                "cpgpt_embeddings": None,
            }

            val_preds = trainer.predict_dataset(val_loader)
            test_preds = trainer.predict_dataset(test_loader)
            test_metrics = trainer.evaluate(test_loader)
            log.info(f"  test R²={test_metrics['r2']:+.4f}  PCC={test_metrics['pcc']:.4f}  n={test_metrics['n_samples']}")

            wide_cell_lines = np.array(cache.wide_cell_lines)
            val_cell_names = wide_cell_lines[val_preds["cell_idx"]]
            val_drug_names = np.array([emb_idx_to_drug[int(d)] for d in val_preds["drug_idx"]])
            test_cell_names = wide_cell_lines[test_preds["cell_idx"]]
            test_drug_names = np.array([emb_idx_to_drug[int(d)] for d in test_preds["drug_idx"]])

            np.savez(
                preds_out,
                val_cell_idx=val_preds["cell_idx"], val_drug_idx=val_preds["drug_idx"],
                val_cell=val_cell_names, val_drug=val_drug_names,
                val_true=val_preds["true"], val_pred=val_preds["pred"],
                test_cell_idx=test_preds["cell_idx"], test_drug_idx=test_preds["drug_idx"],
                test_cell=test_cell_names, test_drug=test_drug_names,
                test_true=test_preds["true"], test_pred=test_preds["pred"],
            )
            log.info(f"  Wrote: {preds_out}")

            del model, trainer
            if device.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

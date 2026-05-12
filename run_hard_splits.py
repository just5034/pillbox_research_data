"""Run Architecture A and B on hard splits (histology-blind, site-blind).

Iterates over all folds in each split, trains, evaluates, and saves
aggregated results. Designed to run in a single SLURM job.

Usage:
    python run_hard_splits.py --arch a --split histology_blind --device cuda
    python run_hard_splits.py --arch b --split site_blind --device cuda
    python run_hard_splits.py --arch a --split all --device cuda  # both splits
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

SEED = 42


def set_seed(seed=SEED):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_one_fold(arch, split_name, fold_name, cache, device, args, arch_extras=None):
    """Train and evaluate one fold. Returns test metrics dict or None on failure."""
    from src.data.graph_dataset import (
        DrugResponseGraphDataset, CellGroupedSampler, collate_fn, load_split,
    )
    from src.models.trainer import Trainer

    set_seed(getattr(args, "seed", SEED))

    train_idx, test_idx = load_split(split_name, fold_name)
    if len(test_idx) < 5:
        return None

    n_val = max(1, len(train_idx) // 10)
    val_idx = train_idx[-n_val:]
    train_idx = train_idx[:-n_val]

    train_ds = DrugResponseGraphDataset(cache, train_idx)
    val_ds = DrugResponseGraphDataset(cache, val_idx)
    test_ds = DrugResponseGraphDataset(cache, test_idx)

    # Use CellGroupedSampler for e2e training (arch d, e) or simple batches
    if arch in ("d", "e", "f", "i"):
        train_sampler = CellGroupedSampler(train_ds, cells_per_batch=2, shuffle=True)
        train_loader = DataLoader(train_ds, batch_sampler=train_sampler, collate_fn=collate_fn)
    else:
        train_loader = DataLoader(train_ds, batch_size=2048, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=2048, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=2048, shuffle=False, collate_fn=collate_fn)

    expr_by_wide = cache.expr_matrix[cache.wide_to_expr].to(device)

    # Gene PCA loadings
    gene_loadings = cache.gene_loadings.to(device) if cache.gene_loadings is not None and not args.no_pca_loadings else None
    gene_feat_dim = 1 + (gene_loadings.shape[1] if gene_loadings is not None else 0)

    def _build_gene_features(cell_expr):
        if gene_loadings is None:
            if cell_expr.dim() == 1:
                return cell_expr.unsqueeze(1)
            return cell_expr.reshape(-1, 1)
        if cell_expr.dim() == 1:
            return torch.cat([cell_expr.unsqueeze(1), gene_loadings], dim=1)
        else:
            n_cells, _ = cell_expr.shape
            expr_flat = cell_expr.reshape(-1, 1)
            loadings_rep = gene_loadings.unsqueeze(0).expand(n_cells, -1, -1).reshape(-1, gene_loadings.shape[1])
            return torch.cat([expr_flat, loadings_rep], dim=1)

    edge_index = cache.edge_index.to(device)
    n_genes = cache.n_genes

    # Expression-gated edge feature builder
    def _build_edge_attr(cell_expr_batch, edge_index_base, offsets):
        n_cells = cell_expr_batch.shape[0]
        edge_attrs = []
        for ci in range(n_cells):
            raw_expr = cell_expr_batch[ci]
            src_expr = raw_expr[edge_index_base[0]]
            dst_expr = raw_expr[edge_index_base[1]]
            ea = torch.sigmoid(src_expr + dst_expr)
            edge_attrs.append(ea)
        return torch.cat(edge_attrs).unsqueeze(1)

    # Similarity augmentation
    expr_by_wide_local = expr_by_wide
    if args.sim_k > 0:
        from sklearn.neighbors import NearestNeighbors
        expr_np = expr_by_wide.cpu().numpy()
        nn_model = NearestNeighbors(n_neighbors=args.sim_k + 1, metric="cosine")
        nn_model.fit(expr_np)
        _, knn_idx = nn_model.kneighbors(expr_np)
        knn_idx = knn_idx[:, 1:]
        neighbor_mean = expr_np[knn_idx].mean(axis=1)
        smoothed = args.sim_alpha * expr_np + (1 - args.sim_alpha) * neighbor_mean
        expr_by_wide_local = torch.tensor(smoothed, dtype=torch.float32, device=device)

    if arch == "a":
        from src.models.arch_a_gat import ArchitectureA
        model = ArchitectureA(
            gene_feat_dim=gene_feat_dim, drug_emb_dim=cache.drug_emb_dim,
            hidden_dim=args.hidden_dim, num_layers=args.num_layers,
            heads=args.heads, dropout=args.dropout,
        )

        def encode_fn():
            return model.encode_all_cells(expr_by_wide, edge_index, n_genes,
                                          chunk_size=4, build_feat_fn=_build_gene_features)

        def encode_subset_fn(cell_indices):
            return None  # not used for arch a in hard splits (no e2e)

    elif arch == "b":
        from src.models.arch_b_hgt import ArchitectureB
        model = ArchitectureB(
            cpg_in_dim=cache.cpg_embeddings.shape[1] + 1,
            gene_in_dim=gene_feat_dim, drug_emb_dim=cache.drug_emb_dim,
            hidden_dim=args.hidden_dim, num_layers=args.num_layers,
            heads=args.heads, dropout=args.dropout,
        )
        cpg_static = cache.cpg_embeddings.to(device)
        meth_by_wide = cache.meth_matrix[cache.wide_to_expr].to(device)
        reg_edge = cache.reg_edge_index.to(device)
        ppi_edge = cache.edge_index.to(device)
        n_cpgs = cache.n_cpgs

        def encode_fn():
            return model.encode_all_cells(
                cpg_static, meth_by_wide, expr_by_wide,
                reg_edge, ppi_edge, n_cpgs, n_genes, chunk_size=2,
                build_gene_feat_fn=_build_gene_features,
            )

        def encode_subset_fn(cell_indices):
            return None

    elif arch == "e":
        from src.models.arch_e_modpool import ArchitectureE
        n_modules = arch_extras["n_modules"]
        use_edge_dim = 1 if args.expr_gate_edges else None
        n_tissue = arch_extras.get("n_tissue_classes", 0)

        model = ArchitectureE(
            gene_feat_dim=gene_feat_dim, drug_emb_dim=cache.drug_emb_dim,
            hidden_dim=args.hidden_dim, num_layers=args.num_layers,
            heads=args.heads, dropout=args.dropout, n_modules=n_modules,
            edge_dim=use_edge_dim, n_tissue_classes=n_tissue,
        )
        build_ea = _build_edge_attr if args.expr_gate_edges else None

        def encode_fn():
            return model.encode_all_cells(expr_by_wide_local, edge_index, n_genes,
                                          chunk_size=4, build_feat_fn=_build_gene_features,
                                          build_edge_attr_fn=build_ea)

        def encode_subset_fn(cell_indices):
            n_uc = len(cell_indices)
            x = _build_gene_features(expr_by_wide_local[cell_indices])
            offsets = torch.arange(n_uc, device=device) * n_genes
            edge_batched = torch.cat([edge_index + off for off in offsets], dim=1)
            edge_attr = None
            if args.expr_gate_edges:
                edge_attr = _build_edge_attr(expr_by_wide_local[cell_indices], edge_index, offsets)
            node_embs = model.cell_encoder(x, edge_batched, pool=False, edge_attr=edge_attr)
            return node_embs.view(n_uc, n_genes, -1)

    elif arch == "f":
        from src.models.arch_f_spectral import ArchitectureF
        n_modules = arch_extras["n_modules"]
        model = ArchitectureF(
            gene_feat_dim=gene_feat_dim, drug_emb_dim=cache.drug_emb_dim,
            hidden_dim=args.hidden_dim, scales=(2, 5, 10),
            dropout=args.dropout, n_modules=n_modules,
            tucker_rank=32, vib_latent_dim=32, vib_beta=0.001,
        )

        def encode_fn():
            return model.encode_all_cells(expr_by_wide, edge_index, n_genes,
                                          chunk_size=4, build_feat_fn=_build_gene_features)

        def encode_subset_fn(cell_indices):
            n_uc = len(cell_indices)
            x = _build_gene_features(expr_by_wide[cell_indices])
            offsets = torch.arange(n_uc, device=device) * n_genes
            edge_batched = torch.cat([edge_index + off for off in offsets], dim=1)
            node_embs = model.cell_encoder(x, edge_batched, pool=False)
            return node_embs.view(n_uc, n_genes, -1)

    elif arch == "i":
        from src.models.arch_i_film import ArchitectureI
        n_modules = arch_extras["n_modules"]
        use_cpgpt = arch_extras.get("use_cpgpt", False)
        cpgpt_by_wide = arch_extras.get("cpgpt_by_wide", None)

        # Propagation features
        prop_path = os.path.join("embeddings", "propagation_features.npy")
        extra_feat_dim = 0
        if args.use_propagation and os.path.exists(prop_path):
            prop_raw = np.load(prop_path)
            row_max = prop_raw.max(axis=1, keepdims=True)
            row_max[row_max == 0] = 1.0
            propagation_by_wide = torch.tensor(prop_raw / row_max, dtype=torch.float32).to(device)
            extra_feat_dim += 1
        else:
            propagation_by_wide = None

        total_gene_feat_dim = gene_feat_dim + extra_feat_dim

        if propagation_by_wide is not None:
            expr_aug_local = torch.cat([expr_by_wide_local, propagation_by_wide], dim=1)
            n_genes_loc = n_genes

            def _build_gene_features_i(cell_expr_aug):
                if cell_expr_aug.dim() == 1:
                    raw_expr = cell_expr_aug[:n_genes_loc]
                    base = _build_gene_features(raw_expr)
                    prop = cell_expr_aug[n_genes_loc:2 * n_genes_loc].unsqueeze(1)
                    return torch.cat([base, prop], dim=1)
                else:
                    raw_expr = cell_expr_aug[:, :n_genes_loc]
                    base = _build_gene_features(raw_expr)
                    prop = cell_expr_aug[:, n_genes_loc:2 * n_genes_loc].reshape(-1, 1)
                    return torch.cat([base, prop], dim=1)

            feat_fn = _build_gene_features_i
        else:
            expr_aug_local = expr_by_wide_local
            feat_fn = _build_gene_features

        model = ArchitectureI(
            gene_feat_dim=total_gene_feat_dim,
            drug_emb_dim=cache.drug_emb_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            heads=args.heads,
            dropout=args.dropout,
            n_modules=n_modules,
            cpgpt_dim=512,
            use_cpgpt_context=use_cpgpt,
        )

        def encode_fn():
            return model.encode_all_cells(
                expr_aug_local, edge_index, n_genes,
                chunk_size=4, build_feat_fn=feat_fn,
            )

        def encode_subset_fn(cell_indices):
            n_uc = len(cell_indices)
            x = feat_fn(expr_aug_local[cell_indices])
            offsets = torch.arange(n_uc, device=device) * n_genes
            edge_batched = torch.cat([edge_index + off for off in offsets], dim=1)
            node_embs = model.cell_encoder(x, edge_batched, pool=False)
            return node_embs.view(n_uc, n_genes, -1)

    trainer = Trainer(
        model=model, device=device, encode_fn=encode_fn,
        encode_subset_fn=encode_subset_fn if arch in ("d", "e", "f", "i") else encode_fn,
        drug_emb_matrix=cache.drug_emb_matrix,
        lr=args.lr, weight_decay=1e-5, patience=30,
        use_amp=(device.type == "cuda"),
        accum_steps=16 if arch in ("d", "e", "f") else 8,
        lr_schedule="plateau",
        loss=args.loss,
    )

    # Attach arch-specific predict kwargs
    if arch in ("e", "f") and arch_extras:
        trainer.extra_predict_kwargs = {
            "module_labels": arch_extras["module_labels"],
            "drug_target_module_mask": arch_extras["drug_target_module_mask"],
        }
    elif arch == "i" and arch_extras:
        trainer.extra_predict_kwargs = {
            "module_labels": arch_extras["module_labels"],
            "drug_target_module_mask": arch_extras["drug_target_module_mask"],
            "cpgpt_embeddings": arch_extras.get("cpgpt_by_wide", None),
        }

    # Multi-task tissue
    if arch == "e" and args.multitask_site and "tissue_labels" in arch_extras:
        trainer.tissue_labels = arch_extras["tissue_labels"]
        trainer.tissue_weight = args.tissue_weight

    trainer.fit(train_loader, val_loader, epochs=200, log_every=50)
    test_metrics = trainer.evaluate(test_loader)
    preds = {
        "val": trainer.predict_dataset(val_loader),
        "test": trainer.predict_dataset(test_loader),
    }
    return test_metrics, preds, trainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", required=True, choices=["a", "b", "e", "f", "i"])
    parser.add_argument("--split", required=True, help="histology_blind, site_blind, or all")
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--no_pca_loadings", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--resume", action="store_true",
                        help="Skip folds that already have saved results (checkpoint/resume)")
    # Arch E v2 improvements
    parser.add_argument("--loss", default="mse", choices=["mse", "huber"])
    parser.add_argument("--infer_targets", action="store_true")
    parser.add_argument("--expr_gate_edges", action="store_true")
    parser.add_argument("--sim_k", type=int, default=0)
    parser.add_argument("--sim_alpha", type=float, default=0.5)
    parser.add_argument("--multitask_site", action="store_true")
    parser.add_argument("--tissue_weight", type=float, default=0.1)
    # Arch I (FiLM)
    parser.add_argument("--no_cpgpt_context", action="store_true")
    parser.add_argument("--use_propagation", action="store_true")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = parser.parse_args()

    if args.out_dir is None:
        args.out_dir = f"results/arch_{args.arch}"
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device(args.device)
    splits_dir = "data/training/splits"

    split_names = []
    if args.split == "all":
        split_names = ["histology_blind", "site_blind"]
    else:
        split_names = [args.split]

    arch_labels = {"a": "A (GAT)", "b": "B (HGT)", "e": "E (Module Pool)", "f": "F (Spectral+Tucker+VIB)", "i": "I (FiLM)"}
    log.info(f"Architecture {arch_labels[args.arch]} — Hard Splits")
    log.info(f"Splits: {split_names}")

    from src.data.graph_dataset import DataCache
    cache = DataCache(drug_emb_name="clamp")

    # Load arch-e extras if needed
    arch_extras = None
    if args.arch in ("e", "f", "i"):
        dt_edge_path = os.path.join("data/graphs", "drug_target_edge_index.npy")
        mod_path = os.path.join("data/graphs", "gene_module_labels.npy")
        if not os.path.exists(dt_edge_path):
            os.system("python build_drug_target_edges.py")
        if not os.path.exists(mod_path):
            from sklearn.cluster import KMeans
            loadings = np.load(os.path.join("embeddings", "pca_gene_loadings_128.npy"))
            km = KMeans(n_clusters=20, random_state=42, n_init=10)
            labels = km.fit_predict(loadings).astype(np.int64)
            np.save(mod_path, labels)

        dt_edges = np.load(dt_edge_path)
        module_labels_np = np.load(mod_path)
        n_modules = int(module_labels_np.max()) + 1
        module_labels_t = torch.tensor(module_labels_np, dtype=torch.long).to(device)

        n_drugs_total = cache.drug_emb_matrix.shape[0]
        if args.infer_targets:
            inferred_path = os.path.join("data/graphs", "drug_target_module_mask_inferred.npy")
            if not os.path.exists(inferred_path):
                os.system("python infer_drug_targets.py")
            drug_target_module_mask = torch.tensor(
                np.load(inferred_path), dtype=torch.float32,
            ).to(device)
        else:
            drug_target_module_mask = torch.zeros(n_drugs_total, n_modules, dtype=torch.float32)
            for i in range(dt_edges.shape[1]):
                drug_target_module_mask[dt_edges[0, i], module_labels_np[dt_edges[1, i]]] = 1.0
            drug_target_module_mask = drug_target_module_mask.to(device)

        n_with = (drug_target_module_mask.sum(dim=1) > 0).sum().item()

        arch_extras = {
            "n_modules": n_modules,
            "module_labels": module_labels_t,
            "drug_target_module_mask": drug_target_module_mask,
            "n_tissue_classes": 0,
            "use_cpgpt": False,
            "cpgpt_by_wide": None,
        }

        # Load CpGPT for Arch I if enabled
        if args.arch == "i" and not args.no_cpgpt_context:
            cpgpt_path = os.path.join("embeddings", "cpgpt_sample_embeddings.npy")
            if os.path.exists(cpgpt_path):
                cpgpt_all = np.load(cpgpt_path)
                arch_extras["cpgpt_by_wide"] = torch.tensor(
                    cpgpt_all[cache.wide_to_expr], dtype=torch.float32
                ).to(device)
                arch_extras["use_cpgpt"] = True
                log.info(f"  CpGPT context: {arch_extras['cpgpt_by_wide'].shape}")

        # Multi-task tissue labels
        if args.multitask_site:
            import pandas as pd
            df_wide = pd.read_csv(
                os.path.join("data/training", "wide_cell_embeddings_ic50.csv.gz"),
                usecols=["cell_line", "primary site"],
            )
            sites = df_wide["primary site"].values
            unique_sites = sorted(set(sites))
            site_to_idx = {s: i for i, s in enumerate(unique_sites)}
            n_tissue = len(unique_sites)
            arch_extras["n_tissue_classes"] = n_tissue
            arch_extras["tissue_labels"] = torch.tensor(
                [site_to_idx[s] for s in sites], dtype=torch.long,
            ).to(device)
            log.info(f"  Multi-task tissue: {n_tissue} classes")

        log.info(f"  Arch {args.arch.upper()} extras: {n_modules} modules, "
                 f"{dt_edges.shape[1]} drug-target edges, {n_with} drugs with targets")

    for split_name in split_names:
        with open(os.path.join(splits_dir, f"{split_name}.json")) as f:
            split_data = json.load(f)

        fold_names = list(split_data.keys())
        log.info(f"\n{'='*60}")
        log.info(f"Split: {split_name} ({len(fold_names)} folds)")
        log.info(f"{'='*60}")

        all_metrics = {}
        t_start = time.time()

        # Load checkpoint if resuming
        checkpoint_path = os.path.join(args.out_dir, f"{split_name}_checkpoint.json")
        if args.resume and os.path.exists(checkpoint_path):
            with open(checkpoint_path) as cf:
                all_metrics = json.load(cf)
            log.info(f"  Resuming: loaded {len(all_metrics)} completed folds from checkpoint")

        for i, fold_name in enumerate(fold_names):
            if fold_name in all_metrics:
                log.info(f"\n  [{i+1}/{len(fold_names)}] Fold: {fold_name} — skipped (already complete)")
                continue

            t0 = time.time()
            log.info(f"\n  [{i+1}/{len(fold_names)}] Fold: {fold_name} "
                     f"(test={len(split_data[fold_name]['test'])} cells)")

            ret = run_one_fold(args.arch, split_name, fold_name, cache, device, args, arch_extras)

            if ret is None:
                log.info(f"    Skipped (too few test samples)")
                continue

            metrics, preds, trainer = ret
            all_metrics[fold_name] = metrics
            log.info(f"    R²={metrics['r2']:+.4f}, RMSE={metrics['rmse']:.4f}, "
                     f"PCC={metrics['pcc']:.4f} ({time.time()-t0:.0f}s)")

            preds_path = os.path.join(args.out_dir, f"{split_name}_{fold_name}_preds.npz")
            np.savez(
                preds_path,
                val_cell_idx=preds["val"]["cell_idx"], val_drug_idx=preds["val"]["drug_idx"],
                val_true=preds["val"]["true"], val_pred=preds["val"]["pred"],
                test_cell_idx=preds["test"]["cell_idx"], test_drug_idx=preds["test"]["drug_idx"],
                test_true=preds["test"]["true"], test_pred=preds["test"]["pred"],
            )
            ckpt_path = os.path.join(args.out_dir, f"{split_name}_{fold_name}_best.pt")
            trainer.save_checkpoint(ckpt_path)

            # Save checkpoint summary after each fold
            with open(checkpoint_path, "w") as cf:
                json.dump(all_metrics, cf, indent=2)

        # Aggregate
        elapsed = time.time() - t_start
        r2s = [m["r2"] for m in all_metrics.values()]
        rmses = [m["rmse"] for m in all_metrics.values()]
        pccs = [m["pcc"] for m in all_metrics.values()]

        log.info(f"\n{'='*60}")
        log.info(f"SUMMARY: {split_name} ({len(all_metrics)} folds, {elapsed:.0f}s)")
        log.info(f"  Mean R²:  {np.mean(r2s):+.4f} ± {np.std(r2s):.4f}")
        log.info(f"  Mean RMSE: {np.mean(rmses):.4f}")
        log.info(f"  Mean PCC:  {np.mean(pccs):.4f}")
        log.info(f"  R²>0: {sum(1 for r in r2s if r > 0)}/{len(r2s)} folds")
        log.info(f"{'='*60}")

        # Save
        result = {
            "arch": args.arch,
            "split": split_name,
            "n_folds": len(all_metrics),
            "per_fold": all_metrics,
            "summary": {
                "mean_r2": round(float(np.mean(r2s)), 4),
                "std_r2": round(float(np.std(r2s)), 4),
                "mean_rmse": round(float(np.mean(rmses)), 4),
                "mean_pcc": round(float(np.mean(pccs)), 4),
                "pct_r2_positive": round(100 * sum(1 for r in r2s if r > 0) / len(r2s), 1),
            },
        }
        out_path = os.path.join(args.out_dir, f"{split_name}_results.json")
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        log.info(f"Saved: {out_path}")


if __name__ == "__main__":
    main()

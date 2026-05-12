"""Train GNN for drug response prediction.

Supports Architecture A (GAT on gene PPI) and Architecture B (HGT on CpG-Gene graph).

Usage:
    python train_gnn.py --arch a --split random_5fold --fold fold_0 --device cuda
    python train_gnn.py --arch b --split random_5fold --fold fold_0 --device cuda
"""

from __future__ import annotations

import argparse
import json
import logging
import os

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


def set_seed(seed: int = SEED) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description="Train GNN for drug response")
    parser.add_argument("--arch", default="a", choices=["a", "b", "c", "d", "e", "f", "g", "h", "i"],
                        help="Architecture: a-f=legacy, g=Dynamic, h=CrossAttn, i=FiLM")
    parser.add_argument("--split", default="random_5fold")
    parser.add_argument("--fold", default="fold_0")
    parser.add_argument("--drug_emb", default="clamp")
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--batch_size", type=int, default=2048,
                        help="Pairs per mini-batch for eval only")
    parser.add_argument("--cells_per_batch", type=int, default=2,
                        help="Unique cells per training batch (controls GNN memory)")
    parser.add_argument("--accum_steps", type=int, default=16,
                        help="Gradient accumulation steps")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out_dir", default=None, help="Output dir (default: results/arch_{a|b}_e2e)")
    parser.add_argument("--log_every", type=int, default=5)
    parser.add_argument("--cell_chunk", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--no_pca_loadings", action="store_true",
                        help="Disable PCA gene loadings (use raw 1d expression only)")
    parser.add_argument("--lr_schedule", default="cosine", choices=["cosine", "plateau"],
                        help="LR schedule: cosine (warmup+decay) or plateau (ReduceLROnPlateau)")
    # --- Arch E v2 improvements ---
    parser.add_argument("--loss", default="mse", choices=["mse", "huber"],
                        help="Loss function: mse or huber (SmoothL1, beta=2.0)")
    parser.add_argument("--infer_targets", action="store_true",
                        help="Use CLAMP-similarity inferred target masks for all drugs")
    parser.add_argument("--expr_gate_edges", action="store_true",
                        help="Expression-gated PPI edges (cell-type-specific graph)")
    parser.add_argument("--sim_k", type=int, default=0,
                        help="Cell-cell k-NN similarity smoothing (0=disabled, 5=TGSA-style)")
    parser.add_argument("--sim_alpha", type=float, default=0.5,
                        help="Smoothing weight: alpha*original + (1-alpha)*neighbor_mean")
    parser.add_argument("--multitask_site", action="store_true",
                        help="Multi-task auxiliary tissue site classification")
    parser.add_argument("--tissue_weight", type=float, default=0.1,
                        help="Weight for tissue classification auxiliary loss")
    # --- Arch H: drug cross-attention ---
    parser.add_argument("--no_cpgpt_context", action="store_true",
                        help="Disable CpGPT global context in Arch H (ablation)")
    parser.add_argument("--cross_attn_heads", type=int, default=4,
                        help="Number of cross-attention heads in Arch H")
    # --- Arch G: mutation-conditioned dynamic graph ---
    parser.add_argument("--use_propagation", action="store_true",
                        help="Use RWR propagation scores as additional gene node features")
    parser.add_argument("--sparse_bio_channels", default="none",
                        choices=["none", "mutations", "cpgs", "expression",
                                 "mut_cpg", "mut_expr", "cpg_expr", "all"],
                        help="Which biology-curated sparse channels to feed the sparse_bio_head (Tier 2).")
    parser.add_argument("--sparse_bio_hidden", type=int, default=64)
    parser.add_argument("--sparse_bio_out", type=int, default=32)
    parser.add_argument("--use_silencing", action="store_true",
                        help="Use epigenetic silencing in inactivation scores")
    parser.add_argument("--use_inactivation", action="store_true",
                        help="Use combined inactivation scores for edge masking")
    args = parser.parse_args()

    if args.out_dir is None:
        args.out_dir = f"results/arch_{args.arch}_e2e"

    set_seed(args.seed)
    device = torch.device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    arch_name = {
        "a": "Architecture A: GAT on Gene PPI",
        "b": "Architecture B: HGT on CpG-Gene Graph",
        "c": "Architecture C: GAT + Drug-Conditioned Attention",
        "d": "Architecture D: GAT + Drug-Target-Aware Readout",
        "e": "Architecture E: GAT + Module Pooling + Target Awareness",
        "f": "Architecture F: Spectral + Tucker + VIB + IRM",
        "g": "Architecture G: Mutation-Conditioned Dynamic Graph",
        "h": "Architecture H: Drug Cross-Attention over Graph-Enriched Genes",
        "i": "Architecture I: GAT + Drug FiLM Conditioning + Module Pooling",
    }
    log.info("=" * 60)
    log.info(arch_name[args.arch])
    log.info("=" * 60)
    log.info(f"  Split: {args.split} / {args.fold}")
    log.info(f"  Device: {device}")
    log.info(f"  Config: hidden={args.hidden_dim}, layers={args.num_layers}, "
             f"heads={args.heads}, lr={args.lr}, bs={args.batch_size}")

    # --- Load data ---
    from src.data.graph_dataset import (
        DataCache, DrugResponseGraphDataset, CellGroupedSampler, collate_fn, load_split,
    )

    train_idx, test_idx = load_split(args.split, args.fold)
    n_val = max(1, len(train_idx) // 10)
    val_idx = train_idx[-n_val:]
    train_idx = train_idx[:-n_val]
    log.info(f"  Train: {len(train_idx)} cells, Val: {len(val_idx)}, Test: {len(test_idx)}")

    cache = DataCache(drug_emb_name=args.drug_emb)

    train_ds = DrugResponseGraphDataset(cache, train_idx)
    val_ds = DrugResponseGraphDataset(cache, val_idx)
    test_ds = DrugResponseGraphDataset(cache, test_idx)

    # Training: group by cell line (controls unique cells per batch for memory)
    # Each batch = all drug pairs for `cells_per_batch` cells (~2 cells × ~270 drugs = ~540 pairs)
    train_sampler = CellGroupedSampler(train_ds, cells_per_batch=args.cells_per_batch, shuffle=True)
    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, collate_fn=collate_fn)
    # Eval: large batches are fine (no_grad encoding)
    val_loader = DataLoader(val_ds, batch_size=2048, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=2048, shuffle=False, collate_fn=collate_fn)
    log.info(f"  Train batches: {len(train_sampler)} (cells_per_batch={args.cells_per_batch})")

    # --- Build model + encode_fn ---
    expr_by_wide = cache.expr_matrix[cache.wide_to_expr].to(device)

    # Gene PCA loadings: static (5000, 128) features per gene node
    if args.no_pca_loadings or cache.gene_loadings is None:
        gene_loadings = None
    else:
        gene_loadings = cache.gene_loadings.to(device)
    gene_feat_dim = 1 + (gene_loadings.shape[1] if gene_loadings is not None else 0)  # 129 or 1
    log.info(f"  Gene feature dim: {gene_feat_dim} (1 expr + {gene_feat_dim - 1} PCA loadings)")

    def _build_gene_features(cell_expr: torch.Tensor) -> torch.Tensor:
        """Build per-gene node features: concat(per-cell expr, static PCA loadings).

        Parameters
        ----------
        cell_expr : Tensor (n_cells, n_genes) or (n_genes,)

        Returns
        -------
        Tensor (n_cells * n_genes, gene_feat_dim) or (n_genes, gene_feat_dim)
        """
        if gene_loadings is None:
            if cell_expr.dim() == 1:
                return cell_expr.unsqueeze(1)  # (n_genes, 1)
            return cell_expr.reshape(-1, 1)  # (n_cells*n_genes, 1)

        if cell_expr.dim() == 1:
            # Single cell: (n_genes,) → (n_genes, 129)
            return torch.cat([cell_expr.unsqueeze(1), gene_loadings], dim=1)
        else:
            # Multiple cells: (n_cells, n_genes) → (n_cells*n_genes, 129)
            n_cells, n_genes_dim = cell_expr.shape
            expr_flat = cell_expr.reshape(-1, 1)  # (n_cells*n_genes, 1)
            loadings_rep = gene_loadings.unsqueeze(0).expand(n_cells, -1, -1).reshape(-1, gene_loadings.shape[1])
            return torch.cat([expr_flat, loadings_rep], dim=1)

    # --- Similarity augmentation: smooth expression via cell-cell k-NN ---
    if args.sim_k > 0:
        from sklearn.neighbors import NearestNeighbors
        log.info(f"  Similarity augmentation: k={args.sim_k}, alpha={args.sim_alpha}")
        expr_np = expr_by_wide.cpu().numpy()
        nn_model = NearestNeighbors(n_neighbors=args.sim_k + 1, metric="cosine")
        nn_model.fit(expr_np)
        _, knn_idx = nn_model.kneighbors(expr_np)
        knn_idx = knn_idx[:, 1:]  # exclude self
        # Smooth: alpha * original + (1-alpha) * neighbor mean
        neighbor_mean = expr_np[knn_idx].mean(axis=1)
        smoothed = args.sim_alpha * expr_np + (1 - args.sim_alpha) * neighbor_mean
        expr_by_wide = torch.tensor(smoothed, dtype=torch.float32, device=device)
        log.info(f"  Expression smoothed with {args.sim_k}-NN neighbors")

    # --- Expression-gated edge feature builder ---
    def _build_edge_attr(cell_expr_batch, edge_index_base, offsets):
        """Compute expression-based edge features for batched cells.

        For each edge (i, j), edge_attr = sigmoid(expr_i + expr_j).
        Returns (n_edges_total, 1) tensor.
        """
        n_cells = cell_expr_batch.shape[0]
        n_edges_per_cell = edge_index_base.shape[1]
        edge_attrs = []
        for ci in range(n_cells):
            # Raw expression for this cell (first column if PCA features used)
            raw_expr = cell_expr_batch[ci]  # (n_genes,)
            src_expr = raw_expr[edge_index_base[0]]
            dst_expr = raw_expr[edge_index_base[1]]
            ea = torch.sigmoid(src_expr + dst_expr)
            edge_attrs.append(ea)
        return torch.cat(edge_attrs).unsqueeze(1)  # (total_edges, 1)

    if args.arch == "a":
        from src.models.arch_a_gat import ArchitectureA
        model = ArchitectureA(
            gene_feat_dim=gene_feat_dim, drug_emb_dim=cache.drug_emb_dim,
            hidden_dim=args.hidden_dim, num_layers=args.num_layers,
            heads=args.heads, dropout=args.dropout,
        )
        edge_index = cache.edge_index.to(device)
        n_genes = cache.n_genes
        chunk = args.cell_chunk

        def encode_fn():
            return model.encode_all_cells(expr_by_wide, edge_index, n_genes,
                                          chunk_size=chunk, build_feat_fn=_build_gene_features)

        def encode_subset_fn(cell_indices):
            """Encode a small subset of cells WITH grad."""
            n_uc = len(cell_indices)
            x = _build_gene_features(expr_by_wide[cell_indices])  # (n_uc*n_genes, gene_feat_dim)
            offsets = torch.arange(n_uc, device=device) * n_genes
            edge_batched = torch.cat([edge_index + off for off in offsets], dim=1)
            batch_vec = torch.repeat_interleave(
                torch.arange(n_uc, device=device), n_genes)
            return model.cell_encoder(x, edge_batched, batch_vec)

    elif args.arch == "b":
        assert cache.has_hetero, "Heterogeneous graph data not found. Run build_graph.py first."
        from src.models.arch_b_hgt import ArchitectureB
        model = ArchitectureB(
            cpg_in_dim=cache.cpg_embeddings.shape[1] + 1,  # 512 + 1 beta
            gene_in_dim=gene_feat_dim, drug_emb_dim=cache.drug_emb_dim,
            hidden_dim=args.hidden_dim, num_layers=args.num_layers,
            heads=args.heads, dropout=args.dropout,
        )
        cpg_static = cache.cpg_embeddings.to(device)
        meth_by_wide = cache.meth_matrix[cache.wide_to_expr].to(device)
        reg_edge = cache.reg_edge_index.to(device)
        ppi_edge = cache.edge_index.to(device)
        n_cpgs = cache.n_cpgs
        n_genes = cache.n_genes
        chunk = args.cell_chunk

        # Precompute edge_index_dict (shared, no per-cell variation)
        rev_edge = reg_edge.flip(0)
        edge_index_dict = {
            ("cpg", "regulates", "gene"): reg_edge,
            ("gene", "regulated_by", "cpg"): rev_edge,
            ("gene", "interacts", "gene"): ppi_edge,
        }

        def encode_fn():
            return model.encode_all_cells(
                cpg_static, meth_by_wide, expr_by_wide,
                reg_edge, ppi_edge, n_cpgs, n_genes, chunk_size=chunk,
                build_gene_feat_fn=_build_gene_features,
            )

        def encode_subset_fn(cell_indices):
            """Encode a small subset of cells WITH grad through HGT."""
            embs = []
            for ci in cell_indices:
                cpg_feat = torch.cat([cpg_static, meth_by_wide[ci].unsqueeze(1)], dim=1)
                gene_feat = _build_gene_features(expr_by_wide[ci])  # (n_genes, gene_feat_dim)
                x_dict = {"cpg": cpg_feat, "gene": gene_feat}
                embs.append(model.cell_encoder(x_dict, edge_index_dict))
            return torch.stack(embs)

    elif args.arch == "c":
        from src.models.arch_c_dca import ArchitectureC
        model = ArchitectureC(
            gene_feat_dim=gene_feat_dim, drug_emb_dim=cache.drug_emb_dim,
            hidden_dim=args.hidden_dim, num_layers=args.num_layers,
            heads=args.heads, dropout=args.dropout,
        )
        edge_index = cache.edge_index.to(device)
        n_genes = cache.n_genes
        chunk = args.cell_chunk

        def encode_fn():
            return model.encode_all_cells(expr_by_wide, edge_index, n_genes,
                                          chunk_size=chunk, build_feat_fn=_build_gene_features)

        def encode_subset_fn(cell_indices):
            """Encode a small subset of cells WITH grad, returning node embeddings."""
            n_uc = len(cell_indices)
            x = _build_gene_features(expr_by_wide[cell_indices])
            offsets = torch.arange(n_uc, device=device) * n_genes
            edge_batched = torch.cat([edge_index + off for off in offsets], dim=1)
            # Get node embeddings WITHOUT pooling, reshape to (n_cells, n_genes, node_dim)
            node_embs = model.cell_encoder(x, edge_batched, pool=False)
            return node_embs.view(n_uc, n_genes, -1)

    elif args.arch == "d":
        from src.models.arch_d_target import ArchitectureD

        # Load drug-target edges and pathway features
        dt_edge_path = os.path.join("data/graphs", "drug_target_edge_index.npy")
        dt_pw_path = os.path.join("data/graphs", "drug_pathway_onehot.npy")
        if not os.path.exists(dt_edge_path):
            log.info("  Drug-target edges not found, building...")
            os.system("python build_drug_target_edges.py")

        dt_edges = np.load(dt_edge_path)  # (2, n_dt_edges): [drug_emb_idx, gene_idx]
        dt_pw = np.load(dt_pw_path)  # (n_drugs, 24)
        n_pathways = dt_pw.shape[1]
        log.info(f"  Drug-target edges: {dt_edges.shape[1]}, pathways: {n_pathways}")

        # Build per-drug target mask: (n_drugs, n_genes) binary
        n_drugs_total = cache.drug_emb_matrix.shape[0]
        drug_target_mask = torch.zeros(n_drugs_total, cache.n_genes, dtype=torch.float32)
        for i in range(dt_edges.shape[1]):
            drug_target_mask[dt_edges[0, i], dt_edges[1, i]] = 1.0
        drug_target_mask = drug_target_mask.to(device)
        drug_pathway_feat = torch.tensor(dt_pw, dtype=torch.float32).to(device)
        n_with_targets = (drug_target_mask.sum(dim=1) > 0).sum().item()
        log.info(f"  Drugs with gene targets: {n_with_targets}/{n_drugs_total}")

        model = ArchitectureD(
            gene_feat_dim=gene_feat_dim, drug_emb_dim=cache.drug_emb_dim,
            hidden_dim=args.hidden_dim, num_layers=args.num_layers,
            heads=args.heads, dropout=args.dropout, n_pathways=n_pathways,
        )
        edge_index = cache.edge_index.to(device)
        n_genes = cache.n_genes
        chunk = args.cell_chunk

        def encode_fn():
            return model.encode_all_cells(expr_by_wide, edge_index, n_genes,
                                          chunk_size=chunk, build_feat_fn=_build_gene_features)

        def encode_subset_fn(cell_indices):
            n_uc = len(cell_indices)
            x = _build_gene_features(expr_by_wide[cell_indices])
            offsets = torch.arange(n_uc, device=device) * n_genes
            edge_batched = torch.cat([edge_index + off for off in offsets], dim=1)
            node_embs = model.cell_encoder(x, edge_batched, pool=False)
            return node_embs.view(n_uc, n_genes, -1)

    elif args.arch == "e":
        from src.models.arch_e_modpool import ArchitectureE

        # Load drug-target edges
        dt_edge_path = os.path.join("data/graphs", "drug_target_edge_index.npy")
        if not os.path.exists(dt_edge_path):
            log.info("  Drug-target edges not found, building...")
            os.system("python build_drug_target_edges.py")

        dt_edges = np.load(dt_edge_path)

        # Load or generate gene module labels
        mod_path = os.path.join("data/graphs", "gene_module_labels.npy")
        if os.path.exists(mod_path):
            module_labels_np = np.load(mod_path)
        else:
            log.info("  Generating gene module labels via k-means on PCA loadings...")
            from sklearn.cluster import KMeans
            loadings = np.load(os.path.join("embeddings", "pca_gene_loadings_128.npy"))
            km = KMeans(n_clusters=20, random_state=42, n_init=10)
            module_labels_np = km.fit_predict(loadings).astype(np.int64)
            np.save(mod_path, module_labels_np)

        n_modules = int(module_labels_np.max()) + 1
        module_labels_t = torch.tensor(module_labels_np, dtype=torch.long).to(device)
        log.info(f"  Gene modules: {n_modules}, Drug-target edges: {dt_edges.shape[1]}")

        # Build per-drug target MODULE mask: (n_drugs, n_modules)
        n_drugs_total = cache.drug_emb_matrix.shape[0]
        if args.infer_targets:
            inferred_path = os.path.join("data/graphs", "drug_target_module_mask_inferred.npy")
            if not os.path.exists(inferred_path):
                log.info("  Inferred target masks not found, generating...")
                os.system("python infer_drug_targets.py")
            drug_target_module_mask = torch.tensor(
                np.load(inferred_path), dtype=torch.float32,
            ).to(device)
            n_with = (drug_target_module_mask.sum(dim=1) > 0).sum().item()
            log.info(f"  Drugs with target modules (inferred): {n_with}/{n_drugs_total}")
        else:
            drug_target_module_mask = torch.zeros(n_drugs_total, n_modules, dtype=torch.float32)
            for i in range(dt_edges.shape[1]):
                drug_idx_val = dt_edges[0, i]
                gene_idx_val = dt_edges[1, i]
                module_id = module_labels_np[gene_idx_val]
                drug_target_module_mask[drug_idx_val, module_id] = 1.0
            drug_target_module_mask = drug_target_module_mask.to(device)
            n_with = (drug_target_module_mask.sum(dim=1) > 0).sum().item()
            log.info(f"  Drugs with target modules: {n_with}/{n_drugs_total}")

        # Multi-task tissue setup
        n_tissue_classes = 0
        tissue_labels_t = None
        if args.multitask_site:
            import pandas as pd
            df_wide = pd.read_csv(
                os.path.join("data/training", "wide_cell_embeddings_ic50.csv.gz"),
                usecols=["cell_line", "primary site"],
            )
            sites = df_wide["primary site"].values
            unique_sites = sorted(set(sites))
            site_to_idx = {s: i for i, s in enumerate(unique_sites)}
            n_tissue_classes = len(unique_sites)
            tissue_labels_t = torch.tensor(
                [site_to_idx[s] for s in sites], dtype=torch.long,
            ).to(device)
            log.info(f"  Multi-task tissue: {n_tissue_classes} classes")

        use_edge_dim = 1 if args.expr_gate_edges else None

        model = ArchitectureE(
            gene_feat_dim=gene_feat_dim, drug_emb_dim=cache.drug_emb_dim,
            hidden_dim=args.hidden_dim, num_layers=args.num_layers,
            heads=args.heads, dropout=args.dropout, n_modules=n_modules,
            edge_dim=use_edge_dim, n_tissue_classes=n_tissue_classes,
        )
        edge_index = cache.edge_index.to(device)
        n_genes = cache.n_genes
        chunk = args.cell_chunk

        build_ea = _build_edge_attr if args.expr_gate_edges else None

        def encode_fn():
            return model.encode_all_cells(expr_by_wide, edge_index, n_genes,
                                          chunk_size=chunk, build_feat_fn=_build_gene_features,
                                          build_edge_attr_fn=build_ea)

        def encode_subset_fn(cell_indices):
            n_uc = len(cell_indices)
            x = _build_gene_features(expr_by_wide[cell_indices])
            offsets = torch.arange(n_uc, device=device) * n_genes
            edge_batched = torch.cat([edge_index + off for off in offsets], dim=1)
            edge_attr = None
            if args.expr_gate_edges:
                edge_attr = _build_edge_attr(expr_by_wide[cell_indices], edge_index, offsets)
            node_embs = model.cell_encoder(x, edge_batched, pool=False, edge_attr=edge_attr)
            return node_embs.view(n_uc, n_genes, -1)

    elif args.arch == "f":
        from src.models.arch_f_spectral import ArchitectureF

        # Load drug-target edges
        dt_edge_path = os.path.join("data/graphs", "drug_target_edge_index.npy")
        if not os.path.exists(dt_edge_path):
            log.info("  Drug-target edges not found, building...")
            os.system("python build_drug_target_edges.py")

        dt_edges = np.load(dt_edge_path)

        # Load or generate gene module labels
        mod_path = os.path.join("data/graphs", "gene_module_labels.npy")
        if os.path.exists(mod_path):
            module_labels_np = np.load(mod_path)
        else:
            log.info("  Generating gene module labels via k-means on PCA loadings...")
            from sklearn.cluster import KMeans
            loadings = np.load(os.path.join("embeddings", "pca_gene_loadings_128.npy"))
            km = KMeans(n_clusters=20, random_state=42, n_init=10)
            module_labels_np = km.fit_predict(loadings).astype(np.int64)
            np.save(mod_path, module_labels_np)

        n_modules = int(module_labels_np.max()) + 1
        module_labels_t = torch.tensor(module_labels_np, dtype=torch.long).to(device)
        log.info(f"  Gene modules: {n_modules}, Drug-target edges: {dt_edges.shape[1]}")

        # Build per-drug target MODULE mask: (n_drugs, n_modules)
        n_drugs_total = cache.drug_emb_matrix.shape[0]
        drug_target_module_mask = torch.zeros(n_drugs_total, n_modules, dtype=torch.float32)
        for i in range(dt_edges.shape[1]):
            drug_idx_val = dt_edges[0, i]
            gene_idx_val = dt_edges[1, i]
            module_id = module_labels_np[gene_idx_val]
            drug_target_module_mask[drug_idx_val, module_id] = 1.0
        drug_target_module_mask = drug_target_module_mask.to(device)
        n_with = (drug_target_module_mask.sum(dim=1) > 0).sum().item()
        log.info(f"  Drugs with target modules: {n_with}/{n_drugs_total}")

        model = ArchitectureF(
            gene_feat_dim=gene_feat_dim, drug_emb_dim=cache.drug_emb_dim,
            hidden_dim=args.hidden_dim, scales=(2, 5, 10),
            dropout=args.dropout, n_modules=n_modules,
            tucker_rank=32, vib_latent_dim=32, vib_beta=0.001,
        )
        edge_index = cache.edge_index.to(device)
        n_genes = cache.n_genes
        chunk = args.cell_chunk

        def encode_fn():
            return model.encode_all_cells(expr_by_wide, edge_index, n_genes,
                                          chunk_size=chunk, build_feat_fn=_build_gene_features)

        def encode_subset_fn(cell_indices):
            n_uc = len(cell_indices)
            x = _build_gene_features(expr_by_wide[cell_indices])
            offsets = torch.arange(n_uc, device=device) * n_genes
            edge_batched = torch.cat([edge_index + off for off in offsets], dim=1)
            node_embs = model.cell_encoder(x, edge_batched, pool=False)
            return node_embs.view(n_uc, n_genes, -1)

    elif args.arch == "g":
        from src.models.arch_g_dynamic import ArchitectureG

        # Load drug-target edges and module labels (same as Arch E)
        dt_edge_path = os.path.join("data/graphs", "drug_target_edge_index.npy")
        if not os.path.exists(dt_edge_path):
            log.info("  Drug-target edges not found, building...")
            os.system("python build_drug_target_edges.py")
        dt_edges = np.load(dt_edge_path)

        mod_path = os.path.join("data/graphs", "gene_module_labels.npy")
        if os.path.exists(mod_path):
            module_labels_np = np.load(mod_path)
        else:
            log.info("  Generating gene module labels via k-means on PCA loadings...")
            from sklearn.cluster import KMeans
            loadings = np.load(os.path.join("embeddings", "pca_gene_loadings_128.npy"))
            km = KMeans(n_clusters=20, random_state=42, n_init=10)
            module_labels_np = km.fit_predict(loadings).astype(np.int64)
            np.save(mod_path, module_labels_np)

        n_modules = int(module_labels_np.max()) + 1
        module_labels_t = torch.tensor(module_labels_np, dtype=torch.long).to(device)
        log.info(f"  Gene modules: {n_modules}, Drug-target edges: {dt_edges.shape[1]}")

        # Drug-target module mask (support inferred targets like Arch E)
        n_drugs_total = cache.drug_emb_matrix.shape[0]
        if args.infer_targets:
            inferred_path = os.path.join("data/graphs", "drug_target_module_mask_inferred.npy")
            if not os.path.exists(inferred_path):
                log.info("  Inferred target masks not found, generating...")
                os.system("python infer_drug_targets.py")
            drug_target_module_mask = torch.tensor(
                np.load(inferred_path), dtype=torch.float32,
            ).to(device)
            n_with = (drug_target_module_mask.sum(dim=1) > 0).sum().item()
            log.info(f"  Drugs with target modules (inferred): {n_with}/{n_drugs_total}")
        else:
            drug_target_module_mask = torch.zeros(n_drugs_total, n_modules, dtype=torch.float32)
            for i in range(dt_edges.shape[1]):
                drug_idx_val = dt_edges[0, i]
                gene_idx_val = dt_edges[1, i]
                module_id = module_labels_np[gene_idx_val]
                drug_target_module_mask[drug_idx_val, module_id] = 1.0
            drug_target_module_mask = drug_target_module_mask.to(device)
            n_with = (drug_target_module_mask.sum(dim=1) > 0).sum().item()
            log.info(f"  Drugs with target modules: {n_with}/{n_drugs_total}")

        # Multi-task tissue setup (same as Arch E)
        n_tissue_classes = 0
        tissue_labels_t = None
        if args.multitask_site:
            import pandas as pd
            df_wide_meta = pd.read_csv(
                os.path.join("data/training", "wide_cell_embeddings_ic50.csv.gz"),
                usecols=["cell_line", "primary site"],
            )
            sites = df_wide_meta["primary site"].values
            unique_sites = sorted(set(sites))
            site_to_idx = {s: i for i, s in enumerate(unique_sites)}
            n_tissue_classes = len(unique_sites)
            tissue_labels_t = torch.tensor(
                [site_to_idx[s] for s in sites], dtype=torch.long,
            ).to(device)
            log.info(f"  Multi-task tissue: {n_tissue_classes} classes")

        # Load inactivation scores for mutation-conditioned attention
        inactivation_matrix = None
        inact_path = os.path.join("embeddings", "inactivation_features.npy")
        prop_path = os.path.join("embeddings", "propagation_features.npy")
        sil_path = os.path.join("embeddings", "silencing_features.npy")

        if args.use_inactivation and os.path.exists(inact_path):
            inact_raw = np.load(inact_path)  # (n_wide_cells, n_genes)
            inactivation_matrix = torch.tensor(inact_raw, dtype=torch.float32).to(device)
            log.info(f"  Inactivation scores: {inactivation_matrix.shape}")
        elif args.use_propagation and os.path.exists(prop_path):
            prop_raw = np.load(prop_path)
            # Normalize per cell to [0, 1]
            row_max = prop_raw.max(axis=1, keepdims=True)
            row_max[row_max == 0] = 1.0
            inactivation_matrix = torch.tensor(prop_raw / row_max, dtype=torch.float32).to(device)
            log.info(f"  Propagation scores (no silencing): {inactivation_matrix.shape}")
        else:
            log.info("  No inactivation/propagation features — Arch G runs as standard GAT (G0 baseline)")

        # Augment gene features with propagation/silencing by concatenating
        # extra channels into the expression matrix. This way the existing
        # chunking in encode_all_cells works naturally — no index tracking needed.
        #
        # expr_aug layout: (n_cells, n_genes * n_channels)
        #   channel 0: expression (always present)
        #   channel 1: propagation (if enabled)
        #   channel 2: silencing (if enabled)
        n_channels = 1  # expression is always channel 0
        extra_feat_dim = 0

        if args.use_propagation and os.path.exists(prop_path):
            prop_raw = np.load(prop_path)
            row_max = prop_raw.max(axis=1, keepdims=True)
            row_max[row_max == 0] = 1.0
            propagation_by_wide = torch.tensor(prop_raw / row_max, dtype=torch.float32).to(device)
            n_channels += 1
            extra_feat_dim += 1
            log.info(f"  Propagation node features: enabled (+1 dim)")
        else:
            propagation_by_wide = None

        if args.use_silencing and os.path.exists(sil_path):
            sil_raw = np.load(sil_path)
            silencing_by_wide = torch.tensor(sil_raw, dtype=torch.float32).to(device)
            n_channels += 1
            extra_feat_dim += 1
            log.info(f"  Silencing node features: enabled (+1 dim)")
        else:
            silencing_by_wide = None

        # Build augmented expression matrix: (n_cells, n_genes * n_channels)
        aug_channels = [expr_by_wide]
        if propagation_by_wide is not None:
            aug_channels.append(propagation_by_wide)
        if silencing_by_wide is not None:
            aug_channels.append(silencing_by_wide)
        expr_aug = torch.cat(aug_channels, dim=1)  # (901, 5000*n_channels)
        log.info(f"  Augmented expression: {expr_aug.shape} ({n_channels} channels)")

        n_genes_local = cache.n_genes  # 5000

        def _build_gene_features_g(cell_expr_aug: torch.Tensor) -> torch.Tensor:
            """Build gene features from augmented multi-channel expression.

            cell_expr_aug: (n_cells, n_genes*n_channels) or (n_genes*n_channels,)
            """
            if cell_expr_aug.dim() == 1:
                # Single cell
                raw_expr = cell_expr_aug[:n_genes_local]
                base = _build_gene_features(raw_expr)  # (n_genes, base_dim)
                if n_channels == 1:
                    return base
                extras = []
                for ch in range(1, n_channels):
                    ch_data = cell_expr_aug[ch * n_genes_local:(ch + 1) * n_genes_local]
                    extras.append(ch_data.unsqueeze(1))  # (n_genes, 1)
                return torch.cat([base] + extras, dim=1)
            else:
                n_cells = cell_expr_aug.shape[0]
                raw_expr = cell_expr_aug[:, :n_genes_local]  # (n_cells, n_genes)
                base = _build_gene_features(raw_expr)  # (n_cells*n_genes, base_dim)
                if n_channels == 1:
                    return base
                extras = []
                for ch in range(1, n_channels):
                    ch_data = cell_expr_aug[:, ch * n_genes_local:(ch + 1) * n_genes_local]
                    extras.append(ch_data.reshape(-1, 1))  # (n_cells*n_genes, 1)
                return torch.cat([base] + extras, dim=1)

        total_gene_feat_dim = gene_feat_dim + extra_feat_dim

        model = ArchitectureG(
            gene_feat_dim=total_gene_feat_dim, drug_emb_dim=cache.drug_emb_dim,
            hidden_dim=args.hidden_dim, num_layers=args.num_layers,
            heads=args.heads, dropout=args.dropout, n_modules=n_modules,
            n_tissue_classes=n_tissue_classes, mut_feat_dim=2,
        )
        edge_index = cache.edge_index.to(device)
        n_genes = cache.n_genes
        chunk = args.cell_chunk

        def encode_fn():
            return model.encode_all_cells(
                expr_aug, edge_index, n_genes,
                chunk_size=chunk,
                build_feat_fn=_build_gene_features_g,
                inactivation_matrix=inactivation_matrix,
            )

        def encode_subset_fn(cell_indices):
            n_uc = len(cell_indices)
            x = _build_gene_features_g(expr_aug[cell_indices])
            offsets = torch.arange(n_uc, device=device) * n_genes
            edge_batched = torch.cat([edge_index + off for off in offsets], dim=1)
            mut_scores = None
            if inactivation_matrix is not None:
                mut_scores = inactivation_matrix[cell_indices].reshape(-1)
            node_embs = model.cell_encoder(x, edge_batched, pool=False, mut_scores=mut_scores)
            return node_embs.view(n_uc, n_genes, -1)

    elif args.arch == "h":
        from src.models.arch_h_crossattn import ArchitectureH

        # Load CpGPT cell-level embeddings for global context
        cpgpt_path = os.path.join("embeddings", "cpgpt_sample_embeddings.npy")
        use_cpgpt = not args.no_cpgpt_context and os.path.exists(cpgpt_path)
        cpgpt_dim = 512

        if use_cpgpt:
            cpgpt_all = np.load(cpgpt_path)  # (987, 512)
            # Align to wide format (same mapping as expression)
            cpgpt_by_wide = torch.tensor(
                cpgpt_all[cache.wide_to_expr], dtype=torch.float32
            ).to(device)
            log.info(f"  CpGPT context: {cpgpt_by_wide.shape}")
        else:
            cpgpt_by_wide = None
            if not args.no_cpgpt_context:
                log.warning("  CpGPT embeddings not found — running without global context")

        # RWR propagation features (optional, from Arch G — the one thing that worked)
        prop_path = os.path.join("embeddings", "propagation_features.npy")
        extra_feat_dim = 0
        if args.use_propagation and os.path.exists(prop_path):
            prop_raw = np.load(prop_path)
            row_max = prop_raw.max(axis=1, keepdims=True)
            row_max[row_max == 0] = 1.0
            propagation_by_wide = torch.tensor(prop_raw / row_max, dtype=torch.float32).to(device)
            extra_feat_dim += 1
            log.info(f"  Propagation node features: enabled (+1 dim)")
        else:
            propagation_by_wide = None

        total_gene_feat_dim = gene_feat_dim + extra_feat_dim

        # Build augmented expression (same approach as Arch G)
        if propagation_by_wide is not None:
            expr_aug_h = torch.cat([expr_by_wide, propagation_by_wide], dim=1)
            n_genes_local = cache.n_genes

            def _build_gene_features_h(cell_expr_aug: torch.Tensor) -> torch.Tensor:
                if cell_expr_aug.dim() == 1:
                    raw_expr = cell_expr_aug[:n_genes_local]
                    base = _build_gene_features(raw_expr)
                    prop = cell_expr_aug[n_genes_local:2 * n_genes_local].unsqueeze(1)
                    return torch.cat([base, prop], dim=1)
                else:
                    raw_expr = cell_expr_aug[:, :n_genes_local]
                    base = _build_gene_features(raw_expr)
                    prop = cell_expr_aug[:, n_genes_local:2 * n_genes_local].reshape(-1, 1)
                    return torch.cat([base, prop], dim=1)

            feat_fn_h = _build_gene_features_h
        else:
            expr_aug_h = expr_by_wide
            feat_fn_h = _build_gene_features

        model = ArchitectureH(
            gene_feat_dim=total_gene_feat_dim,
            drug_emb_dim=cache.drug_emb_dim,
            cpgpt_dim=cpgpt_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            heads=args.heads,
            dropout=args.dropout,
            cross_attn_heads=args.cross_attn_heads,
            use_cpgpt_context=use_cpgpt,
        )
        edge_index = cache.edge_index.to(device)
        n_genes = cache.n_genes
        chunk = args.cell_chunk

        def encode_fn():
            return model.encode_all_cells(
                expr_aug_h, edge_index, n_genes,
                chunk_size=chunk, build_feat_fn=feat_fn_h,
            )

        def encode_subset_fn(cell_indices):
            n_uc = len(cell_indices)
            x = feat_fn_h(expr_aug_h[cell_indices])
            offsets = torch.arange(n_uc, device=device) * n_genes
            edge_batched = torch.cat([edge_index + off for off in offsets], dim=1)
            node_embs = model.cell_encoder(x, edge_batched, pool=False)
            return node_embs.view(n_uc, n_genes, -1)

    elif args.arch == "i":
        from src.models.arch_i_film import ArchitectureI

        # Load drug-target edges and module labels (same as Arch E)
        dt_edge_path = os.path.join("data/graphs", "drug_target_edge_index.npy")
        if not os.path.exists(dt_edge_path):
            log.info("  Drug-target edges not found, building...")
            os.system("python build_drug_target_edges.py")
        dt_edges = np.load(dt_edge_path)

        mod_path = os.path.join("data/graphs", "gene_module_labels.npy")
        if os.path.exists(mod_path):
            module_labels_np = np.load(mod_path)
        else:
            log.info("  Generating gene module labels via k-means on PCA loadings...")
            from sklearn.cluster import KMeans
            loadings = np.load(os.path.join("embeddings", "pca_gene_loadings_128.npy"))
            km = KMeans(n_clusters=20, random_state=42, n_init=10)
            module_labels_np = km.fit_predict(loadings).astype(np.int64)
            np.save(mod_path, module_labels_np)

        n_modules = int(module_labels_np.max()) + 1
        module_labels_t = torch.tensor(module_labels_np, dtype=torch.long).to(device)
        log.info(f"  Gene modules: {n_modules}, Drug-target edges: {dt_edges.shape[1]}")

        # Drug-target module mask (support inferred targets)
        n_drugs_total = cache.drug_emb_matrix.shape[0]
        if args.infer_targets:
            inferred_path = os.path.join("data/graphs", "drug_target_module_mask_inferred.npy")
            if not os.path.exists(inferred_path):
                log.info("  Inferred target masks not found, generating...")
                os.system("python infer_drug_targets.py")
            drug_target_module_mask = torch.tensor(
                np.load(inferred_path), dtype=torch.float32,
            ).to(device)
            n_with = (drug_target_module_mask.sum(dim=1) > 0).sum().item()
            log.info(f"  Drugs with target modules (inferred): {n_with}/{n_drugs_total}")
        else:
            drug_target_module_mask = torch.zeros(n_drugs_total, n_modules, dtype=torch.float32)
            for i in range(dt_edges.shape[1]):
                drug_idx_val = dt_edges[0, i]
                gene_idx_val = dt_edges[1, i]
                module_id = module_labels_np[gene_idx_val]
                drug_target_module_mask[drug_idx_val, module_id] = 1.0
            drug_target_module_mask = drug_target_module_mask.to(device)
            n_with = (drug_target_module_mask.sum(dim=1) > 0).sum().item()
            log.info(f"  Drugs with target modules: {n_with}/{n_drugs_total}")

        # CpGPT global context
        cpgpt_path = os.path.join("embeddings", "cpgpt_sample_embeddings.npy")
        use_cpgpt = not args.no_cpgpt_context and os.path.exists(cpgpt_path)
        cpgpt_dim = 512

        if use_cpgpt:
            cpgpt_all = np.load(cpgpt_path)
            cpgpt_by_wide = torch.tensor(
                cpgpt_all[cache.wide_to_expr], dtype=torch.float32
            ).to(device)
            log.info(f"  CpGPT context: {cpgpt_by_wide.shape}")
        else:
            cpgpt_by_wide = None
            if not args.no_cpgpt_context:
                log.warning("  CpGPT embeddings not found — running without global context")

        # RWR propagation features (optional)
        prop_path = os.path.join("embeddings", "propagation_features.npy")
        extra_feat_dim = 0
        if args.use_propagation and os.path.exists(prop_path):
            prop_raw = np.load(prop_path)
            row_max = prop_raw.max(axis=1, keepdims=True)
            row_max[row_max == 0] = 1.0
            propagation_by_wide = torch.tensor(prop_raw / row_max, dtype=torch.float32).to(device)
            extra_feat_dim += 1
            log.info(f"  Propagation node features: enabled (+1 dim)")
        else:
            propagation_by_wide = None

        total_gene_feat_dim = gene_feat_dim + extra_feat_dim

        # Build augmented expression if needed (same as Arch G/H)
        if propagation_by_wide is not None:
            expr_aug_i = torch.cat([expr_by_wide, propagation_by_wide], dim=1)
            n_genes_local = cache.n_genes

            def _build_gene_features_i(cell_expr_aug: torch.Tensor) -> torch.Tensor:
                if cell_expr_aug.dim() == 1:
                    raw_expr = cell_expr_aug[:n_genes_local]
                    base = _build_gene_features(raw_expr)
                    prop = cell_expr_aug[n_genes_local:2 * n_genes_local].unsqueeze(1)
                    return torch.cat([base, prop], dim=1)
                else:
                    raw_expr = cell_expr_aug[:, :n_genes_local]
                    base = _build_gene_features(raw_expr)
                    prop = cell_expr_aug[:, n_genes_local:2 * n_genes_local].reshape(-1, 1)
                    return torch.cat([base, prop], dim=1)

            feat_fn_i = _build_gene_features_i
        else:
            expr_aug_i = expr_by_wide
            feat_fn_i = _build_gene_features

        # Multi-task tissue setup
        n_tissue_classes = 0
        tissue_labels_t = None
        if args.multitask_site:
            import pandas as pd
            df_wide_meta = pd.read_csv(
                os.path.join("data/training", "wide_cell_embeddings_ic50.csv.gz"),
                usecols=["cell_line", "primary site"],
            )
            sites = df_wide_meta["primary site"].values
            unique_sites = sorted(set(sites))
            site_to_idx = {s: i for i, s in enumerate(unique_sites)}
            n_tissue_classes = len(unique_sites)
            tissue_labels_t = torch.tensor(
                [site_to_idx[s] for s in sites], dtype=torch.long,
            ).to(device)
            log.info(f"  Multi-task tissue: {n_tissue_classes} classes")

        # Optional sparse bio channel (Tier 2 Step 3+)
        sparse_bio_tensor = None
        sparse_bio_dim = 0
        if args.sparse_bio_channels != "none":
            combined_path = os.path.join("data/sparse_bio_channel", "combined_sparse.npy")
            offsets_path = os.path.join("data/sparse_bio_channel", "channel_offsets.json")
            if not (os.path.exists(combined_path) and os.path.exists(offsets_path)):
                raise FileNotFoundError(
                    "Missing data/sparse_bio_channel/{combined_sparse.npy,channel_offsets.json}. "
                    "Run scripts/curate_{driver_mutations,pharmaco_cpgs,target_expression}.py "
                    "then scripts/build_sparse_bio_combined.py."
                )
            combined = np.load(combined_path)  # (n_wide_cells, 99)
            with open(offsets_path) as f:
                offsets = json.load(f)

            channel_selection = {
                "mutations": ["mutations"],
                "cpgs": ["cpgs"],
                "expression": ["expression"],
                "mut_cpg": ["mutations", "cpgs"],
                "mut_expr": ["mutations", "expression"],
                "cpg_expr": ["cpgs", "expression"],
                "all": ["mutations", "cpgs", "expression"],
            }[args.sparse_bio_channels]

            slices = [combined[:, slice(*offsets[c])] for c in channel_selection]
            sparse_bio_np = np.concatenate(slices, axis=1).astype(np.float32)
            sparse_bio_dim = sparse_bio_np.shape[1]
            sparse_bio_tensor = torch.tensor(sparse_bio_np, device=device)
            log.info(
                f"  Sparse bio channel: '{args.sparse_bio_channels}' "
                f"({'+'.join(channel_selection)}) -> {sparse_bio_np.shape}"
            )

        model = ArchitectureI(
            gene_feat_dim=total_gene_feat_dim,
            drug_emb_dim=cache.drug_emb_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            heads=args.heads,
            dropout=args.dropout,
            n_modules=n_modules,
            cpgpt_dim=cpgpt_dim,
            use_cpgpt_context=use_cpgpt,
            n_tissue_classes=n_tissue_classes,
            sparse_bio_input_dim=sparse_bio_dim,
            sparse_bio_hidden_dim=args.sparse_bio_hidden,
            sparse_bio_out_dim=args.sparse_bio_out,
        )
        edge_index = cache.edge_index.to(device)
        n_genes = cache.n_genes
        chunk = args.cell_chunk

        def encode_fn():
            return model.encode_all_cells(
                expr_aug_i, edge_index, n_genes,
                chunk_size=chunk, build_feat_fn=feat_fn_i,
            )

        def encode_subset_fn(cell_indices):
            n_uc = len(cell_indices)
            x = feat_fn_i(expr_aug_i[cell_indices])
            offsets = torch.arange(n_uc, device=device) * n_genes
            edge_batched = torch.cat([edge_index + off for off in offsets], dim=1)
            node_embs = model.cell_encoder(x, edge_batched, pool=False)
            return node_embs.view(n_uc, n_genes, -1)

    n_params = sum(p.numel() for p in model.parameters())
    log.info(f"  Model params: {n_params:,}")

    # torch.compile for free speedup (skip on CPU / Windows where it may not work)
    if device.type == "cuda":
        try:
            model = torch.compile(model)
            log.info("  torch.compile: enabled")
        except Exception as e:
            log.info(f"  torch.compile: skipped ({e})")

    # --- Train ---
    from src.models.trainer import Trainer
    trainer = Trainer(
        model=model, device=device,
        encode_fn=encode_fn, encode_subset_fn=encode_subset_fn,
        drug_emb_matrix=cache.drug_emb_matrix,
        lr=args.lr, weight_decay=args.weight_decay,
        patience=args.patience, use_amp=(device.type == "cuda"),
        accum_steps=args.accum_steps,
        warmup_epochs=10, epochs=args.epochs,
        lr_schedule=args.lr_schedule,
        loss=args.loss,
    )

    # Attach drug metadata for target-aware architectures
    if args.arch == "d":
        trainer.extra_predict_kwargs = {
            "drug_target_mask_table": drug_target_mask,
            "drug_pathway_table": drug_pathway_feat,
        }
    elif args.arch in ("e", "f", "g"):
        trainer.extra_predict_kwargs = {
            "module_labels": module_labels_t,
            "drug_target_module_mask": drug_target_module_mask,
        }
    elif args.arch == "h":
        trainer.extra_predict_kwargs = {
            "cpgpt_embeddings": cpgpt_by_wide,
        }
    elif args.arch == "i":
        trainer.extra_predict_kwargs = {
            "module_labels": module_labels_t,
            "drug_target_module_mask": drug_target_module_mask,
            "sparse_bio_features": sparse_bio_tensor,
            "cpgpt_embeddings": cpgpt_by_wide,
        }

    # Multi-task tissue classification
    if args.multitask_site and args.arch in ("e", "g", "i") and tissue_labels_t is not None:
        trainer.tissue_labels = tissue_labels_t
        trainer.tissue_weight = args.tissue_weight
        log.info(f"  Multi-task tissue weight: {args.tissue_weight}")

    log.info("\nTraining...")
    train_result = trainer.fit(
        train_loader, val_loader,
        epochs=args.epochs, log_every=args.log_every,
    )

    # --- Evaluate ---
    log.info("\nEvaluating...")
    train_metrics = trainer.evaluate(train_loader)
    val_metrics = trainer.evaluate(val_loader)
    test_metrics = trainer.evaluate(test_loader)

    log.info(f"  Train: R²={train_metrics['r2']:+.4f}, RMSE={train_metrics['rmse']:.4f}, PCC={train_metrics['pcc']:.4f}")
    log.info(f"  Val:   R²={val_metrics['r2']:+.4f}, RMSE={val_metrics['rmse']:.4f}, PCC={val_metrics['pcc']:.4f}")
    log.info(f"  Test:  R²={test_metrics['r2']:+.4f}, RMSE={test_metrics['rmse']:.4f}, PCC={test_metrics['pcc']:.4f}")

    # --- Save ---
    result = {
        "args": vars(args),
        "n_params": n_params,
        "training": train_result,
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    result_path = os.path.join(args.out_dir, f"{args.split}_{args.fold}_results.json")
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)
    log.info(f"\nResults saved: {result_path}")

    ckpt_path = os.path.join(args.out_dir, f"{args.split}_{args.fold}_best.pt")
    trainer.save_checkpoint(ckpt_path)

    val_preds = trainer.predict_dataset(val_loader)
    test_preds = trainer.predict_dataset(test_loader)
    preds_path = os.path.join(args.out_dir, f"{args.split}_{args.fold}_preds.npz")
    np.savez(
        preds_path,
        val_cell_idx=val_preds["cell_idx"], val_drug_idx=val_preds["drug_idx"],
        val_true=val_preds["true"], val_pred=val_preds["pred"],
        test_cell_idx=test_preds["cell_idx"], test_drug_idx=test_preds["drug_idx"],
        test_true=test_preds["true"], test_pred=test_preds["pred"],
    )
    log.info(f"Per-sample preds saved: {preds_path}")
    log.info("Done.")


if __name__ == "__main__":
    main()

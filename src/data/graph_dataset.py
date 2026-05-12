"""PyG dataset for GNN-based drug response prediction.

Loads the gene-gene PPI graph, per-cell-line gene expression values,
drug embeddings, and IC50 targets. Each sample is a (cell_line, drug) pair.

The graph structure is static (same PPI edge_index for all samples);
only gene node features change per cell line. To avoid duplicating the
5K-node graph per batch item, batches are organized so the GAT encoder
runs once per unique cell line, then cell embeddings are paired with drugs.
"""

from __future__ import annotations

import json
import logging
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

log = logging.getLogger(__name__)

GRAPH_DIR = "data/graphs"
EMB_DIR = os.environ.get("PILLBOX_EMB_DIR", "embeddings")
TRAIN_DIR = os.environ.get("PILLBOX_TRAIN_DIR", "data/training")
DATA_DIR = "data/processed"


class DataCache:
    """Loads all shared data once. Passed by reference to each dataset split."""

    def __init__(self, drug_emb_name: str = "clamp") -> None:
        log.info("  Loading shared data (once)...")

        # --- Graph structure ---
        self.edge_index = torch.tensor(
            np.load(os.path.join(GRAPH_DIR, "ppi_edge_index.npy")),
            dtype=torch.long,
        )
        gene_df = pd.read_csv(os.path.join(GRAPH_DIR, "gene_nodes.csv"))
        self.gene_list = gene_df["gene_symbol"].tolist()
        self.n_genes = len(self.gene_list)
        log.info(f"    Graph: {self.n_genes} genes, {self.edge_index.shape[1]} edges")

        # --- Gene expression (raw, per-gene, per-cell-line) ---
        expr_cols = [f"expr_{g}" for g in self.gene_list]
        df_expr = pd.read_csv(
            os.path.join(DATA_DIR, "ml_with_gene_expr.csv.gz"),
            usecols=["Unnamed: 0"] + expr_cols,
        )
        df_expr = df_expr.rename(columns={"Unnamed: 0": "cell_line"}).set_index("cell_line")
        self.expr_cell_lines = df_expr.index.tolist()
        self.expr_matrix = torch.tensor(
            df_expr[expr_cols].values, dtype=torch.float32
        )  # (987, 5000)
        log.info(f"    Expression: {self.expr_matrix.shape}")

        # --- Wide format for IC50 + cell line mapping ---
        df_wide = pd.read_csv(os.path.join(TRAIN_DIR, "wide_cell_embeddings_ic50.csv.gz"))
        meta_cols = {"cell_line", "primary site", "primary histology", "cosmic_id"}
        emb_cols = {c for c in df_wide.columns if c.startswith("cpgpt_") or c.startswith("pca128_")}
        self.drug_names = [c for c in df_wide.columns if c not in meta_cols and c not in emb_cols]
        self.wide_cell_lines = df_wide["cell_line"].tolist()
        self.ic50_matrix = df_wide[self.drug_names].values.astype(np.float32)

        # Map wide cell lines to expression matrix rows
        expr_idx_map = {cl: i for i, cl in enumerate(self.expr_cell_lines)}
        self.wide_to_expr = np.array(
            [expr_idx_map[cl] for cl in self.wide_cell_lines], dtype=np.int64
        )
        log.info(f"    IC50: {self.ic50_matrix.shape} ({len(self.drug_names)} drugs)")

        # --- Drug embeddings as tensor ---
        drug_lookup = pd.read_csv(
            os.path.join(TRAIN_DIR, f"drug_{drug_emb_name}_lookup.csv.gz")
        )
        feat_cols = [c for c in drug_lookup.columns if c != "drug_name"]
        self.drug_emb_dim = len(feat_cols)

        # Map drug name → index in embedding matrix
        self.drug_name_to_emb_idx = {}
        emb_rows = []
        for i, (_, row) in enumerate(drug_lookup.iterrows()):
            self.drug_name_to_emb_idx[row["drug_name"]] = i
            emb_rows.append(row[feat_cols].values)
        self.drug_emb_matrix = torch.tensor(
            np.array(emb_rows, dtype=np.float32)
        )  # (n_drugs_available, emb_dim)
        log.info(f"    Drug emb: {drug_emb_name} ({self.drug_emb_dim}d, {len(emb_rows)} drugs)")

        # --- PCA gene loadings (static, 5000×128) ---
        pca_loadings_path = os.path.join(EMB_DIR, "pca_gene_loadings_128.npy")
        if os.path.exists(pca_loadings_path):
            self.gene_loadings = torch.tensor(
                np.load(pca_loadings_path), dtype=torch.float32
            )  # (5000, 128)
            log.info(f"    Gene PCA loadings: {self.gene_loadings.shape}")
        else:
            self.gene_loadings = None
            log.info("    Gene PCA loadings: not found")

        # --- Heterogeneous graph data (for Architecture B) ---
        reg_path = os.path.join(GRAPH_DIR, "reg_edge_index.npy")
        cpg_path = os.path.join(GRAPH_DIR, "cpg_nodes.csv")
        probe_order_path = os.path.join(EMB_DIR, "cpgpt_cpg_probe_order.csv")
        cpgpt_mean_path = os.path.join(EMB_DIR, "cpgpt_cpg_embeddings_mean.npy")

        if all(os.path.exists(p) for p in [reg_path, cpg_path]):
            self._load_hetero_data(reg_path, cpg_path, probe_order_path, cpgpt_mean_path)
        else:
            self.has_hetero = False
            log.info("    Hetero graph data not found — Arch B unavailable")

        log.info("  Shared data loaded.")

    def _load_hetero_data(self, reg_path, cpg_path, probe_order_path, cpgpt_mean_path):
        """Load heterogeneous graph edges, CpG embeddings, and methylation."""
        self.has_hetero = True

        # CpG→Gene regulatory edges
        self.reg_edge_index = torch.tensor(
            np.load(reg_path), dtype=torch.long
        )

        # CpG node list (graph order)
        cpg_df = pd.read_csv(cpg_path)
        self.cpg_list = cpg_df["cpg_id"].tolist()
        self.n_cpgs = len(self.cpg_list)
        log.info(f"    CpG nodes: {self.n_cpgs}, reg edges: {self.reg_edge_index.shape[1]}")

        # CpGPT mean embeddings (static, 9997×512)
        if os.path.exists(cpgpt_mean_path):
            cpgpt_mean_raw = np.load(cpgpt_mean_path)  # (9997, 512) in probe_order order

            # Align: probe_order → graph CpG node order
            if os.path.exists(probe_order_path):
                po_df = pd.read_csv(probe_order_path)
                po_mapped = po_df[po_df["in_cpgpt"]].set_index("cpg_id")

                # Build reindex: graph cpg order → embedding row
                cpg_emb = np.zeros((self.n_cpgs, cpgpt_mean_raw.shape[1]), dtype=np.float32)
                matched = 0
                for i, cpg_id in enumerate(self.cpg_list):
                    if cpg_id in po_mapped.index:
                        emb_idx = int(po_mapped.loc[cpg_id, "embedding_idx"])
                        cpg_emb[i] = cpgpt_mean_raw[emb_idx]
                        matched += 1
                self.cpg_embeddings = torch.tensor(cpg_emb)  # (n_cpgs, 512)
                log.info(f"    CpGPT mean emb: {self.cpg_embeddings.shape} ({matched}/{self.n_cpgs} matched)")
            else:
                self.cpg_embeddings = torch.tensor(cpgpt_mean_raw[:self.n_cpgs].astype(np.float32))
                log.info(f"    CpGPT mean emb: {self.cpg_embeddings.shape} (no probe order, using raw order)")
        else:
            self.cpg_embeddings = torch.zeros(self.n_cpgs, 512)
            log.info("    CpGPT mean emb: not found, using zeros")

        # Raw methylation beta values (per cell line, per CpG)
        meth_cols = [c for c in self.cpg_list if True]  # cpg_list IS the column names
        df_meth = pd.read_csv(
            os.path.join(DATA_DIR, "ml_with_gene_expr.csv.gz"),
            usecols=["Unnamed: 0"] + meth_cols,
        )
        df_meth = df_meth.rename(columns={"Unnamed: 0": "cell_line"}).set_index("cell_line")
        # Reorder to match graph CpG order, fill NaN with 0
        meth_arr = df_meth[meth_cols].values.astype(np.float32)
        n_nan = np.isnan(meth_arr).sum()
        if n_nan > 0:
            log.info(f"    Methylation NaN: {n_nan} values → filling with 0")
            np.nan_to_num(meth_arr, copy=False, nan=0.0)
        self.meth_matrix = torch.tensor(meth_arr)  # (987, n_cpgs)
        log.info(f"    Methylation: {self.meth_matrix.shape}")


class DrugResponseGraphDataset(Dataset):
    """Dataset yielding (cell_wide_idx, drug_emb_idx, ic50) per valid pair.

    Returns lightweight index tuples. The actual feature lookup
    happens in the collate function or model forward pass.
    """

    def __init__(self, cache: DataCache, cell_indices: list[int]) -> None:
        super().__init__()
        self.cache = cache

        # Build (cell_wide_idx, drug_col_idx, drug_emb_idx) triples
        self.cell_idx = []   # wide-format row index
        self.drug_idx = []   # drug embedding matrix row index
        self.ic50_vals = []  # target value

        for ci in cell_indices:
            for di, drug_name in enumerate(cache.drug_names):
                if np.isnan(cache.ic50_matrix[ci, di]):
                    continue
                emb_idx = cache.drug_name_to_emb_idx.get(drug_name)
                if emb_idx is None:
                    continue
                self.cell_idx.append(ci)
                self.drug_idx.append(emb_idx)
                self.ic50_vals.append(cache.ic50_matrix[ci, di])

        self.cell_idx = np.array(self.cell_idx, dtype=np.int64)
        self.drug_idx = np.array(self.drug_idx, dtype=np.int64)
        self.ic50_vals = np.array(self.ic50_vals, dtype=np.float32)

        log.info(
            f"  Dataset: {len(self.ic50_vals):,} pairs from "
            f"{len(cell_indices)} cells x {len(cache.drug_names)} drugs"
        )

    def __len__(self) -> int:
        return len(self.ic50_vals)

    def __getitem__(self, idx: int) -> tuple[int, int, float]:
        return int(self.cell_idx[idx]), int(self.drug_idx[idx]), float(self.ic50_vals[idx])

    @property
    def drug_emb_dim(self) -> int:
        return self.cache.drug_emb_dim


def collate_fn(batch: list[tuple[int, int, float]]) -> dict:
    """Collate into tensors of indices + targets."""
    cell_ids, drug_ids, ic50s = zip(*batch)
    return {
        "cell_idx": torch.tensor(cell_ids, dtype=torch.long),
        "drug_idx": torch.tensor(drug_ids, dtype=torch.long),
        "ic50": torch.tensor(ic50s, dtype=torch.float32),
    }


class CellGroupedSampler:
    """Yields batches grouped by cell line — each batch has exactly
    `cells_per_batch` unique cells and ALL their drug pairs.

    This controls GPU memory: n_unique_cells * n_genes nodes through GNN.
    """

    def __init__(self, dataset: DrugResponseGraphDataset, cells_per_batch: int = 2, shuffle: bool = True):
        self.cells_per_batch = cells_per_batch
        self.shuffle = shuffle

        # Group pair indices by cell line
        self.cell_to_pairs: dict[int, list[int]] = {}
        for i, ci in enumerate(dataset.cell_idx):
            ci = int(ci)
            if ci not in self.cell_to_pairs:
                self.cell_to_pairs[ci] = []
            self.cell_to_pairs[ci].append(i)

        self.unique_cells = list(self.cell_to_pairs.keys())

    def __iter__(self):
        cells = self.unique_cells.copy()
        if self.shuffle:
            import random
            random.shuffle(cells)

        for start in range(0, len(cells), self.cells_per_batch):
            batch_cells = cells[start:start + self.cells_per_batch]
            indices = []
            for ci in batch_cells:
                indices.extend(self.cell_to_pairs[ci])
            yield indices

    def __len__(self):
        return (len(self.unique_cells) + self.cells_per_batch - 1) // self.cells_per_batch


def load_split(split_name: str, fold: str) -> tuple[list[int], list[int]]:
    """Load train/test indices for a given split and fold."""
    path = os.path.join(TRAIN_DIR, "splits", f"{split_name}.json")
    with open(path) as f:
        splits = json.load(f)
    fold_data = splits[fold]
    return fold_data["train"], fold_data["test"]

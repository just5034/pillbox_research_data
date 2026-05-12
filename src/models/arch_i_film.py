"""Architecture I: GAT + Drug FiLM Conditioning + Module Pooling.

Same pipeline as Arch E (GAT → module pooling → drug-target gating), but
with FiLM (Feature-wise Linear Modulation) conditioning inserted between
the GAT output and module pooling.

The drug CLAMP embedding produces per-dimension scale (gamma) and shift
(beta) vectors that modulate every gene's embedding BEFORE pooling. This
makes the gene representations drug-specific without any information loss —
FiLM transforms, it doesn't aggregate.

    GAT on PPI → gene embeddings (5000 × node_dim)           [drug-agnostic]
         ↓
    FiLM: gene' = γ(drug) ⊙ gene + β(drug)                  [drug-specific]
         ↓
    Module pooling → 20 module embeddings → cell embedding    [same as Arch E]
         ↓
    [optional: concat CpGPT global context]
         ↓
    Concat drug embedding → MLP → IC50

Compared to Arch E: replaces binary drug-target gating with continuous
FiLM modulation at the gene level. The module pooling now operates on
drug-conditioned gene representations, so each module's mean embedding
is already drug-aware.

Compared to Arch H (cross-attention): FiLM preserves all 5000 gene
embeddings at full dimensionality. No compression or attention collapse.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.arch_a_gat import GATEncoder, DrugEncoder
from src.models.arch_e_modpool import ModulePooling


class SparseBioHead(nn.Module):
    """Small MLP for biology-curated sparse prior features per cell (driver
    mutations, pharmacogenomic CpGs, drug-target expression). Its output is
    concatenated with the GNN-pooled cell embedding before the fusion MLP.

    Zero-initialized last layer so this channel starts as a strict no-op
    (predictions are identical to the base ArchitectureI at init); the model
    learns to use it if and only if it reduces training loss. This is the
    same safety-by-init pattern as DrugFiLM.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        out_dim: int = 32,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )
        # Zero-init last layer -> no-op at init
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DrugFiLM(nn.Module):
    """Feature-wise Linear Modulation conditioned on drug embedding.

    Produces per-dimension scale (gamma) and shift (beta) from the drug
    embedding. Applied element-wise to gene node embeddings:

        gene_emb' = gamma * gene_emb + beta

    gamma is initialized near 1.0 and beta near 0.0, so the model starts
    close to the identity transform and learns to modulate from there.
    """

    def __init__(self, drug_dim: int = 768, gene_dim: int = 128) -> None:
        super().__init__()
        # Two-layer MLP → (gamma, beta) per dimension
        self.film_net = nn.Sequential(
            nn.Linear(drug_dim, gene_dim),
            nn.ReLU(),
            nn.Linear(gene_dim, gene_dim * 2),
        )
        # Initialize output layer so gamma ≈ 1, beta ≈ 0
        nn.init.zeros_(self.film_net[-1].weight)
        nn.init.zeros_(self.film_net[-1].bias)
        # Set bias for gamma half to 1.0 (identity transform at init)
        with torch.no_grad():
            self.film_net[-1].bias[:gene_dim] = 1.0

    def forward(
        self,
        drug_emb: torch.Tensor,
        gene_embs: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        drug_emb : Tensor (batch, drug_dim)
        gene_embs : Tensor (batch, n_genes, gene_dim)

        Returns
        -------
        modulated : Tensor (batch, n_genes, gene_dim)
        """
        gene_dim = gene_embs.shape[-1]

        # Produce gamma and beta from drug embedding
        film_params = self.film_net(drug_emb)  # (batch, gene_dim * 2)
        gamma = film_params[:, :gene_dim].unsqueeze(1)   # (batch, 1, gene_dim)
        beta = film_params[:, gene_dim:].unsqueeze(1)    # (batch, 1, gene_dim)

        return gamma * gene_embs + beta


class ArchitectureI(nn.Module):
    """GAT + Drug FiLM + Module Pooling → IC50.

    Extends Arch E with FiLM conditioning. The GAT encoder, module pooling,
    and prediction head are structurally identical to Arch E. The only
    addition is DrugFiLM between GAT output and module pooling.
    """

    def __init__(
        self,
        gene_feat_dim: int = 1,
        drug_emb_dim: int = 768,
        hidden_dim: int = 64,
        num_layers: int = 3,
        heads: int = 4,
        dropout: float = 0.3,
        n_modules: int = 20,
        cpgpt_dim: int = 512,
        use_cpgpt_context: bool = False,
        n_tissue_classes: int = 0,
        sparse_bio_input_dim: int = 0,
        sparse_bio_hidden_dim: int = 64,
        sparse_bio_out_dim: int = 32,
    ) -> None:
        super().__init__()
        self.use_cpgpt_context = use_cpgpt_context
        self.use_sparse_bio = sparse_bio_input_dim > 0

        self.cell_encoder = GATEncoder(
            in_dim=gene_feat_dim, hidden_dim=hidden_dim,
            num_layers=num_layers, heads=heads, dropout=dropout,
        )
        node_dim = self.cell_encoder.out_dim

        self.drug_encoder = DrugEncoder(
            in_dim=drug_emb_dim, out_dim=node_dim, dropout=dropout,
        )

        # FiLM: drug modulates gene embeddings before pooling
        self.film = DrugFiLM(drug_dim=drug_emb_dim, gene_dim=node_dim)

        # Module pooling (same as Arch E, but drug-target gating is optional
        # since FiLM already provides drug-specificity)
        self.pool = ModulePooling(n_modules=n_modules, node_dim=node_dim)

        # CpGPT global context projection
        if use_cpgpt_context:
            self.cpgpt_proj = nn.Sequential(
                nn.Linear(cpgpt_dim, node_dim),
                nn.ReLU(),
            )
            pred_in_dim = node_dim * 3  # FiLM'd cell + CpGPT context + drug
        else:
            self.cpgpt_proj = None
            pred_in_dim = node_dim * 2  # FiLM'd cell + drug

        # Optional sparse bio head (Tier 2 Step 3+): additive channel for
        # driver mutations / pharmacogenomic CpGs / drug-target expression.
        if self.use_sparse_bio:
            self.sparse_bio_head = SparseBioHead(
                in_dim=sparse_bio_input_dim,
                hidden_dim=sparse_bio_hidden_dim,
                out_dim=sparse_bio_out_dim,
                dropout=dropout,
            )
            pred_in_dim += sparse_bio_out_dim
        else:
            self.sparse_bio_head = None

        self.prediction_head = nn.Sequential(
            nn.Linear(pred_in_dim, node_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(node_dim, 1),
        )

        if n_tissue_classes > 0:
            self.tissue_head = nn.Linear(node_dim, n_tissue_classes)
        else:
            self.tissue_head = None

    def classify_tissue(
        self,
        node_embs: torch.Tensor,
        module_labels: torch.Tensor,
    ) -> torch.Tensor:
        cell_emb = self.pool(node_embs, module_labels, None)
        return self.tissue_head(cell_emb)

    def encode_all_cells(
        self,
        expr_matrix: torch.Tensor,
        edge_index: torch.Tensor,
        n_genes: int,
        chunk_size: int = 4,
        build_feat_fn=None,
    ) -> torch.Tensor:
        """Encode all cells via GAT. Returns per-node embeddings (n_cells, n_genes, node_dim)."""
        n_cells = expr_matrix.shape[0]
        device = expr_matrix.device
        node_dim = self.cell_encoder.out_dim
        all_embs = []

        for start in range(0, n_cells, chunk_size):
            end = min(start + chunk_size, n_cells)
            chunk_cells = end - start

            if build_feat_fn is not None:
                x = build_feat_fn(expr_matrix[start:end])
            else:
                x = expr_matrix[start:end].reshape(-1, 1)

            offsets = torch.arange(chunk_cells, device=device) * n_genes
            edge_batched = torch.cat([edge_index + off for off in offsets], dim=1)

            node_embs = self.cell_encoder(x, edge_batched, pool=False)
            node_embs = node_embs.view(chunk_cells, n_genes, node_dim)
            all_embs.append(node_embs)

        return torch.cat(all_embs, dim=0)

    def _predict_inner(
        self,
        node_embs: torch.Tensor,
        drug_raw: torch.Tensor,
        module_labels: torch.Tensor,
        drug_target_module_mask: torch.Tensor | None,
        cpgpt_embs: torch.Tensor | None,
        sparse_bio_per_pair: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Shared prediction logic for predict() and predict_from_embs()."""
        # FiLM: drug modulates gene embeddings
        node_embs_modulated = self.film(drug_raw, node_embs)

        # Module pooling on drug-conditioned gene embeddings
        cell_emb = self.pool(
            node_embs_modulated, module_labels, drug_target_module_mask,
        )

        # Drug encoding for fusion
        drug_emb = self.drug_encoder(drug_raw)

        # Build fusion input
        parts = [cell_emb]
        if self.use_cpgpt_context and cpgpt_embs is not None:
            parts.append(self.cpgpt_proj(cpgpt_embs))
        if self.use_sparse_bio and sparse_bio_per_pair is not None:
            parts.append(self.sparse_bio_head(sparse_bio_per_pair))
        parts.append(drug_emb)
        fused = torch.cat(parts, dim=1)

        return self.prediction_head(fused).squeeze(1)

    def predict(
        self,
        cell_node_table: torch.Tensor,
        drug_emb_matrix: torch.Tensor,
        cell_idx: torch.Tensor,
        drug_idx: torch.Tensor,
        module_labels: torch.Tensor = None,
        drug_target_module_mask: torch.Tensor = None,
        cpgpt_embeddings: torch.Tensor = None,
        sparse_bio_features: torch.Tensor = None,
    ) -> torch.Tensor:
        node_embs = cell_node_table[cell_idx]
        drug_raw = drug_emb_matrix[drug_idx]
        mask = drug_target_module_mask[drug_idx] if drug_target_module_mask is not None else None
        cpgpt = cpgpt_embeddings[cell_idx] if cpgpt_embeddings is not None else None
        sparse_bio = sparse_bio_features[cell_idx] if sparse_bio_features is not None else None
        return self._predict_inner(node_embs, drug_raw, module_labels, mask, cpgpt, sparse_bio)

    def predict_from_embs(
        self,
        cell_node_embs: torch.Tensor,
        local_cell_idx: torch.Tensor,
        drug_emb_matrix: torch.Tensor,
        drug_idx: torch.Tensor,
        module_labels: torch.Tensor = None,
        drug_target_module_mask: torch.Tensor = None,
        cpgpt_embeddings: torch.Tensor = None,
        sparse_bio_features: torch.Tensor = None,
        sparse_bio_global_cell_idx: torch.Tensor = None,
    ) -> torch.Tensor:
        node_embs = cell_node_embs[local_cell_idx]
        drug_raw = drug_emb_matrix[drug_idx]
        mask = drug_target_module_mask[drug_idx] if drug_target_module_mask is not None else None
        cpgpt = cpgpt_embeddings[local_cell_idx] if cpgpt_embeddings is not None else None
        if sparse_bio_features is not None:
            gidx = sparse_bio_global_cell_idx if sparse_bio_global_cell_idx is not None else local_cell_idx
            sparse_bio = sparse_bio_features[gidx]
        else:
            sparse_bio = None
        return self._predict_inner(node_embs, drug_raw, module_labels, mask, cpgpt, sparse_bio)

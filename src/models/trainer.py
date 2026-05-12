"""Training loop with end-to-end gradient accumulation through the GNN.

Instead of encoding all cells with no_grad (which freezes the GNN),
we sample small cell mini-batches, encode them WITH gradients, pair
with their drugs, compute loss, and accumulate gradients across
multiple mini-batches before stepping the optimizer.

This lets the GNN learn from IC50 signal while fitting in GPU memory.
"""

from __future__ import annotations

import logging
import time
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error, r2_score
from torch.utils.data import DataLoader

log = logging.getLogger(__name__)


class Trainer:
    """End-to-end trainer with gradient accumulation.

    Parameters
    ----------
    model : nn.Module
        Must have .predict_from_embs() and .predict()
    encode_fn : callable
        () -> Tensor. Encodes all cells (used for eval, no_grad).
    encode_subset_fn : callable
        (cell_indices: Tensor) -> Tensor. Encodes a subset of cells WITH grad.
    drug_emb_matrix : Tensor
    """

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        encode_fn: Callable[[], torch.Tensor],
        encode_subset_fn: Callable[[torch.Tensor], torch.Tensor],
        drug_emb_matrix: torch.Tensor,
        lr: float = 5e-4,
        weight_decay: float = 1e-5,
        patience: int = 30,
        grad_clip: float = 1.0,
        use_amp: bool = True,
        accum_steps: int = 8,
        warmup_epochs: int = 10,
        epochs: int = 200,
        lr_schedule: str = "cosine",
        loss: str = "mse",
    ) -> None:
        self.model = model.to(device)
        self.device = device
        self.patience = patience
        self.grad_clip = grad_clip
        self.encode_fn = encode_fn
        self.encode_subset_fn = encode_subset_fn
        self.drug_emb_matrix = drug_emb_matrix.to(device)
        self.accum_steps = accum_steps
        self.lr_schedule = lr_schedule

        # Optional per-drug metadata (for target-aware architectures)
        # Set these after construction for arch d/e
        self.extra_predict_kwargs = {}  # passed to model.predict() and predict_from_embs()

        # Multi-task tissue prediction (set externally)
        self.tissue_labels = None   # (n_wide_cells,) int tensor, -1 for unknown
        self.tissue_weight = 0.0    # weight for auxiliary cross-entropy loss

        # BF16 on CUDA (native A100 support, no GradScaler needed)
        self.use_bf16 = use_amp and device.type == "cuda"

        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )

        if lr_schedule == "cosine":
            self.warmup_epochs = warmup_epochs
            self.warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
                self.optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs,
            )
            self.cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=max(epochs - warmup_epochs, 1), eta_min=1e-6,
            )
        else:
            self.warmup_epochs = 0
            self.plateau_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="min", patience=10, factor=0.5,
            )

        if loss == "huber":
            self.loss_fn = nn.SmoothL1Loss(beta=2.0)
        else:
            self.loss_fn = nn.MSELoss()

        self.best_val_loss = float("inf")
        self.epochs_no_improve = 0
        self.best_state = None

    def _encode_all_cells_no_grad(self) -> torch.Tensor:
        """Encode all cells with no_grad for evaluation."""
        with torch.no_grad():
            embs = self.encode_fn()
        embs = embs.float().detach()
        if torch.isnan(embs).any():
            log.warning(f"  NaN in cell embeddings ({torch.isnan(embs).sum().item()} values)")
            embs = torch.nan_to_num(embs, nan=0.0)
        return embs

    def train_epoch(self, loader: DataLoader) -> float:
        """End-to-end training with gradient accumulation.

        For each mini-batch of (cell, drug) pairs:
          1. Find unique cells in the batch
          2. Encode those cells through GNN WITH gradients
          3. Pair cell embeddings with drug embeddings
          4. Compute loss, accumulate gradients
          5. Step optimizer every `accum_steps` mini-batches
        """
        self.model.train()
        total_loss = 0.0
        n_batches = 0
        self.optimizer.zero_grad()

        for i, batch in enumerate(loader):
            cell_idx = batch["cell_idx"].to(self.device)
            drug_idx = batch["drug_idx"].to(self.device)
            ic50 = batch["ic50"].to(self.device)

            # Find unique cells and encode WITH grad
            unique_cells, inverse = torch.unique(cell_idx, return_inverse=True)

            with torch.amp.autocast("cuda", enabled=self.use_bf16, dtype=torch.bfloat16):
                # Encode only unique cells (small batch, fits in memory)
                cell_embs = self.encode_subset_fn(unique_cells)  # (n_unique, emb_dim)

                # Map back to batch order and predict
                call_kwargs = dict(self.extra_predict_kwargs)
                # If sparse_bio is active, the sparse_bio table is indexed by
                # GLOBAL cell_idx, not the local inverse index — pass it through.
                if call_kwargs.get("sparse_bio_features") is not None:
                    call_kwargs["sparse_bio_global_cell_idx"] = cell_idx
                pred = self.model.predict_from_embs(
                    cell_embs, inverse, self.drug_emb_matrix, drug_idx,
                    **call_kwargs,
                )
                loss = self.loss_fn(pred, ic50)

                # VIB KL loss (Arch F: latent mutation inference)
                if hasattr(self.model, "last_kl_loss"):
                    loss = loss + self.model.vib_beta * self.model.last_kl_loss

                # Multi-task tissue classification loss
                if self.tissue_weight > 0 and self.tissue_labels is not None and hasattr(self.model, "classify_tissue"):
                    t_labels = self.tissue_labels[unique_cells]
                    valid_t = t_labels >= 0
                    if valid_t.any():
                        module_labels = self.extra_predict_kwargs.get("module_labels")
                        t_logits = self.model.classify_tissue(
                            cell_embs[valid_t], module_labels,
                        )
                        loss = loss + self.tissue_weight * F.cross_entropy(t_logits, t_labels[valid_t])

                loss = loss / self.accum_steps

            loss.backward()

            # Step optimizer every accum_steps batches
            if (i + 1) % self.accum_steps == 0 or (i + 1) == len(loader):
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()
                self.optimizer.zero_grad()

            total_loss += loss.item() * self.accum_steps
            n_batches += 1

        return total_loss / max(n_batches, 1)

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> dict:
        """Evaluate using full cell encoding (no_grad, all cells at once)."""
        self.model.eval()
        cell_emb_table = self._encode_all_cells_no_grad()

        all_preds, all_targets = [], []
        for batch in loader:
            cell_idx = batch["cell_idx"].to(self.device)
            drug_idx = batch["drug_idx"].to(self.device)
            ic50 = batch["ic50"].to(self.device)

            with torch.amp.autocast("cuda", enabled=self.use_bf16, dtype=torch.bfloat16):
                pred = self.model.predict(
                    cell_emb_table, self.drug_emb_matrix, cell_idx, drug_idx,
                    **self.extra_predict_kwargs,
                )

            all_preds.append(pred.float().cpu().numpy())
            all_targets.append(ic50.cpu().numpy())

        preds = np.concatenate(all_preds)
        targets = np.concatenate(all_targets)

        return {
            "r2": round(float(r2_score(targets, preds)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(targets, preds))), 4),
            "pcc": round(float(pearsonr(targets, preds)[0]), 4),
            "n_samples": len(preds),
            "loss": round(float(self.loss_fn(
                torch.tensor(preds), torch.tensor(targets)
            ).item()), 4),
        }

    @torch.no_grad()
    def predict_dataset(self, loader: DataLoader) -> dict:
        """Return per-sample predictions + identifying indices for ensembling/TTA.

        Output dict keys: cell_idx, drug_idx, true, pred (all 1-D np arrays in
        loader iteration order). Encoding path matches evaluate(): full
        no-grad cell encoding once, then per-batch predict().
        """
        self.model.eval()
        cell_emb_table = self._encode_all_cells_no_grad()

        all_cell, all_drug, all_pred, all_true = [], [], [], []
        for batch in loader:
            cell_idx = batch["cell_idx"].to(self.device)
            drug_idx = batch["drug_idx"].to(self.device)
            ic50 = batch["ic50"].to(self.device)

            with torch.amp.autocast("cuda", enabled=self.use_bf16, dtype=torch.bfloat16):
                pred = self.model.predict(
                    cell_emb_table, self.drug_emb_matrix, cell_idx, drug_idx,
                    **self.extra_predict_kwargs,
                )

            all_cell.append(cell_idx.cpu().numpy())
            all_drug.append(drug_idx.cpu().numpy())
            all_pred.append(pred.float().cpu().numpy())
            all_true.append(ic50.cpu().numpy())

        return {
            "cell_idx": np.concatenate(all_cell),
            "drug_idx": np.concatenate(all_drug),
            "pred": np.concatenate(all_pred),
            "true": np.concatenate(all_true),
        }

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 200,
        log_every: int = 5,
    ) -> dict:
        t_start = time.time()

        for epoch in range(1, epochs + 1):
            t_ep = time.time()
            train_loss = self.train_epoch(train_loader)
            val_metrics = self.evaluate(val_loader)
            val_loss = val_metrics["loss"]
            ep_time = time.time() - t_ep

            # LR schedule
            if self.lr_schedule == "cosine":
                if epoch <= self.warmup_epochs:
                    self.warmup_scheduler.step()
                else:
                    self.cosine_scheduler.step()
            else:
                self.plateau_scheduler.step(val_loss)

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.epochs_no_improve = 0
                self.best_state = {
                    k: v.cpu().clone() for k, v in self.model.state_dict().items()
                }
            else:
                self.epochs_no_improve += 1

            if epoch % log_every == 0 or epoch == 1:
                lr = self.optimizer.param_groups[0]["lr"]
                log.info(
                    f"  Epoch {epoch:3d} | "
                    f"train_loss={train_loss:.4f} | "
                    f"val_loss={val_loss:.4f} | "
                    f"val_R²={val_metrics['r2']:+.4f} | "
                    f"lr={lr:.1e} | {ep_time:.1f}s"
                )

            if self.epochs_no_improve >= self.patience:
                log.info(f"  Early stopping at epoch {epoch} (patience={self.patience})")
                break

        elapsed = time.time() - t_start
        log.info(f"  Training complete in {elapsed:.0f}s ({epoch} epochs)")

        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)

        return {
            "epochs_trained": epoch,
            "best_val_loss": round(self.best_val_loss, 4),
            "elapsed_s": round(elapsed, 1),
        }

    def save_checkpoint(self, path: str) -> None:
        state = self.best_state if self.best_state is not None else self.model.state_dict()
        # Strip torch.compile's _orig_mod. prefix so plain ArchitectureI can load
        if any(k.startswith("_orig_mod.") for k in state.keys()):
            state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
        torch.save(state, path)
        log.info(f"  Checkpoint saved: {path}")

    def load_checkpoint(self, path: str) -> None:
        state = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        log.info(f"  Checkpoint loaded: {path}")

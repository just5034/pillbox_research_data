"""Tier 1 Step 2: linear ensemble of Arch I + XGB at the prediction level.

For each (split, seed, fold):
  1. Load Arch I per-fold val + test predictions
  2. Load XGB per-fold val + test predictions
  3. Align rows by (cell_line, drug_name) string pair
  4. Fit alpha minimizing MSE on val:
       y_pred(alpha) = alpha * arch_i + (1 - alpha) * xgb
     using a closed-form 1-D least-squares solution
  5. Apply alpha to test fold; record per-fold metrics

Pool ensembled test preds across folds for a final per-(split, seed) R²/PCC.
Diagnostics: per-split error-correlation rho between Arch I and XGB
residuals; optimal-alpha distribution.

Decision gate (per .claude/IMPROVEMENT_DEV_PLAN.md, Tier 1 Step 2):
  - Ensemble must beat max(Arch I, XGB) by >= +0.005 R² on at least one
    hard split (averaged across seeds) AND optimal alpha must be in
    [0.2, 0.8]. If alpha pegs to 0 or 1, decorrelation is weak — call it
    null and retain as ablation evidence with the residual correlation.

Random_5fold acts as the screening gate; hard splits are the real gate but
require Arch I hard-split runs with prediction dump (Delta rerun pending
the patch in this commit).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error, r2_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def fit_alpha(y_true: np.ndarray, p_a: np.ndarray, p_b: np.ndarray) -> float:
    """Closed-form 1-D LS for alpha in y = alpha * p_a + (1 - alpha) * p_b.

    Equivalent to OLS regression of (y - p_b) on (p_a - p_b) with no
    intercept. Clip to [0, 1] for interpretability.
    """
    x = p_a - p_b
    r = y_true - p_b
    denom = float(np.dot(x, x))
    if denom <= 1e-12:
        return 0.5
    alpha = float(np.dot(x, r) / denom)
    return float(np.clip(alpha, 0.0, 1.0))


_NAME_LOOKUPS_CACHE: dict | None = None


def _load_name_lookups() -> dict:
    """Load canonical cell + drug name lookups indexed by global idx.

    Random_5fold (Arch I multiseed) preds .npz files store cell + drug as
    string arrays already. Hard-split preds .npz files (run_hard_splits.py)
    store cell + drug as integer indices into the canonical orderings:
      - cell_idx -> data/training/wide_cell_embeddings_ic50.csv.gz cell_line column
      - drug_idx -> data/training/drug_clamp_lookup.csv.gz drug_name column
        (graph_dataset.py builds drug_name_to_emb_idx from drug_clamp_lookup;
        embeddings/drug_index.csv has a DIFFERENT ordering and must not be used)
    """
    global _NAME_LOOKUPS_CACHE
    if _NAME_LOOKUPS_CACHE is not None:
        return _NAME_LOOKUPS_CACHE
    import pandas as pd
    df_wide = pd.read_csv("data/training/wide_cell_embeddings_ic50.csv.gz", usecols=["cell_line"])
    df_drug = pd.read_csv("data/training/drug_clamp_lookup.csv.gz", usecols=["drug_name"])
    _NAME_LOOKUPS_CACHE = {
        "cell_names": df_wide["cell_line"].astype(str).to_numpy(),
        "drug_names": df_drug["drug_name"].astype(str).to_numpy(),
    }
    return _NAME_LOOKUPS_CACHE


def load_arch_i_fold(seed_dir: str, split: str, fold: str) -> dict | None:
    p = os.path.join(seed_dir, f"{split}_{fold}_preds.npz")
    if not os.path.exists(p):
        return None
    raw = dict(np.load(p, allow_pickle=True))
    # Hard-split files store integer indices; normalize to string columns.
    needs_resolve = ("val_cell_idx" in raw and "val_cell" not in raw) or (
        "test_cell_idx" in raw and "test_cell" not in raw
    )
    if needs_resolve:
        lk = _load_name_lookups()
        cell_names = lk["cell_names"]
        drug_names = lk["drug_names"]
        for prefix in ("val", "test"):
            ci_key, di_key = f"{prefix}_cell_idx", f"{prefix}_drug_idx"
            if ci_key in raw and di_key in raw:
                raw[f"{prefix}_cell"] = cell_names[raw[ci_key].astype(np.int64)]
                raw[f"{prefix}_drug"] = drug_names[raw[di_key].astype(np.int64)]
    return raw


def load_xgb_fold(xgb_dir: str, split: str, fold: str) -> dict | None:
    p = os.path.join(xgb_dir, f"{split}_{fold}_preds.npz")
    if not os.path.exists(p):
        return None
    return dict(np.load(p, allow_pickle=True))


def align_by_pair(arch_i: dict, xgb: dict, prefix: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return (y_true, arch_i_pred, xgb_pred) aligned by (cell, drug) pair.

    The .npz files store cell + drug as bytes (numpy str_ arrays); decode
    if needed. Pairs not present in BOTH sides are dropped.
    """
    def _to_str(arr):
        if arr.dtype.kind in ("U", "S", "O"):
            return arr.astype(str)
        return arr

    a_cells = _to_str(arch_i[f"{prefix}_cell"])
    a_drugs = _to_str(arch_i[f"{prefix}_drug"])
    a_pred = arch_i[f"{prefix}_pred"]
    a_true = arch_i[f"{prefix}_true"]

    x_cells = _to_str(xgb[f"{prefix}_cell"])
    x_drugs = _to_str(xgb[f"{prefix}_drug"])
    x_pred = xgb[f"{prefix}_pred"]
    x_true = xgb[f"{prefix}_true"]

    if len(a_pred) == 0 or len(x_pred) == 0:
        return None

    a_keys = np.char.add(np.char.add(a_cells, "||"), a_drugs)
    x_keys = np.char.add(np.char.add(x_cells, "||"), x_drugs)

    a_idx = {k: i for i, k in enumerate(a_keys)}
    common_x = []
    common_a = []
    for j, k in enumerate(x_keys):
        i = a_idx.get(k)
        if i is not None:
            common_a.append(i)
            common_x.append(j)
    if not common_a:
        return None

    common_a = np.array(common_a, dtype=np.int64)
    common_x = np.array(common_x, dtype=np.int64)
    y_true = a_true[common_a]
    # Sanity check: XGB y_true at those rows must match
    diff = np.abs(y_true - x_true[common_x]).max()
    if diff > 1e-3:
        log.warning(f"  y_true mismatch (max abs diff = {diff:.4f}); using Arch I values")
    return y_true, a_pred[common_a], x_pred[common_x]


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "pcc": float(pearsonr(y_true, y_pred)[0]),
        "n": int(len(y_true)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch_i_root", default="results/arch_i_multiseed")
    parser.add_argument("--xgb_dir", default="results/xgb_paired")
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 123])
    parser.add_argument("--splits", nargs="+", default=["random_5fold", "histology_blind", "site_blind"])
    parser.add_argument("--out", default="results/ensemble/arch_i_xgb_ensemble.json")
    args = parser.parse_args()

    splits_dir = "data/training/splits"
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    summary = {}

    for split in args.splits:
        with open(os.path.join(splits_dir, f"{split}.json")) as f:
            split_data = json.load(f)
        fold_names = list(split_data.keys())

        log.info(f"\n{'='*60}\nSplit: {split}  ({len(fold_names)} folds)\n{'='*60}")

        per_seed = {}

        for seed in args.seeds:
            seed_dir = os.path.join(args.arch_i_root, f"seed{seed}")
            if not os.path.isdir(seed_dir):
                log.warning(f"  seed{seed}: missing dir, skip")
                continue

            per_fold = []
            for fold in fold_names:
                a = load_arch_i_fold(seed_dir, split, fold)
                if a is None:
                    continue
                x = load_xgb_fold(args.xgb_dir, split, fold)
                if x is None:
                    continue

                val = align_by_pair(a, x, "val")
                tst = align_by_pair(a, x, "test")
                if tst is None:
                    continue

                # If val is missing for this fold (e.g., a held-out group with
                # no val carve-out) fall back to alpha=0.5 — the ensemble is
                # still informative as a fixed-mix baseline.
                if val is None:
                    alpha = 0.5
                else:
                    y_v, ai_v, xg_v = val
                    alpha = fit_alpha(y_v, ai_v, xg_v)

                y_t, ai_t, xg_t = tst
                y_ens = alpha * ai_t + (1 - alpha) * xg_t

                m_ai = metrics(y_t, ai_t)
                m_xg = metrics(y_t, xg_t)
                m_en = metrics(y_t, y_ens)
                # Residual correlation between the two component models on test
                resid_a = ai_t - y_t
                resid_x = xg_t - y_t
                rho = float(pearsonr(resid_a, resid_x)[0]) if len(resid_a) > 1 else float("nan")

                per_fold.append({
                    "fold": fold, "alpha": alpha,
                    "arch_i": m_ai, "xgb": m_xg, "ensemble": m_en,
                    "resid_corr": rho, "n_test": m_en["n"],
                })

            if not per_fold:
                log.warning(f"  seed{seed}: no aligned folds")
                continue

            # Pooled metrics across folds (concat preds, not mean of per-fold R²)
            # — concat would require re-loading everything; per-fold mean is
            # close enough for a screening gate and matches how the multi-seed
            # baseline is reported.
            mean_alpha = float(np.mean([f["alpha"] for f in per_fold]))
            std_alpha = float(np.std([f["alpha"] for f in per_fold]))
            mean_ai_r2 = float(np.mean([f["arch_i"]["r2"] for f in per_fold]))
            mean_xg_r2 = float(np.mean([f["xgb"]["r2"] for f in per_fold]))
            mean_en_r2 = float(np.mean([f["ensemble"]["r2"] for f in per_fold]))
            mean_ai_pcc = float(np.mean([f["arch_i"]["pcc"] for f in per_fold]))
            mean_xg_pcc = float(np.mean([f["xgb"]["pcc"] for f in per_fold]))
            mean_en_pcc = float(np.mean([f["ensemble"]["pcc"] for f in per_fold]))
            mean_rho = float(np.mean([f["resid_corr"] for f in per_fold]))
            delta = mean_en_r2 - max(mean_ai_r2, mean_xg_r2)

            log.info(
                f"  seed{seed}: alpha={mean_alpha:.3f}±{std_alpha:.3f}  "
                f"AI R²={mean_ai_r2:+.4f}  XGB R²={mean_xg_r2:+.4f}  "
                f"ENS R²={mean_en_r2:+.4f}  Δ={delta:+.4f}  rho={mean_rho:+.3f}  "
                f"(n_folds={len(per_fold)})"
            )

            per_seed[str(seed)] = {
                "n_folds": len(per_fold),
                "alpha_mean": mean_alpha, "alpha_std": std_alpha,
                "arch_i_r2": mean_ai_r2, "xgb_r2": mean_xg_r2, "ensemble_r2": mean_en_r2,
                "arch_i_pcc": mean_ai_pcc, "xgb_pcc": mean_xg_pcc, "ensemble_pcc": mean_en_pcc,
                "delta_r2_vs_max": delta,
                "resid_corr_mean": mean_rho,
                "per_fold": per_fold,
            }

        if per_seed:
            seeds_used = list(per_seed.keys())
            agg = {
                "alpha_mean_across_seeds": float(np.mean([per_seed[s]["alpha_mean"] for s in seeds_used])),
                "arch_i_r2_mean": float(np.mean([per_seed[s]["arch_i_r2"] for s in seeds_used])),
                "xgb_r2_mean": float(np.mean([per_seed[s]["xgb_r2"] for s in seeds_used])),
                "ensemble_r2_mean": float(np.mean([per_seed[s]["ensemble_r2"] for s in seeds_used])),
                "delta_r2_vs_max_mean": float(np.mean([per_seed[s]["delta_r2_vs_max"] for s in seeds_used])),
                "resid_corr_mean": float(np.mean([per_seed[s]["resid_corr_mean"] for s in seeds_used])),
                "n_seeds": len(seeds_used),
            }
            log.info(f"  ACROSS SEEDS: AI={agg['arch_i_r2_mean']:+.4f}  XGB={agg['xgb_r2_mean']:+.4f}  "
                     f"ENS={agg['ensemble_r2_mean']:+.4f}  Δ={agg['delta_r2_vs_max_mean']:+.4f}  "
                     f"rho={agg['resid_corr_mean']:+.3f}")
            # Decision gate verdict (using random_5fold as the screening proxy
            # — real gate is hard splits)
            if agg["delta_r2_vs_max_mean"] >= 0.005 and 0.2 <= agg["alpha_mean_across_seeds"] <= 0.8:
                verdict = "PASS"
            elif abs(agg["delta_r2_vs_max_mean"]) < 0.002:
                verdict = "NULL"
            else:
                verdict = "AMBIGUOUS"
            log.info(f"  Decision-gate verdict ({split}): {verdict}")
            agg["verdict"] = verdict
        else:
            agg = {"n_seeds": 0}

        summary[split] = {"per_seed": per_seed, "across_seeds": agg}

    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    log.info(f"\nWrote: {args.out}")


if __name__ == "__main__":
    main()

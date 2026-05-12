"""Null distribution for the cross-architecture residual-ρ claim.

Observed (D-090, D-092):
    ρ(Arch I residuals, XGB residuals) = +0.95 random, +0.94 hard splits.
    Interpreted as evidence that Arch I and XGB converge on the same
    low-rank tissue/lineage axis ("lineage saturation").

Reviewer attack: ρ=0.95 might just reflect that both models train on the
same features (CpGPT + PCA + CLAMP). To support the "lineage saturation"
claim, we need to show that same-feature-stack models with DIFFERENT
inductive biases agree LESS than same-feature-stack models with the SAME
inductive bias would. The null:

    ρ_null = ρ(Arch I-seed-A residuals, Arch I-seed-B residuals)
             on the same test fold, for all seed pairs.

If ρ_null > ρ(Arch I, XGB) by a clear margin, then cross-arch ρ has
genuine signal beyond shared features (the architectures diverge from
each other but both bind to lineage). If ρ_null ≈ ρ(Arch I, XGB),
the lineage-saturation interpretation is weak and the claim should
be reframed as "models trained on this feature stack share residual
structure" without the saturation framing.

Inputs (all per-fold .npz files saved by trainer.predict_dataset):
    Local:  results/arch_i_multiseed/seed{42,7,123}/<split>_fold_{k}_preds.npz
            (random_5fold)
    Delta:  results/arch_i_hard_preds/seed{42,7,123}/<split>_<fold>_preds.npz
            (histology_blind, site_blind)

Usage:
    python scripts/residual_rho_null.py --split random_5fold \
        --arch_i_root results/arch_i_multiseed
    python scripts/residual_rho_null.py --split histology_blind \
        --arch_i_root results/arch_i_hard_preds
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr

REPO = Path(__file__).resolve().parent.parent
SEEDS = [42, 7, 123]


def load_fold_preds(seed_dir: Path, split: str, fold: str) -> dict | None:
    """Load per-fold preds.npz. Handles both random_5fold (uses fold_K naming)
    and hard splits (uses tissue/site name as fold name)."""
    path = seed_dir / f"{split}_{fold}_preds.npz"
    if not path.exists():
        return None
    return dict(np.load(path, allow_pickle=True))


def align_by_pair(a: dict, b: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Align two preds dicts by (cell_idx, drug_idx) — both come from the same
    Arch I run schema, so test_cell_idx and test_drug_idx are the integer
    indices used at training time. Same fold => identical test set => alignment
    is trivial unless ordering differs (which it shouldn't, but verify)."""
    if "test_pred" not in a or "test_pred" not in b:
        return None
    a_keys = np.stack([a["test_cell_idx"], a["test_drug_idx"]], axis=1)
    b_keys = np.stack([b["test_cell_idx"], b["test_drug_idx"]], axis=1)
    if a_keys.shape != b_keys.shape:
        return None
    if not np.array_equal(a_keys, b_keys):
        # Reorder b to match a
        a_lookup = {tuple(k): i for i, k in enumerate(a_keys.tolist())}
        order = []
        for k in b_keys.tolist():
            i = a_lookup.get(tuple(k))
            if i is None:
                continue
            order.append(i)
        # If we can't recover a 1:1 alignment, give up on this fold
        if len(order) != len(b_keys):
            return None
        # Build common-row indices in BOTH a and b
        a_idx = np.array([a_lookup[tuple(k)] for k in b_keys.tolist()])
        return a["test_true"][a_idx], a["test_pred"][a_idx], b["test_pred"]
    return a["test_true"], a["test_pred"], b["test_pred"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True,
                    choices=["random_5fold", "histology_blind", "site_blind"])
    ap.add_argument("--arch_i_root", required=True,
                    help="results/arch_i_multiseed (random) | results/arch_i_hard_preds (hard)")
    ap.add_argument("--out", default="results/residual_rho_null.json")
    ap.add_argument("--cross_arch_rho_observed", type=float, default=None,
                    help="The observed cross-arch ρ from D-092 to compare against. "
                         "Defaults: random=0.95, histology_blind=0.939, site_blind=0.949.")
    args = ap.parse_args()

    if args.cross_arch_rho_observed is None:
        defaults = {"random_5fold": 0.95, "histology_blind": 0.939, "site_blind": 0.949}
        args.cross_arch_rho_observed = defaults[args.split]

    arch_i_root = REPO / args.arch_i_root

    # 1. Discover folds. random_5fold -> fold_0..fold_4. Hard splits -> read split JSON.
    if args.split == "random_5fold":
        folds = [f"fold_{k}" for k in range(5)]
    else:
        with open(REPO / "data" / "training" / "splits" / f"{args.split}.json") as f:
            folds = list(json.load(f).keys())

    print(f"=== Residual-ρ null for {args.split} ({len(folds)} folds, {len(SEEDS)} seeds) ===")

    # 2. For each seed pair (a, b) and each fold: compute ρ on residuals
    same_arch_rho_per_pair: dict[tuple[int, int], list[dict]] = {}
    for sa, sb in combinations(SEEDS, 2):
        same_arch_rho_per_pair[(sa, sb)] = []

    for fold in folds:
        for sa, sb in combinations(SEEDS, 2):
            a = load_fold_preds(arch_i_root / f"seed{sa}", args.split, fold)
            b = load_fold_preds(arch_i_root / f"seed{sb}", args.split, fold)
            if a is None or b is None:
                continue
            aligned = align_by_pair(a, b)
            if aligned is None:
                continue
            y_true, p_a, p_b = aligned
            res_a = p_a - y_true
            res_b = p_b - y_true
            if len(res_a) < 10:
                continue
            rho, _ = pearsonr(res_a, res_b)
            same_arch_rho_per_pair[(sa, sb)].append({
                "fold": fold, "rho": float(rho), "n_test": int(len(res_a)),
                "arch_i_r2_a": float(1 - np.sum((p_a - y_true) ** 2) /
                                     (np.sum((y_true - y_true.mean()) ** 2) + 1e-12)),
                "arch_i_r2_b": float(1 - np.sum((p_b - y_true) ** 2) /
                                     (np.sum((y_true - y_true.mean()) ** 2) + 1e-12)),
            })

    # 3. Aggregate per pair
    print("\nPer-pair same-arch residual ρ (Arch I seed A vs Arch I seed B):")
    summary = {"split": args.split, "cross_arch_rho_observed": args.cross_arch_rho_observed,
               "per_pair": {}}
    rhos_all = []
    for (sa, sb), folds_data in same_arch_rho_per_pair.items():
        if not folds_data:
            print(f"  seed{sa}-seed{sb}: NO DATA (preds files missing — sync from Delta)")
            summary["per_pair"][f"seed{sa}_seed{sb}"] = {"n_folds": 0}
            continue
        rs = [f["rho"] for f in folds_data]
        mean_rho = float(np.mean(rs))
        std_rho = float(np.std(rs))
        rhos_all.extend(rs)
        print(f"  seed{sa}-seed{sb}: ρ = {mean_rho:+.4f} ± {std_rho:.4f}  "
              f"(n_folds={len(rs)})")
        summary["per_pair"][f"seed{sa}_seed{sb}"] = {
            "n_folds": len(rs),
            "rho_mean": mean_rho, "rho_std": std_rho,
            "rho_min": float(np.min(rs)), "rho_max": float(np.max(rs)),
            "per_fold": folds_data,
        }

    if rhos_all:
        same_arch_overall = float(np.mean(rhos_all))
        same_arch_overall_std = float(np.std(rhos_all))
        cross_arch_obs = args.cross_arch_rho_observed
        delta = same_arch_overall - cross_arch_obs

        print(f"\nOverall same-arch ρ across all pairs+folds: {same_arch_overall:+.4f} "
              f"± {same_arch_overall_std:.4f}  (n={len(rhos_all)})")
        print(f"Cross-arch ρ (Arch I vs XGB, from D-090/D-092):  {cross_arch_obs:+.4f}")
        print(f"Δ (same - cross): {delta:+.4f}")

        if delta > 0.03:
            verdict = ("PASS — same-arch ρ exceeds cross-arch ρ by >0.03; "
                       "the cross-arch ρ=0.94 has signal beyond shared-feature redundancy. "
                       "Lineage-saturation framing is supported.")
        elif delta > 0.01:
            verdict = ("WEAK — same-arch ρ exceeds cross-arch ρ by 0.01-0.03; "
                       "lineage-saturation framing is partially supported but "
                       "the gap is narrow. Recommend reframing.")
        else:
            verdict = ("NULL — same-arch ρ is within 0.01 of cross-arch ρ; "
                       "the residual correlation reflects shared features, not "
                       "biological saturation. Drop the lineage-saturation claim "
                       "and reframe as 'shared-feature residual structure.'")
        print("\n" + "=" * 60)
        print(verdict)

        summary["same_arch_overall_rho"] = same_arch_overall
        summary["same_arch_overall_std"] = same_arch_overall_std
        summary["delta_same_minus_cross"] = delta
        summary["verdict"] = verdict
    else:
        print("\nNo data — sync per-fold _preds.npz files from Delta first:")
        print(f"  scp -r jhill5@login.delta.ncsa.illinois.edu:~/pillbox/{args.arch_i_root}/seed{{42,7,123}}/{args.split}_*_preds.npz {args.arch_i_root}/seed*/")
        summary["verdict"] = "INSUFFICIENT_DATA"

    out_path = REPO / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()

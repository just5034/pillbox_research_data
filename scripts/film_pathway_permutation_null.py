"""Permutation null for the FiLM cross-seed pathway-pair structure claim.

Observed (from scripts/film_cross_seed_stability.py / D-088 follow-up):
    Cross-seed Pearson r on pathway-pair cosine-similarity matrices:
        seed42 vs seed7   r = +0.528  (p = 1.4e-19)
        seed42 vs seed123 r = +0.675  (p = 4.7e-35)
        seed7  vs seed123 r = +0.560  (p = 2.9e-22)
    Range r in [0.53, 0.68], n = 253 pairs (23 pathways).

The published p-values are parametric Pearson tests assuming i.i.d. samples,
which the upper-triangle entries of a similarity matrix violate. A reviewer
will demand a permutation null.

This script:
  1. Loads the 3 per-seed gamma matrices (same paths as
     film_cross_seed_stability.py)
  2. For N permutations, shuffles the drug -> pathway assignment ONCE per
     permutation (same shuffle applied to all 3 seeds — preserves the
     "we used the same labeling" symmetry of the observed test)
  3. For each shuffled labeling, computes pathway-pair similarity matrices
     for each seed and the 3 cross-seed Pearson correlations
  4. Compares the observed correlations to the null distribution and
     reports empirical p-values

Empirical p-value rule: p = (# permutations with shuffled-r >= observed-r + 1) / (N + 1).

If observed r >> null, the basis-invariant pathway-pair claim survives.
If observed r ~ null, the claim moves to supplement (or is dropped).

Usage:
    python scripts/film_pathway_permutation_null.py --n_permutations 1000
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

REPO = Path(__file__).resolve().parent.parent

SEED_PATHS = {
    "seed42":  REPO / "results/film_interpretability/film_params_per_drug.npz",
    "seed7":   REPO / "results/film_interpretability/seed7/film_params_per_drug.npz",
    "seed123": REPO / "results/film_interpretability/seed123/film_params_per_drug.npz",
}


def compute_pathway_sim_matrix(gamma: np.ndarray, drug_names: list[str],
                               pathway_map: dict[str, str], min_drugs: int = 3
                               ) -> tuple[list[str], np.ndarray]:
    """Returns (pathway_list, sim_matrix) — same logic as film_cross_seed_stability.py."""
    groups: dict[str, list[int]] = {}
    for i, n in enumerate(drug_names):
        cls = pathway_map.get(n, "Unknown")
        if cls in (None, "nan", "NaN", ""):
            cls = "Unknown"
        groups.setdefault(cls, []).append(i)
    pathways = sorted(c for c, idx in groups.items() if c != "Unknown" and len(idx) >= min_drugs)
    if not pathways:
        return [], np.zeros((0, 0))
    mean_gamma = np.stack([gamma[groups[c]].mean(0) for c in pathways])
    centered = mean_gamma - mean_gamma.mean(axis=0, keepdims=True)
    n_norm = np.linalg.norm(centered, axis=1, keepdims=True)
    n_norm[n_norm < 1e-10] = 1.0
    normed = centered / n_norm
    return pathways, (normed @ normed.T).astype(np.float64)


def cross_seed_correlations(seed_to_gamma: dict, seed_to_drugs: dict,
                            pathway_map: dict[str, str], min_drugs: int = 3
                            ) -> dict[tuple[str, str], float]:
    """Compute cross-seed Pearson r on common pathways."""
    paths_by_seed = {}
    sims_by_seed = {}
    seeds = list(seed_to_gamma.keys())
    for s in seeds:
        paths, sim = compute_pathway_sim_matrix(
            seed_to_gamma[s], seed_to_drugs[s], pathway_map, min_drugs
        )
        paths_by_seed[s] = paths
        sims_by_seed[s] = sim

    common = set(paths_by_seed[seeds[0]])
    for s in seeds[1:]:
        common &= set(paths_by_seed[s])
    common_pathways = sorted(common)
    if len(common_pathways) < 3:
        return {tuple(sorted([a, b])): np.nan for a, b in combinations(seeds, 2)}

    trimmed = {}
    for s in seeds:
        idx = [paths_by_seed[s].index(p) for p in common_pathways]
        trimmed[s] = sims_by_seed[s][np.ix_(idx, idx)]

    n = len(common_pathways)
    triu_i, triu_j = np.triu_indices(n, k=1)
    out = {}
    for a, b in combinations(seeds, 2):
        va = trimmed[a][triu_i, triu_j]
        vb = trimmed[b][triu_i, triu_j]
        r, _ = pearsonr(va, vb)
        out[(a, b)] = float(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drug_index", default="data/training/drug_clamp_lookup.csv.gz",
                    help="Drug name <-> pathway label source. Note: the existing "
                         "FiLM script uses embeddings/drug_index.csv (different "
                         "ordering). Use whatever maps drug_name -> pathway.")
    ap.add_argument("--pathway_index_csv", default="embeddings/drug_index.csv",
                    help="CSV with drug_name + pathway columns (the original source).")
    ap.add_argument("--min_drugs", type=int, default=3)
    ap.add_argument("--n_permutations", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42, help="RNG seed for permutations.")
    ap.add_argument("--out_json", default="results/film_interpretability/cross_seed/permutation_null.json")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    # 1. Load drug -> pathway mapping (the labeling we'll permute)
    pidx_path = REPO / args.pathway_index_csv
    df_di = pd.read_csv(pidx_path)
    if "pathway" not in df_di.columns or "drug_name" not in df_di.columns:
        raise SystemExit(f"{pidx_path} must have drug_name and pathway columns; got {list(df_di.columns)}")
    pathway_map = dict(zip(df_di["drug_name"].astype(str), df_di["pathway"].astype(str)))
    print(f"Loaded {len(pathway_map)} drug->pathway entries; "
          f"{len(set(pathway_map.values()))} unique pathway labels")

    # 2. Load per-seed gamma matrices
    seed_to_gamma = {}
    seed_to_drugs = {}
    for s, p in SEED_PATHS.items():
        if not p.exists():
            raise SystemExit(f"Missing FiLM npz for {s}: {p}. Run analyze_film_interpretability.py first.")
        d = np.load(p, allow_pickle=True)
        seed_to_gamma[s] = d["gamma"]
        seed_to_drugs[s] = [str(x) for x in d["drug_names"]]
        print(f"  {s}: gamma shape {d['gamma'].shape}, n_drugs {len(seed_to_drugs[s])}")

    # 3. Observed correlations
    obs = cross_seed_correlations(seed_to_gamma, seed_to_drugs, pathway_map, args.min_drugs)
    print("\nObserved cross-seed Pearson r:")
    for (a, b), r in obs.items():
        print(f"  {a} vs {b}: r = {r:+.4f}")

    # 4. Permutation null
    drug_keys = sorted(pathway_map.keys())  # deterministic
    drug_labels = np.array([pathway_map[d] for d in drug_keys])

    null_records: list[dict] = []
    print(f"\nRunning {args.n_permutations} permutations...")
    for perm_i in range(args.n_permutations):
        shuffled = drug_labels.copy()
        rng.shuffle(shuffled)
        perm_pathway_map = dict(zip(drug_keys, shuffled.tolist()))

        try:
            r_dict = cross_seed_correlations(
                seed_to_gamma, seed_to_drugs, perm_pathway_map, args.min_drugs
            )
        except Exception as e:
            null_records.append({"perm_i": perm_i, "error": str(e)})
            continue

        rec = {"perm_i": perm_i}
        for k, v in r_dict.items():
            rec[f"{k[0]}_vs_{k[1]}"] = v
        null_records.append(rec)

        if (perm_i + 1) % 100 == 0:
            print(f"  ...{perm_i + 1} done")

    null_df = pd.DataFrame([r for r in null_records if "error" not in r])
    print(f"\nClean permutations: {len(null_df)} / {args.n_permutations}")

    # 5. Empirical p-values: P(r_null >= r_obs) using +1 in numerator and denominator
    # for the deterministic observed value (standard permutation-test convention).
    summary = {"observed": {f"{a}_vs_{b}": r for (a, b), r in obs.items()},
               "null_summary": {}, "p_values": {}, "n_permutations_clean": int(len(null_df))}

    for (a, b), r_obs in obs.items():
        col = f"{a}_vs_{b}"
        null_vals = null_df[col].dropna().to_numpy()
        ge_count = int(np.sum(null_vals >= r_obs))
        # Two-sided: probability of |r_null| >= |r_obs|
        ge_count_abs = int(np.sum(np.abs(null_vals) >= abs(r_obs)))
        p_one_sided = (ge_count + 1) / (len(null_vals) + 1)
        p_two_sided = (ge_count_abs + 1) / (len(null_vals) + 1)
        summary["null_summary"][col] = {
            "mean": float(np.mean(null_vals)),
            "std": float(np.std(null_vals)),
            "median": float(np.median(null_vals)),
            "p95": float(np.quantile(null_vals, 0.95)),
            "p99": float(np.quantile(null_vals, 0.99)),
            "max": float(np.max(null_vals)),
            "min": float(np.min(null_vals)),
        }
        summary["p_values"][col] = {
            "r_observed": float(r_obs),
            "p_one_sided_ge": float(p_one_sided),
            "p_two_sided_abs_ge": float(p_two_sided),
            "n_null_ge": ge_count,
            "n_null_abs_ge": ge_count_abs,
        }
        print(f"\n{col}:")
        print(f"  observed r = {r_obs:+.4f}")
        print(f"  null mean ± std = {np.mean(null_vals):+.4f} ± {np.std(null_vals):.4f}")
        print(f"  null max = {np.max(null_vals):+.4f}, p95 = {np.quantile(null_vals, 0.95):+.4f}")
        print(f"  one-sided p (r_null >= r_obs) = {p_one_sided:.4f}")
        print(f"  two-sided p (|r_null| >= |r_obs|) = {p_two_sided:.4f}")

    # 6. Verdict
    all_p_two = [v["p_two_sided_abs_ge"] for v in summary["p_values"].values()]
    print("\n" + "=" * 60)
    if all(p < 0.05 for p in all_p_two):
        verdict = "PASS — observed r exceeds permutation null at p<0.05 in all 3 cross-seed pairs"
    elif any(p < 0.05 for p in all_p_two):
        verdict = "PARTIAL — some pairs significant, others not"
    else:
        verdict = "NULL — observed r is consistent with random pathway labeling; demote claim"
    summary["verdict"] = verdict
    print(verdict)

    out_path = REPO / args.out_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    null_csv = out_path.with_name("permutation_null_distribution.csv.gz")
    null_df.to_csv(null_csv, index=False, compression="gzip")
    print(f"\nWrote {out_path}")
    print(f"Wrote {null_csv}")


if __name__ == "__main__":
    main()

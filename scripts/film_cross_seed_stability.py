"""Cross-seed stability analysis for FiLM pathway structure.

Per seed: compute pathway x pathway cosine-similarity matrix from centered
pathway-mean gamma vectors. Across seeds: correlate the upper triangles of
those matrices. If the pathway-pair relationships are basis-invariant, the
correlations should be high even when the specific dimension indices differ.

Usage:
    python scripts/film_cross_seed_stability.py
"""

from __future__ import annotations

import argparse
import os
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr


SEED_PATHS = {
    "seed42": "results/film_interpretability/film_params_per_drug.npz",
    "seed7":  "results/film_interpretability/seed7/film_params_per_drug.npz",
    "seed123": "results/film_interpretability/seed123/film_params_per_drug.npz",
}


def load_seed(npz_path, pathway_map, min_drugs=3):
    d = np.load(npz_path, allow_pickle=True)
    gamma = d["gamma"]
    drug_names = [str(x) for x in d["drug_names"]]

    groups: dict[str, list[int]] = {}
    for i, n in enumerate(drug_names):
        cls = pathway_map.get(n, "Unknown")
        if cls in (None, "nan", "NaN", ""):
            cls = "Unknown"
        groups.setdefault(cls, []).append(i)

    pathways = sorted(
        c for c, idx in groups.items() if c != "Unknown" and len(idx) >= min_drugs
    )
    mean_gamma = np.stack([gamma[groups[c]].mean(0) for c in pathways])
    centered = mean_gamma - mean_gamma.mean(axis=0, keepdims=True)

    n_norm = np.linalg.norm(centered, axis=1, keepdims=True)
    n_norm[n_norm < 1e-10] = 1.0
    normed = centered / n_norm
    sim = normed @ normed.T

    return pathways, sim


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--drug_index", default="embeddings/drug_index.csv")
    p.add_argument("--out_dir", default="results/film_interpretability/cross_seed")
    p.add_argument("--min_drugs", type=int, default=3)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    df_di = pd.read_csv(args.drug_index)
    pathway_map = dict(zip(df_di["drug_name"].astype(str), df_di["pathway"].astype(str)))

    seeds = list(SEED_PATHS.keys())
    paths_by_seed = {}
    sims_by_seed = {}
    for s in seeds:
        pathways, sim = load_seed(SEED_PATHS[s], pathway_map, args.min_drugs)
        paths_by_seed[s] = pathways
        sims_by_seed[s] = sim
        print(f"{s}: {len(pathways)} pathways with >={args.min_drugs} drugs")

    common = set(paths_by_seed[seeds[0]])
    for s in seeds[1:]:
        common &= set(paths_by_seed[s])
    common_pathways = sorted(common)
    print(f"Pathways present in all seeds: {len(common_pathways)}")

    trimmed = {}
    for s in seeds:
        idx = [paths_by_seed[s].index(p) for p in common_pathways]
        trimmed[s] = sims_by_seed[s][np.ix_(idx, idx)]

    print("\n=== cross-seed correlation of pathway-pair similarity matrices ===")
    n = len(common_pathways)
    triu_i, triu_j = np.triu_indices(n, k=1)
    for a, b in combinations(seeds, 2):
        va = trimmed[a][triu_i, triu_j]
        vb = trimmed[b][triu_i, triu_j]
        r, pval = pearsonr(va, vb)
        print(f"  {a} vs {b}: Pearson r = {r:+.4f} (p = {pval:.3e}, n pairs = {len(va)})")

    mean_sim = np.mean([trimmed[s] for s in seeds], axis=0)

    print("\n=== robustly high-similarity pairs (mean sim > 0.5, min sim > 0.3 across all 3 seeds) ===")
    pairs = []
    for i, j in zip(triu_i, triu_j):
        vals = np.array([trimmed[s][i, j] for s in seeds])
        if vals.mean() > 0.5 and vals.min() > 0.3:
            pairs.append((common_pathways[i], common_pathways[j], vals.mean(), vals.min(), vals.max()))
    pairs.sort(key=lambda x: -x[2])
    for p1, p2, mn, lo, hi in pairs[:20]:
        print(f"  {p1:40s} <-> {p2:40s}  mean={mn:+.3f} [{lo:+.3f}, {hi:+.3f}]")

    print("\n=== robustly anti-correlated pairs (mean sim < -0.3, max sim < -0.1 across all 3 seeds) ===")
    anti = []
    for i, j in zip(triu_i, triu_j):
        vals = np.array([trimmed[s][i, j] for s in seeds])
        if vals.mean() < -0.3 and vals.max() < -0.1:
            anti.append((common_pathways[i], common_pathways[j], vals.mean(), vals.min(), vals.max()))
    anti.sort(key=lambda x: x[2])
    for p1, p2, mn, lo, hi in anti[:20]:
        print(f"  {p1:40s} <-> {p2:40s}  mean={mn:+.3f} [{lo:+.3f}, {hi:+.3f}]")

    fig, axes = plt.subplots(1, 4, figsize=(26, 7))
    vmax = 1.0
    for ax, s in zip(axes[:3], seeds):
        im = ax.imshow(trimmed[s], cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(common_pathways, rotation=90, fontsize=7)
        ax.set_yticklabels(common_pathways, fontsize=7)
        ax.set_title(f"{s} pathway-pair cosine similarity")
    im = axes[3].imshow(mean_sim, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    axes[3].set_xticks(range(n))
    axes[3].set_yticks(range(n))
    axes[3].set_xticklabels(common_pathways, rotation=90, fontsize=7)
    axes[3].set_yticklabels(common_pathways, fontsize=7)
    axes[3].set_title("mean across seeds")
    fig.colorbar(im, ax=axes, fraction=0.015, pad=0.02)
    out = os.path.join(args.out_dir, "pathway_similarity_cross_seed.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {out}")

    rows = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            vals = [trimmed[s][i, j] for s in seeds]
            rows.append({
                "pathway_a": common_pathways[i],
                "pathway_b": common_pathways[j],
                **{f"sim_{s}": v for s, v in zip(seeds, vals)},
                "mean": float(np.mean(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "std": float(np.std(vals)),
            })
    df_out = pd.DataFrame(rows)
    csv_out = os.path.join(args.out_dir, "pathway_pair_similarity_cross_seed.csv")
    df_out.to_csv(csv_out, index=False)
    print(f"Saved {csv_out}")


if __name__ == "__main__":
    main()

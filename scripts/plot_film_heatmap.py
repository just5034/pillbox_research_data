"""Plot FiLM drug-class heatmaps from the pre-extracted npz.

The extraction step (analyze_film_interpretability.py) already ran on Delta
and saved γ, β, and drug_names to film_params_per_drug.npz. Delta's matplotlib
was broken (numpy incompat), so this script does only the local plotting:
load the npz, join pathway annotations from embeddings/drug_index.csv, group
drugs by pathway, and render heatmaps.

Usage:
    python scripts/plot_film_heatmap.py
"""

from __future__ import annotations

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage
from scipy.spatial.distance import pdist


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--npz", default="results/film_interpretability/film_params_per_drug.npz")
    p.add_argument("--drug_index", default="embeddings/drug_index.csv")
    p.add_argument("--out_dir", default="results/film_interpretability")
    p.add_argument("--min_drugs", type=int, default=3,
                   help="Minimum drugs per pathway to include in heatmap")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    d = np.load(args.npz, allow_pickle=True)
    gamma = d["gamma"]
    beta = d["beta"]
    drug_names = [str(x) for x in d["drug_names"]]
    node_dim = gamma.shape[1]
    print(f"Loaded γ {gamma.shape}, β {beta.shape}, {len(drug_names)} drugs")
    print(f"γ: mean={gamma.mean():.4f} std={gamma.std():.4f} "
          f"min={gamma.min():.3f} max={gamma.max():.3f}")
    print(f"β: mean={beta.mean():.4f} std={beta.std():.4f} "
          f"min={beta.min():.3f} max={beta.max():.3f}")

    df_di = pd.read_csv(args.drug_index)
    pathway_map = dict(zip(df_di["drug_name"].astype(str), df_di["pathway"].astype(str)))
    matched = sum(1 for n in drug_names if n in pathway_map)
    print(f"Pathway annotations matched: {matched}/{len(drug_names)}")

    groups: dict[str, list[int]] = {}
    for i, n in enumerate(drug_names):
        cls = pathway_map.get(n, "Unknown")
        if cls in (None, "nan", "NaN", ""):
            cls = "Unknown"
        groups.setdefault(cls, []).append(i)

    pathway_names = sorted(
        (c for c, idx in groups.items() if c != "Unknown" and len(idx) >= args.min_drugs),
        key=lambda c: -len(groups[c]),
    )
    if not pathway_names:
        raise SystemExit(f"No pathways with ≥{args.min_drugs} drugs — check drug_index.csv")

    n_classes = len(pathway_names)
    class_gamma = np.stack([gamma[groups[c]].mean(0) for c in pathway_names])
    class_beta = np.stack([beta[groups[c]].mean(0) for c in pathway_names])
    class_n = np.array([len(groups[c]) for c in pathway_names])

    summary = pd.DataFrame({
        "pathway": pathway_names,
        "n_drugs": class_n,
        "gamma_mean_abs_dev_from_1": np.abs(class_gamma - 1.0).mean(axis=1),
        "beta_mean_abs": np.abs(class_beta).mean(axis=1),
    })
    summary_path = os.path.join(args.out_dir, "film_pathway_summary.csv")
    summary.to_csv(summary_path, index=False)
    print(f"Wrote {summary_path}")
    print(summary.to_string(index=False))

    order = np.argsort([-n for n in class_n])
    pathway_names_o = [pathway_names[i] for i in order]
    class_gamma_o = class_gamma[order]
    class_beta_o = class_beta[order]
    class_n_o = class_n[order]

    ylabels = [f"{c} (n={n})" for c, n in zip(pathway_names_o, class_n_o)]

    _plot(class_gamma_o - 1.0, ylabels,
          "FiLM γ deviation from identity (per drug pathway × dim)",
          os.path.join(args.out_dir, "film_gamma_heatmap.png"))
    _plot(class_beta_o, ylabels,
          "FiLM β shift (per drug pathway × dim)",
          os.path.join(args.out_dir, "film_beta_heatmap.png"))

    gamma_bar = class_gamma_o.mean(axis=0, keepdims=True)
    beta_bar = class_beta_o.mean(axis=0, keepdims=True)
    class_gamma_c = class_gamma_o - gamma_bar
    class_beta_c = class_beta_o - beta_bar
    print(f"\nGlobal pathway-mean γ: {gamma_bar.mean():.3f} (std across dims {gamma_bar.std():.3f})")
    print(f"Global pathway-mean β: {beta_bar.mean():.3f} (std across dims {beta_bar.std():.3f})")

    _plot(class_gamma_c, ylabels,
          "FiLM γ centered (pathway γ − mean-across-pathways γ)",
          os.path.join(args.out_dir, "film_gamma_centered_heatmap.png"))
    _plot(class_beta_c, ylabels,
          "FiLM β centered (pathway β − mean-across-pathways β)",
          os.path.join(args.out_dir, "film_beta_centered_heatmap.png"))

    print("\nTop divergent dimensions per pathway (γ deviation from 1.0):")
    for c, n, row in zip(pathway_names_o, class_n_o, class_gamma_o):
        dev = row - 1.0
        top = np.argsort(np.abs(dev))[::-1][:5]
        s = ", ".join(f"d{i}:{dev[i]:+.3f}" for i in top)
        print(f"  {c} (n={n}): {s}")

    print("\nTop pathway-SPECIFIC dimensions (γ − mean-across-pathways):")
    for c, n, row in zip(pathway_names_o, class_n_o, class_gamma_c):
        top = np.argsort(np.abs(row))[::-1][:5]
        s = ", ".join(f"d{i}:{row[i]:+.3f}" for i in top)
        print(f"  {c} (n={n}): {s}")

    _clustermap(class_gamma_c, ylabels,
                "FiLM γ centered, pathways clustered by modulation signature",
                os.path.join(args.out_dir, "film_gamma_clustermap.png"))
    _clustermap(class_beta_c, ylabels,
                "FiLM β centered, pathways clustered by modulation signature",
                os.path.join(args.out_dir, "film_beta_clustermap.png"))


def _clustermap(data, ylabels, title, out_path, method="average", metric="cosine"):
    """Dendrogram (left) + row-reordered heatmap (right), shared y-axis."""
    link = linkage(pdist(data, metric=metric), method=method)
    order = leaves_list(link)
    data_r = data[order]
    ylabels_r = [ylabels[i] for i in order]

    h = max(5.0, 0.38 * len(ylabels))
    fig = plt.figure(figsize=(16, h))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 3.5], wspace=0.02)
    ax_d = fig.add_subplot(gs[0, 0])
    ax_h = fig.add_subplot(gs[0, 1])

    dendrogram(link, orientation="left", ax=ax_d, color_threshold=0,
               above_threshold_color="black", no_labels=True)
    ax_d.invert_yaxis()
    ax_d.set_xticks([])
    for s in ("top", "right", "bottom", "left"):
        ax_d.spines[s].set_visible(False)

    v = max(abs(data_r.min()), abs(data_r.max()))
    im = ax_h.imshow(data_r, aspect="auto", cmap="RdBu_r", vmin=-v, vmax=v)
    ax_h.set_yticks(range(len(ylabels_r)))
    ax_h.set_yticklabels(ylabels_r, fontsize=9)
    ax_h.yaxis.tick_right()
    ax_h.set_xlabel("Gene-node embedding dimension")
    ax_h.set_title(title)
    fig.colorbar(im, ax=ax_h, fraction=0.02, pad=0.12)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}  (cluster order: {', '.join(ylabels_r)})")


def _plot(data, ylabels, title, out_path):
    h = max(4.0, 0.35 * len(ylabels))
    fig, ax = plt.subplots(figsize=(12, h))
    v = max(abs(data.min()), abs(data.max()))
    im = ax.imshow(data, aspect="auto", cmap="RdBu_r", vmin=-v, vmax=v)
    ax.set_yticks(range(len(ylabels)))
    ax.set_yticklabels(ylabels, fontsize=9)
    ax.set_xlabel("Gene-node embedding dimension")
    ax.set_title(title)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()

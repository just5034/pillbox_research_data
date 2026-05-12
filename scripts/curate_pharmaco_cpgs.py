"""Build the pharmacogenomic CpG channel for Arch I sparse bio augmentation.

Reads 13 literature-curated pharmaco-CpG beta values from the GSE68379 raw
matrix (pulled via scp from Delta after GEO re-download), aligns rows with
the canonical training-cohort cell ordering, z-scores each probe, and
writes the aligned matrix + full provenance.

Tier 0 Subtask B output spec (plan file `.claude/IMPROVEMENT_DEV_PLAN.md`):
    data/sparse_bio_channel/pharmaco_cpgs.npy
    data/sparse_bio_channel/normalization.json
    data/sparse_bio_channel/feature_provenance.csv
    data/sparse_bio_channel/missing_flags.csv
    data/sparse_bio_channel/cell_ordering.txt

Usage:
    python scripts/curate_pharmaco_cpgs.py
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd


PROBE_PROVENANCE = [
    ("cg12434587", "MGMT",    "promoter methylation silences MGMT; temozolomide response",                "Hegi et al. 2005 NEJM"),
    ("cg12981137", "MGMT",    "promoter methylation",                                                     "Hegi et al. 2005 NEJM"),
    ("cg02941816", "MGMT",    "promoter methylation",                                                     "Hegi et al. 2005 NEJM"),
    ("cg00893636", "MLH1",    "promoter methylation silences MLH1; MSI phenotype, 5-FU resistance",       "Herman et al. 1998 PNAS"),
    ("cg11600697", "MLH1",    "promoter methylation",                                                     "Herman et al. 1998 PNAS"),
    ("cg23658326", "MLH1",    "promoter methylation",                                                     "Herman et al. 1998 PNAS"),
    ("cg08993267", "BRCA1",   "promoter methylation silences BRCA1; PARP inhibitor response",             "Esteller et al. 2000 JNCI"),
    ("cg19531713", "BRCA1",   "promoter methylation",                                                     "Esteller et al. 2000 JNCI"),
    ("cg04658354", "BRCA1",   "promoter methylation",                                                     "Esteller et al. 2000 JNCI"),
    ("cg13601799", "CDKN2A",  "promoter methylation silences p16; cell-cycle checkpoint loss",            "Herman et al. 1995 Cancer Res"),
    ("cg03079681", "CDKN2A",  "promoter methylation",                                                     "Herman et al. 1995 Cancer Res"),
    ("cg06928838", "GSTP1",   "promoter methylation; platinum response modifier",                         "Esteller et al. 1998"),
    ("cg21554552", "RASSF1A", "pan-cancer tumor-suppressor silencing",                                    "Dammann et al. 2000 Nat Genet"),
]


def load_raw(tsv_path):
    """Parse the GSE68379 processed matrix, handling R-style row-name shift
    (header has N labels, data rows have N+1 values: [row_idx, probe, vals...]).
    Also strips interleaved Detection.Pval columns if present."""
    with open(tsv_path) as f:
        header = f.readline().rstrip("\n").split("\t")
        first_data = f.readline().rstrip("\n").split("\t")
    n_header, n_data = len(header), len(first_data)
    print(f"  header cols: {n_header}, data cols: {n_data}")

    if n_data == n_header + 1:
        col_names = ["row_idx", "probe"] + header[1:]
    elif n_data == n_header:
        if header[0].lower().startswith("row"):
            col_names = ["row_idx", "probe"] + header[2:]
        else:
            col_names = ["probe"] + header[1:]
    else:
        raise ValueError(f"Column count mismatch: header={n_header}, data={n_data}")

    df = pd.read_csv(tsv_path, sep="\t", header=0, names=col_names)
    if "row_idx" in df.columns:
        df = df.drop(columns=["row_idx"])
    df = df.set_index("probe")

    avg_cols = [c for c in df.columns if "AVG.Beta" in c]
    if avg_cols:
        df = df[avg_cols]
        df.columns = [c.replace("_AVG.Beta", "") for c in df.columns]
    return df


def load_canonical_cell_order(wide_emb_path):
    df = pd.read_csv(wide_emb_path, usecols=["cell_line"])
    return [str(c) for c in df["cell_line"].tolist()]


def zscore(mat, axis=0):
    mean = np.nanmean(mat, axis=axis, keepdims=True)
    std = np.nanstd(mat, axis=axis, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    return (mat - mean) / std, mean.squeeze(axis), std.squeeze(axis)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw_tsv", default="data/sparse_bio_channel/pharmaco_cpgs.tsv")
    p.add_argument("--wide_emb", default="data/training/wide_cell_embeddings_ic50.csv.gz")
    p.add_argument("--out_dir", default="data/sparse_bio_channel")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Loading raw β matrix from {args.raw_tsv}")
    df_raw = load_raw(args.raw_tsv)
    print(f"  raw shape: {df_raw.shape} (probes × cells)")

    expected_probes = [p[0] for p in PROBE_PROVENANCE]
    missing_probes = [p for p in expected_probes if p not in df_raw.index]
    if missing_probes:
        print(f"  WARNING: missing probes from raw: {missing_probes}")

    print(f"\nLoading canonical 901-cell ordering from {args.wide_emb}")
    canonical_cells = load_canonical_cell_order(args.wide_emb)
    n_cells = len(canonical_cells)
    print(f"  canonical: {n_cells} cells")

    available = set(df_raw.columns)
    matched = [c for c in canonical_cells if c in available]
    missing_cells = [c for c in canonical_cells if c not in available]
    print(f"  matched: {len(matched)}/{n_cells}")
    if missing_cells:
        print(f"  missing from raw ({len(missing_cells)}): {missing_cells[:10]}{'...' if len(missing_cells) > 10 else ''}")

    probe_order = [p for p in expected_probes if p in df_raw.index]
    n_probes = len(probe_order)
    beta = np.full((n_cells, n_probes), np.nan, dtype=np.float32)
    for col_i, probe in enumerate(probe_order):
        for row_i, cell in enumerate(canonical_cells):
            if cell in available:
                val = df_raw.at[probe, cell]
                if pd.notnull(val):
                    beta[row_i, col_i] = float(val)

    print(f"\nRaw aligned matrix: {beta.shape}, NaNs: {np.isnan(beta).sum()}")

    col_means = np.nanmean(beta, axis=0)
    for col_i, probe in enumerate(probe_order):
        nan_mask = np.isnan(beta[:, col_i])
        if nan_mask.any():
            print(f"  {probe}: filling {nan_mask.sum()} missing cells with channel mean β={col_means[col_i]:.3f}")
            beta[nan_mask, col_i] = col_means[col_i]

    zscored, means, stds = zscore(beta, axis=0)

    npy_out = os.path.join(args.out_dir, "pharmaco_cpgs.npy")
    np.save(npy_out, zscored.astype(np.float32))
    print(f"\nSaved {npy_out} shape {zscored.shape}")

    norm = {
        "probes": probe_order,
        "raw_mean": means.tolist(),
        "raw_std": stds.tolist(),
        "note": "z-score applied to raw β across canonical cells. Use these stats to apply same transform at inference on new samples.",
    }
    norm_path = os.path.join(args.out_dir, "normalization.json")
    with open(norm_path, "w") as f:
        json.dump(norm, f, indent=2)
    print(f"Saved {norm_path}")

    prov = []
    for probe_id, gene, rationale, cite in PROBE_PROVENANCE:
        prov.append({
            "probe_id": probe_id,
            "channel": "pharmaco_cpg",
            "gene": gene,
            "source": "GSE68379 raw 485k beta matrix (Matrix.processed.txt.gz)",
            "rationale": rationale,
            "literature_ref": cite,
            "in_output": probe_id in probe_order,
        })
    prov_path = os.path.join(args.out_dir, "feature_provenance_pharmaco_cpgs.csv")
    pd.DataFrame(prov).to_csv(prov_path, index=False)
    print(f"Saved {prov_path}")

    flag_rows = []
    for cell in canonical_cells:
        flag_rows.append({
            "cell_line": cell,
            "channel": "pharmaco_cpg",
            "missing": int(cell not in available),
        })
    flag_path = os.path.join(args.out_dir, "missing_flags_pharmaco_cpgs.csv")
    pd.DataFrame(flag_rows).to_csv(flag_path, index=False)
    print(f"Saved {flag_path}")

    order_path = os.path.join(args.out_dir, "cell_ordering.txt")
    if not os.path.exists(order_path):
        with open(order_path, "w") as f:
            for c in canonical_cells:
                f.write(c + "\n")
        print(f"Saved {order_path}")

    print("\n=== sanity checks ===")
    for col_i, probe in enumerate(probe_order):
        gene = next(g for p, g, _, _ in PROBE_PROVENANCE if p == probe)
        raw_col = beta[:, col_i]
        z_col = zscored[:, col_i]
        bimodal_hint = (np.sum(raw_col < 0.3) / n_cells, np.sum(raw_col > 0.7) / n_cells)
        print(f"  {probe} ({gene:7s}): raw β mean={np.mean(raw_col):.3f} std={np.std(raw_col):.3f}  "
              f"low(<0.3)={bimodal_hint[0]:.1%}  high(>0.7)={bimodal_hint[1]:.1%}  "
              f"z mean={np.mean(z_col):.3f} std={np.std(z_col):.3f}")
    print("\nDone.")


if __name__ == "__main__":
    main()

"""Integrate the three sparse bio channels into a single matrix.

Concatenates Tier 0 Subtasks A (driver mutations), B (pharmaco CpGs), and
C (drug-target expression) into a single (901, N) feature matrix with a
fixed column order: [mutations | cpgs | expression]. Writes channel
offsets for later slicing, aggregated provenance, and a README.

Usage:
    python scripts/build_sparse_bio_combined.py
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

OUT_DIR = "data/sparse_bio_channel"
CHANNELS = [
    ("mutations",  "driver_mutations.npy",  "feature_provenance_driver_mutations.csv"),
    ("cpgs",       "pharmaco_cpgs.npy",     "feature_provenance_pharmaco_cpgs.csv"),
    ("expression", "target_expression.npy", "feature_provenance_target_expression.csv"),
]


def load_provenance_rows(channel, csv_path):
    df = pd.read_csv(csv_path)
    if "in_output" in df.columns:
        df = df[df["in_output"] == True]
    df = df.copy()
    df["channel"] = channel
    return df


def main():
    arrays = []
    offsets = {}
    running = 0
    for channel, npy_name, _ in CHANNELS:
        npy_path = os.path.join(OUT_DIR, npy_name)
        arr = np.load(npy_path)
        print(f"  {channel}: {npy_path} shape {arr.shape}")
        n = arr.shape[1]
        offsets[channel] = [running, running + n]
        running += n
        arrays.append(arr.astype(np.float32))

    combined = np.concatenate(arrays, axis=1)
    combined_path = os.path.join(OUT_DIR, "combined_sparse.npy")
    np.save(combined_path, combined)
    print(f"\nSaved {combined_path} shape {combined.shape}")

    offsets_path = os.path.join(OUT_DIR, "channel_offsets.json")
    with open(offsets_path, "w") as f:
        json.dump(offsets, f, indent=2)
    print(f"Saved {offsets_path}")

    prov_frames = []
    for channel, _, csv_name in CHANNELS:
        csv_path = os.path.join(OUT_DIR, csv_name)
        if os.path.exists(csv_path):
            prov_frames.append(load_provenance_rows(channel, csv_path))
    prov_all = pd.concat(prov_frames, ignore_index=True)
    prov_path = os.path.join(OUT_DIR, "feature_provenance.csv")
    prov_all.to_csv(prov_path, index=False)
    print(f"Saved {prov_path}  ({len(prov_all)} feature rows across {prov_all['channel'].nunique()} channels)")

    readme = [
        "# sparse_bio_channel",
        "",
        "Curated sparse biological-prior features for Arch I sparse-bio-head augmentation.",
        "See `.claude/IMPROVEMENT_DEV_PLAN.md` for the full Tier 0 spec and `docs/Decision_Log.md` for the decision trail.",
        "",
        "## contents",
        "",
        f"- `combined_sparse.npy` — shape `{combined.shape}`, float32. Concatenation of the three channels in fixed order.",
        f"- `channel_offsets.json` — slice indices for each channel in `combined_sparse`.",
        "- `driver_mutations.npy` — Tier 0 Subtask A. Binary, 0 or 1. No normalization.",
        "- `pharmaco_cpgs.npy` — Tier 0 Subtask B. Z-scored raw β (normalization.json for mean/std).",
        "- `target_expression.npy` — Tier 0 Subtask C. Z-scored log-RMA expression.",
        "- `feature_provenance.csv` — merged row-wise per feature (channel, source, rationale, citation).",
        "- `missing_flags_*.csv` — per-cell, per-channel binary missingness indicator.",
        "- `normalization*.json` — raw mean/std per feature for cpg and expression channels (used for inference-time transform).",
        "- `cell_ordering.txt` — 901 cell_line IDs in row order. Must match the ordering in `data/training/wide_cell_embeddings_ic50.csv.gz`.",
        "",
        "## channel sizes",
        "",
    ]
    for channel, _, _ in CHANNELS:
        start, end = offsets[channel]
        readme.append(f"- `{channel}`: cols {start}..{end} ({end - start} features)")
    readme.extend([
        "",
        "## how to load in Arch I training",
        "",
        "```python",
        "import json, numpy as np",
        "combined = np.load('data/sparse_bio_channel/combined_sparse.npy')  # (901, N)",
        "offsets = json.load(open('data/sparse_bio_channel/channel_offsets.json'))",
        "mut = combined[:, slice(*offsets['mutations'])]",
        "cpg = combined[:, slice(*offsets['cpgs'])]",
        "expr = combined[:, slice(*offsets['expression'])]",
        "```",
        "",
        "## known caveats",
        "",
        "1. **Mutation panel is gene-level binary only.** Hotspot-specific columns (KRAS G12, BRAF V600E, EGFR L858R, IDH1 R132) are not included — the pre-built `mutation_matrix.csv.gz` is gene-level. If this channel shows signal in Tier 2 Step 3, rebuild from DepMap `OmicsSomaticMutations.csv` with `ProteinChange` parsing.",
        "2. **3 drivers missing from mutation channel** (IDH1, IDH2, VHL) — filtered out by `build_mutation_features.py`'s ≥5% frequency threshold because these are lineage-specific drivers.",
        "3. **Expression panel is a filtered-panel subset.** Only 69 of 281 requested genes survive the top-5000 variance filter in our expression matrix. TP53, BRAF, PIK3CA, BRCA1/2 are NOT included because their expression does not vary enough across cell lines (pan-expression). To get full coverage a re-extraction from raw GDSC RMA (~19k genes) is needed.",
        "4. **21 cells missing from DepMap mutation source** (filled with 0 = absence) — flagged in `missing_flags_driver_mutations.csv`.",
        "5. **All 901 cells present in methylation + expression sources.** No missingness for cpg and expression channels.",
        "",
        "## reproduce",
        "",
        "```bash",
        "python scripts/curate_driver_mutations.py",
        "python scripts/curate_pharmaco_cpgs.py",
        "python scripts/curate_target_expression.py",
        "python scripts/build_sparse_bio_combined.py",
        "```",
    ])
    readme_path = os.path.join(OUT_DIR, "README.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write("\n".join(readme) + "\n")
    print(f"Saved {readme_path}")

    print("\n=== summary ===")
    print(f"  combined_sparse.npy: {combined.shape}")
    for channel, _, _ in CHANNELS:
        start, end = offsets[channel]
        print(f"    {channel}: [{start}:{end}] ({end - start} features)")
    print(f"  total provenance rows: {len(prov_all)}")
    print("\nDone.")


if __name__ == "__main__":
    main()

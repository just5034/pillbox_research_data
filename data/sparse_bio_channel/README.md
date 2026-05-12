# sparse_bio_channel

Curated sparse biological-prior features for Arch I sparse-bio-head augmentation.
See `.claude/IMPROVEMENT_DEV_PLAN.md` for the full Tier 0 spec and `docs/Decision_Log.md` for the decision trail.

## contents

- `combined_sparse.npy` — shape `(901, 99)`, float32. Concatenation of the three channels in fixed order.
- `channel_offsets.json` — slice indices for each channel in `combined_sparse`.
- `driver_mutations.npy` — Tier 0 Subtask A. Binary, 0 or 1. No normalization.
- `pharmaco_cpgs.npy` — Tier 0 Subtask B. Z-scored raw β (normalization.json for mean/std).
- `target_expression.npy` — Tier 0 Subtask C. Z-scored log-RMA expression.
- `feature_provenance.csv` — merged row-wise per feature (channel, source, rationale, citation).
- `missing_flags_*.csv` — per-cell, per-channel binary missingness indicator.
- `normalization*.json` — raw mean/std per feature for cpg and expression channels (used for inference-time transform).
- `cell_ordering.txt` — 901 cell_line IDs in row order. Must match the ordering in `data/training/wide_cell_embeddings_ic50.csv.gz`.

## channel sizes

- `mutations`: cols 0..17 (17 features)
- `cpgs`: cols 17..30 (13 features)
- `expression`: cols 30..99 (69 features)

## how to load in Arch I training

```python
import json, numpy as np
combined = np.load('data/sparse_bio_channel/combined_sparse.npy')  # (901, N)
offsets = json.load(open('data/sparse_bio_channel/channel_offsets.json'))
mut = combined[:, slice(*offsets['mutations'])]
cpg = combined[:, slice(*offsets['cpgs'])]
expr = combined[:, slice(*offsets['expression'])]
```

## known caveats

1. **Mutation panel is gene-level binary only.** Hotspot-specific columns (KRAS G12, BRAF V600E, EGFR L858R, IDH1 R132) are not included — the pre-built `mutation_matrix.csv.gz` is gene-level. If this channel shows signal in Tier 2 Step 3, rebuild from DepMap `OmicsSomaticMutations.csv` with `ProteinChange` parsing.
2. **3 drivers missing from mutation channel** (IDH1, IDH2, VHL) — filtered out by `build_mutation_features.py`'s ≥5% frequency threshold because these are lineage-specific drivers.
3. **Expression panel is a filtered-panel subset.** Only 69 of 281 requested genes survive the top-5000 variance filter in our expression matrix. TP53, BRAF, PIK3CA, BRCA1/2 are NOT included because their expression does not vary enough across cell lines (pan-expression). To get full coverage a re-extraction from raw GDSC RMA (~19k genes) is needed.
4. **21 cells missing from DepMap mutation source** (filled with 0 = absence) — flagged in `missing_flags_driver_mutations.csv`.
5. **All 901 cells present in methylation + expression sources.** No missingness for cpg and expression channels.

## reproduce

```bash
python scripts/curate_driver_mutations.py
python scripts/curate_pharmaco_cpgs.py
python scripts/curate_target_expression.py
python scripts/build_sparse_bio_combined.py
```

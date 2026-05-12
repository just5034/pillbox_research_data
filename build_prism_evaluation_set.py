"""Build PRISM cross-dataset evaluation set.

Aligns PRISM Secondary Screen IC50 measurements to our 901 GDSC cells and 375
GDSC drugs (matched by COSMIC_ID for cells, drug name for drugs). Produces a
clean evaluation table for cross-dataset validation of Architecture I.

PRISM is the Broad Institute's independent drug screen — different lab,
different protocol, different concentrations than GDSC. A model trained on
GDSC IC50s and tested on PRISM IC50s is testing whether the learned drug
response patterns generalize beyond GDSC's specific measurement protocol.

Inputs:
    data/external/prism_secondary_dose_response.csv  (or /projects/bgfo/...)
    data/external/depmap_Model.csv
    data/training/wide_cell_embeddings_ic50.csv.gz   (our GDSC cells)
    data/training/drug_clamp_lookup.csv.gz           (our drug names)

Output:
    data/processed/prism_eval_pairs.csv.gz   — (cell_line, drug_name, prism_ic50)
    data/processed/prism_eval_summary.json   — coverage stats
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

EXT_DIR = "data/external"
TRAIN_DIR = "data/training"
PROC_DIR = "data/processed"


def normalize_drug_name(name: str) -> str:
    """Normalize drug names for matching across screens.

    Strips parenthetical content, removes common suffixes (-HCl, -HCL, etc),
    lowercases, removes whitespace and hyphens. Handles common name variants.
    """
    if not isinstance(name, str):
        return ""
    s = name.strip().lower()
    # Remove parenthetical content
    s = re.sub(r"\([^)]*\)", "", s)
    # Remove common salt forms
    for suffix in ["-hcl", " hcl", "-hydrochloride", " hydrochloride",
                   "-mesylate", " mesylate", "-tosylate", " tosylate",
                   "-citrate", " citrate", "-sulfate", " sulfate",
                   "-tartrate", " tartrate", "-acetate", " acetate",
                   "-fumarate", " fumarate", "-besylate", " besylate",
                   "-maleate", " maleate"]:
        if s.endswith(suffix):
            s = s[:-len(suffix)]
    # Remove special characters
    s = re.sub(r"[^a-z0-9]", "", s)
    return s


def load_prism(prism_path: str) -> pd.DataFrame:
    """Load PRISM secondary screen and identify the right columns."""
    log.info(f"Loading PRISM: {prism_path}")
    df = pd.read_csv(prism_path, low_memory=False)
    log.info(f"  Raw rows: {len(df):,}")
    log.info(f"  Columns: {list(df.columns[:15])}...")

    # Find cell ID, drug name, IC50 columns (PRISM column naming varies)
    cell_col = None
    for c in ["depmap_id", "DepMap_ID", "ccle_name", "cell_line_name", "broad_id_cell"]:
        if c in df.columns:
            cell_col = c
            break
    drug_col = None
    for c in ["name", "drug_name", "compound_name", "broad_id"]:
        if c in df.columns:
            drug_col = c
            break
    ic50_col = None
    for c in ["ic50", "IC50", "log_ic50", "log2_ic50", "log10_ic50", "ec50"]:
        if c in df.columns:
            ic50_col = c
            break

    log.info(f"  cell_col={cell_col}, drug_col={drug_col}, ic50_col={ic50_col}")

    if not (cell_col and drug_col and ic50_col):
        log.error(f"  Could not find required columns in PRISM file.")
        log.error(f"  Available columns: {list(df.columns)}")
        raise ValueError("PRISM column detection failed")

    # Drop QC failures if a quality column exists
    qc_cols = [c for c in df.columns if "passed" in c.lower() or "qc" in c.lower()]
    if qc_cols:
        for qc in qc_cols:
            if df[qc].dtype == bool:
                before = len(df)
                df = df[df[qc]]
                log.info(f"  After QC filter ({qc}): {len(df):,} (was {before:,})")
                break

    df = df[[cell_col, drug_col, ic50_col]].copy()
    df.columns = ["depmap_id", "drug_name", "prism_ic50"]
    df = df.dropna()

    # Convert IC50 from raw µM to ln(µM) to match GDSC scale.
    # PRISM secondary screen reports IC50 in raw micromolar.
    # GDSC stores IC50 as ln(IC50 µM). We must align.
    log.info(f"  PRISM IC50 stats (raw µM): median={df['prism_ic50'].median():.4f}, "
             f"min={df['prism_ic50'].min():.4f}, max={df['prism_ic50'].max():.4f}")

    # Filter out zero and negative IC50 before log (would produce -inf)
    n_nonpositive = (df["prism_ic50"] <= 0).sum()
    if n_nonpositive > 0:
        log.info(f"  Removing {n_nonpositive} pairs with IC50 <= 0")
        df = df[df["prism_ic50"] > 0].copy()

    # Convert to ln(µM) to match GDSC
    df["prism_ic50"] = np.log(df["prism_ic50"])
    log.info(f"  After ln transform: median={df['prism_ic50'].median():.4f}, "
             f"min={df['prism_ic50'].min():.4f}, max={df['prism_ic50'].max():.4f}")
    log.info(f"  (GDSC IC50 for reference: median ~2.4, range -10 to 12 in ln µM)")

    log.info(f"  Cleaned PRISM: {len(df):,} (cell, drug, IC50) triples")
    log.info(f"  Unique cells: {df['depmap_id'].nunique()}")
    log.info(f"  Unique drugs: {df['drug_name'].nunique()}")
    return df


def map_depmap_to_gdsc(model_path: str, gdsc_cells: list) -> dict:
    """Build DepMap_ID -> GDSC cell line name mapping via COSMIC_ID."""
    log.info(f"Loading DepMap Model: {model_path}")
    model_df = pd.read_csv(model_path, low_memory=False)

    # Find columns
    depmap_id_col = "ModelID" if "ModelID" in model_df.columns else "DepMap_ID"
    cosmic_col = None
    for c in ["COSMICID", "COSMIC_ID", "CosmicID", "cosmic_id"]:
        if c in model_df.columns:
            cosmic_col = c
            break
    name_col = None
    for c in ["StrippedCellLineName", "CellLineName", "stripped_cell_line_name", "cell_line_name"]:
        if c in model_df.columns:
            name_col = c
            break

    log.info(f"  depmap_id_col={depmap_id_col}, cosmic_col={cosmic_col}, name_col={name_col}")

    # Load our GDSC cells with COSMIC_IDs
    df_wide = pd.read_csv(
        os.path.join(TRAIN_DIR, "wide_cell_embeddings_ic50.csv.gz"),
        usecols=["cell_line", "cosmic_id"],
    )
    gdsc_cosmic_to_cell = dict(zip(
        df_wide["cosmic_id"].astype(int),
        df_wide["cell_line"].astype(str),
    ))

    # Build DepMap_ID -> GDSC cell name via COSMIC_ID
    depmap_to_gdsc = {}
    if cosmic_col:
        model_df_clean = model_df.dropna(subset=[cosmic_col]).copy()
        model_df_clean[cosmic_col] = model_df_clean[cosmic_col].astype(int)
        for _, row in model_df_clean.iterrows():
            cid = row[cosmic_col]
            if cid in gdsc_cosmic_to_cell:
                depmap_to_gdsc[row[depmap_id_col]] = gdsc_cosmic_to_cell[cid]

    # Fallback: name matching for unmapped cells
    if name_col:
        gdsc_name_set = {c.upper().replace("-", "").replace(" ", "") for c in df_wide["cell_line"]}
        gdsc_name_to_orig = {c.upper().replace("-", "").replace(" ", ""): c
                             for c in df_wide["cell_line"]}
        for _, row in model_df.iterrows():
            depmap_id = row[depmap_id_col]
            if depmap_id in depmap_to_gdsc:
                continue
            name_norm = str(row[name_col]).upper().replace("-", "").replace(" ", "")
            if name_norm in gdsc_name_set:
                depmap_to_gdsc[depmap_id] = gdsc_name_to_orig[name_norm]

    log.info(f"  DepMap → GDSC mapping: {len(depmap_to_gdsc)} cells")
    return depmap_to_gdsc


def map_drugs(prism_drugs: list, gdsc_drugs: list) -> dict:
    """Build PRISM drug name -> GDSC drug name mapping via name normalization."""
    gdsc_norm = {normalize_drug_name(d): d for d in gdsc_drugs}
    prism_to_gdsc = {}
    for pd_name in prism_drugs:
        norm = normalize_drug_name(pd_name)
        if norm in gdsc_norm:
            prism_to_gdsc[pd_name] = gdsc_norm[norm]
    log.info(f"  Drug mapping: {len(prism_to_gdsc)}/{len(prism_drugs)} PRISM drugs matched to GDSC")
    return prism_to_gdsc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prism", default=os.path.join(EXT_DIR, "prism_secondary_dose_response.csv"))
    parser.add_argument("--model", default=os.path.join(EXT_DIR, "depmap_Model.csv"))
    args = parser.parse_args()

    # Resolve to backup paths if missing in default location
    if not os.path.exists(args.model):
        alt = "/projects/bgfo/prism_data/external/depmap_Model.csv"
        if os.path.exists(alt):
            args.model = alt
            log.info(f"Using model from {alt}")

    if not os.path.exists(args.prism):
        log.error(f"PRISM file not found: {args.prism}")
        log.error("Run download_prism_data.py first.")
        return 1
    if not os.path.exists(args.model):
        log.error(f"DepMap Model not found: {args.model}")
        return 1

    log.info("=" * 60)
    log.info("Building PRISM Cross-Dataset Evaluation Set")
    log.info("=" * 60)

    # Load PRISM
    prism = load_prism(args.prism)

    # Load our GDSC drug list
    drug_lookup = pd.read_csv(os.path.join(TRAIN_DIR, "drug_clamp_lookup.csv.gz"))
    gdsc_drugs = drug_lookup["drug_name"].tolist()
    log.info(f"\nGDSC drugs (CLAMP coverage): {len(gdsc_drugs)}")

    # Load wide format cell list
    df_wide = pd.read_csv(
        os.path.join(TRAIN_DIR, "wide_cell_embeddings_ic50.csv.gz"),
        usecols=["cell_line"],
    )
    gdsc_cells = df_wide["cell_line"].tolist()
    log.info(f"GDSC cells: {len(gdsc_cells)}")

    # Map cells
    depmap_to_gdsc = map_depmap_to_gdsc(args.model, gdsc_cells)

    # Map drugs
    prism_drug_set = sorted(set(prism["drug_name"].astype(str)))
    prism_to_gdsc_drug = map_drugs(prism_drug_set, gdsc_drugs)

    # Filter PRISM to matched cells and drugs
    prism["gdsc_cell_line"] = prism["depmap_id"].map(depmap_to_gdsc)
    prism["gdsc_drug_name"] = prism["drug_name"].astype(str).map(prism_to_gdsc_drug)

    matched = prism.dropna(subset=["gdsc_cell_line", "gdsc_drug_name"]).copy()
    log.info(f"\nMatched PRISM rows: {len(matched):,}")
    log.info(f"  Unique matched cells: {matched['gdsc_cell_line'].nunique()}")
    log.info(f"  Unique matched drugs: {matched['gdsc_drug_name'].nunique()}")

    # Filter out inf/nan IC50 values (drugs that never reached IC50 get inf)
    before_inf = len(matched)
    matched = matched[np.isfinite(matched["prism_ic50"])].copy()
    log.info(f"  After inf/nan filter: {len(matched):,} (removed {before_inf - len(matched)})")

    # Average duplicate (cell, drug) pairs in PRISM (multiple replicates)
    eval_set = matched.groupby(["gdsc_cell_line", "gdsc_drug_name"], as_index=False).agg(
        prism_ic50=("prism_ic50", "mean"),
        n_replicates=("prism_ic50", "count"),
    )
    eval_set.columns = ["cell_line", "drug_name", "prism_ic50", "n_replicates"]

    log.info(f"\nFinal evaluation pairs: {len(eval_set):,}")
    log.info(f"  Unique cells: {eval_set['cell_line'].nunique()}")
    log.info(f"  Unique drugs: {eval_set['drug_name'].nunique()}")

    # Save
    os.makedirs(PROC_DIR, exist_ok=True)
    out_path = os.path.join(PROC_DIR, "prism_eval_pairs.csv.gz")
    eval_set.to_csv(out_path, index=False, compression="gzip")
    log.info(f"\nSaved: {out_path}")

    summary = {
        "n_pairs": int(len(eval_set)),
        "n_cells": int(eval_set["cell_line"].nunique()),
        "n_drugs": int(eval_set["drug_name"].nunique()),
        "depmap_cells_mapped": int(len(depmap_to_gdsc)),
        "drugs_mapped": int(len(prism_to_gdsc_drug)),
        "prism_ic50_mean": round(float(eval_set["prism_ic50"].mean()), 4),
        "prism_ic50_std": round(float(eval_set["prism_ic50"].std()), 4),
        "mean_replicates": round(float(eval_set["n_replicates"].mean()), 2),
    }
    summary_path = os.path.join(PROC_DIR, "prism_eval_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    log.info(f"Saved: {summary_path}")
    log.info(f"\nSummary: {summary}")

    return 0


if __name__ == "__main__":
    exit(main())

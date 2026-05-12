"""Audit every preprocessing fit() in the codebase against Asiaee 2026 leakage modes.

Reports each fit/fit_transform call with file:line, the surrounding code,
and a tentative classification:
    CLEAN     - the fit is on training data only (per-fold)
    LEAKY-M2  - the fit is on full data before any train/test split
    INFO      - external pretraining or visualization-only (not training-time)

Usage:
    python scripts/audit_fit_calls.py
    python scripts/audit_fit_calls.py --ignore-archive

Output: prints a table to stdout, also writes results/leakage_audit.json.

Background:
    Asiaee et al. 2026 (bioRxiv 10.1101/2026.02.05.704016 v2) define six
    leakage modes; M2 ("Pre-CV Normalization") covers
    scaling/PCA/variance-filter/feature-selection fit on full data before
    train/test split. After this audit we should be able to claim Asiaee-
    M2-clean execution and cite the specific files/lines verifying it.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

# Files / dirs we expect to be excluded
SKIP_DIRS = {"archive", "notebooks", "__pycache__", ".git"}

# Regex patterns for relevant calls
PATTERNS = [
    (re.compile(r"\bStandardScaler\("), "StandardScaler"),
    (re.compile(r"\bRobustScaler\("), "RobustScaler"),
    (re.compile(r"\bMinMaxScaler\("), "MinMaxScaler"),
    (re.compile(r"\bVarianceThreshold\("), "VarianceThreshold"),
    (re.compile(r"\bPCA\("), "PCA"),
    (re.compile(r"\bTruncatedSVD\("), "TruncatedSVD"),
    (re.compile(r"\bSelectKBest\("), "SelectKBest"),
    (re.compile(r"\bf_regression\b"), "f_regression"),
    (re.compile(r"\bNearestNeighbors\("), "NearestNeighbors"),
    (re.compile(r"\.fit_transform\("), "fit_transform"),
    # plain .fit( only when on a clear estimator on the same line
    (re.compile(r"\b(scaler|pca|svd|nn_model|le|mlb|model|clf)\.fit\("), "fit"),
]

# Manual classifications keyed by (filename, approximate line range)
# Updated by hand from inspection of the codebase. INFO entries are pretraining,
# t-SNE for visualization, supervised model fits (which are fold-aware), etc.
MANUAL_CLASSIFICATION = {
    # ----- TRAINING-TIME, PER-FOLD CLEAN -----
    ("run_xgb_hard_splits.py", 113): ("CLEAN", "RobustScaler fit on X_tr only (train slice), then transform val/test"),
    ("run_xgb_hard_splits.py", 123): ("CLEAN", "HistGradientBoostingRegressor fit on (X_tr, y_tr) — supervised model on train"),
    ("run_xgb_mutation_ablation.py", 54): ("CLEAN", "RobustScaler fit on X_tr only"),
    ("run_xgb_mutation_ablation.py", 62): ("CLEAN", "HistGradientBoostingRegressor fit on train"),
    ("run_transcdr_benchmark.py", 154): ("CLEAN", "RobustScaler fit on cell_emb[tr] only"),
    ("probe_cpgpt_representations.py", 82): ("CLEAN", "Per-fold StandardScaler on X[tr] inside StratifiedKFold"),
    ("probe_cpgpt_representations.py", 86): ("CLEAN", "Per-fold supervised classifier fit on X[tr]"),
    ("probe_cpgpt_representations.py", 115): ("CLEAN", "Per-fold StandardScaler on X[tr]"),
    ("probe_cpgpt_representations.py", 119): ("CLEAN", "Per-fold supervised classifier fit on X[tr]"),
    ("run_hard_splits.py", 307): ("CLEAN", "Trainer.fit (supervised model on train_loader, val_loader)"),
    ("train_gnn.py", 1040): ("CLEAN", "Trainer.fit (supervised model on train_loader, val_loader)"),
    # ----- TRAINING-TIME, GLOBAL FIT --> LEAKY-M2 -----
    ("scripts/encode_gene_expr.py", 173): ("LEAKY-M2", "StandardScaler.fit_transform on full expression matrix (all 987 cells)"),
    ("scripts/encode_gene_expr.py", 177): ("LEAKY-M2", "PCA.fit_transform on full standardized expression matrix"),
    ("scripts/encode_gene_expr.py", 363): ("LEAKY-M2", "StandardScaler.fit_transform on full expression matrix (RMT eigenvalue analysis path)"),
    ("scripts/encode_gene_expr.py", 366): ("LEAKY-M2", "PCA.fit on full standardized expression matrix (RMT)"),
    ("run_hard_splits.py", 113): ("LEAKY-M2", "NearestNeighbors.fit on expr_by_wide (all 987 cells) for sim_aug — test cells in the kNN graph"),
    ("train_gnn.py", 200): ("LEAKY-M2", "NearestNeighbors.fit on expr_by_wide (all 987 cells) for sim_aug — test cells in the kNN graph"),
    ("scripts/dump_arch_i_predictions.py", 92): ("LEAKY-M2", "NearestNeighbors.fit on full expr — only used for inference re-loading, but matches the trained-time graph (which was leaky)"),
    # ----- INFO / NON-TRAINING -----
    ("probe_cpgpt_representations.py", 61): ("INFO", "LabelEncoder.fit_transform on tissue/histology labels — supervised probe target encoding"),
    ("scripts/encode_drugs.py", 553): ("INFO", "TSNE.fit_transform — visualization only"),
    ("scripts/encode_drugs_clamp.py", 249): ("INFO", "TSNE.fit_transform — visualization only"),
    ("scripts/encode_drugs_clamp.py", 277): ("INFO", "PCA.fit_transform on ECFP for 2-D viz only"),
    ("scripts/encode_drugs_clamp.py", 285): ("INFO", "PCA.fit_transform on CLAMP for 2-D viz only"),
    ("scripts/encode_methylation_cpgpt.py", 376): ("INFO", "PCA.fit_transform for 2-D embedding visualization only"),
    ("src/visualization/plot_gse270494.py", 311): ("INFO", "StandardScaler for visualization only"),
}


def scan(repo_root: Path, ignore_archive: bool = True) -> list[dict]:
    findings = []
    for py_file in repo_root.rglob("*.py"):
        rel = py_file.relative_to(repo_root)
        # skip excluded dirs
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if ignore_archive and "archive" in rel.parts:
            continue
        try:
            text = py_file.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for line_no, line in enumerate(text.splitlines(), start=1):
            for pat, name in PATTERNS:
                if pat.search(line):
                    rel_str = str(rel).replace("\\", "/")
                    cls, note = MANUAL_CLASSIFICATION.get((rel_str, line_no), ("UNCLASSIFIED", ""))
                    findings.append({
                        "file": rel_str,
                        "line": line_no,
                        "match": name,
                        "code": line.strip(),
                        "classification": cls,
                        "note": note,
                    })
                    break  # one classification per line
    return findings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ignore-archive", action="store_true", default=True)
    ap.add_argument("--out", default="results/leakage_audit.json")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    findings = scan(repo_root, ignore_archive=args.ignore_archive)

    # Summary
    counts = {}
    for f in findings:
        counts[f["classification"]] = counts.get(f["classification"], 0) + 1

    print("=" * 78)
    print("Pillbox preprocessing audit — Asiaee 2026 M2 leakage screen")
    print("=" * 78)
    print()
    for cls in ("LEAKY-M2", "UNCLASSIFIED", "CLEAN", "INFO"):
        rows = [f for f in findings if f["classification"] == cls]
        if not rows:
            continue
        print(f"\n[{cls}]  ({len(rows)} entries)")
        print("-" * 78)
        for f in rows:
            print(f"  {f['file']}:{f['line']}  ({f['match']})")
            print(f"      {f['code'][:120]}")
            if f["note"]:
                print(f"      -> {f['note']}")

    print()
    print("=" * 78)
    print("Summary")
    print("=" * 78)
    for cls, n in sorted(counts.items()):
        print(f"  {cls}: {n}")
    leaks = [f for f in findings if f["classification"] == "LEAKY-M2"]
    unclassified = [f for f in findings if f["classification"] == "UNCLASSIFIED"]
    print()
    if leaks:
        print(f"BLOCKING: {len(leaks)} M2 leaks detected. Required action:")
        print("  - Move expression PCA fit inside training loop (per-fold)")
        print("  - Move sim_aug NearestNeighbors fit to train-cell-only kNN graph")
        print("  - Re-run multi-seed x hard-split x random_5fold and report delta R^2")
    if unclassified:
        print(f"REVIEW: {len(unclassified)} unclassified preprocessing calls. Inspect each.")
    if not leaks and not unclassified:
        print("CLEAN: No M2 leakage detected.")

    # JSON output
    out_path = repo_root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"counts": counts, "findings": findings}, f, indent=2)
    print(f"\nWrote audit JSON: {out_path}")


if __name__ == "__main__":
    main()

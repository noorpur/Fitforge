from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from tabulate import tabulate

from .utils import load_config


def report(config_path: str) -> None:
    cfg = load_config(config_path)
    metrics = pd.read_csv(cfg["paths"]["metrics_path"])
    fold = pd.read_csv(cfg["paths"]["fold_metrics_path"])
    ranked_path = Path(cfg["paths"]["ranked_candidates_path"])
    ranked_preview = pd.read_csv(ranked_path).head(10) if ranked_path.exists() else pd.DataFrame()
    m = metrics.iloc[0].to_dict()

    md = []
    md.append("# Analysis Report: FitForge-Full Protein Fitness Modeling\n")
    md.append("## Executive summary\n")
    md.append(
        "I built a reproducible full-training pipeline for protein fitness landscape modeling using public ProteinGym-style deep mutational scanning data. "
        "The workflow downloads real benchmark data, builds mutation/sequence features, tunes multiple model families with Optuna, evaluates repeated holdout splits, trains an uncertainty-aware deployment committee, and ranks candidate variants with an upper-confidence-bound acquisition function.\n"
    )
    md.append("## Dataset and validation design\n")
    md.append(f"- Feature rows used: {int(m.get('n_rows', 0)):,}\n")
    md.append(f"- Number of assays used: {int(m.get('n_assays', 0))}\n")
    md.append(f"- Repeated evaluation splits: {int(m.get('n_repeats', 0))}\n")
    md.append(f"- Hyperparameter trials per split: {int(m.get('n_trials', 0))}\n")
    md.append("- Target: normalized experimental protein fitness score where higher is better.\n")
    md.append("- Primary metrics: Spearman/Pearson correlation, MAE/RMSE, high-fitness AUROC/AUPRC, and top-10% enrichment.\n")
    md.append("\n## Aggregate held-out performance\n")
    display_cols = [c for c in ["spearman", "pearson", "mae", "rmse", "auroc_high_fitness", "auprc_high_fitness", "top10_enrichment_high_fitness", "n_rows", "n_assays"] if c in metrics.columns]
    md.append(tabulate(metrics[display_cols], headers="keys", tablefmt="github", showindex=False, floatfmt=".3f"))
    md.append("\n\n## Repeat-level robustness\n")
    fold_cols = [c for c in ["repeat", "spearman", "pearson", "mae", "rmse", "auroc_high_fitness", "auprc_high_fitness", "top10_enrichment_high_fitness", "best_model", "best_validation_spearman"] if c in fold.columns]
    md.append(tabulate(fold[fold_cols], headers="keys", tablefmt="github", showindex=False, floatfmt=".3f"))
    md.append("\n\n## Candidate active-learning output\n")
    if not ranked_preview.empty:
        keep = [c for c in ["assay_id", "mutant", "predicted_fitness_mean", "prediction_uncertainty", "ucb_acquisition", "recommended_priority"] if c in ranked_preview.columns]
        md.append(tabulate(ranked_preview[keep], headers="keys", tablefmt="github", showindex=False, floatfmt=".3f"))
    else:
        md.append("Candidate ranking has not been generated yet.\n")
    md.append("\n\n## Interpretation\n")
    md.append(
        "This project should be evaluated as a variant-prioritization and experimental-design pipeline, not as an autonomous therapeutic design system. "
        "The uncertainty estimates are used to balance exploitation of high predicted fitness with exploration of less certain variants. "
        "In a wet-lab workflow, shortlisted variants should still pass orthogonal structure checks, manufacturability filters, safety screens, and experimental assays.\n"
    )
    md.append("\n## Reproducibility\n")
    md.append("The complete run is scripted in `scripts/run_full_pipeline.sh`. Environment metadata is saved to `results/environment_manifest.json`. Raw benchmark data are downloaded from public sources and ignored by git.\n")

    out = Path(cfg["paths"]["report_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md), encoding="utf-8")
    print(f"[report] Wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    report(args.config)


if __name__ == "__main__":
    main()

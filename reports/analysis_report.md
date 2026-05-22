# Analysis Report: FitForge-Full Protein Fitness Modeling

## Executive summary

I built a reproducible full-training pipeline for protein fitness landscape modeling using public ProteinGym-style deep mutational scanning data. The workflow downloads real benchmark data, builds mutation/sequence features, tunes multiple model families with Optuna, evaluates repeated holdout splits, trains an uncertainty-aware deployment committee, and ranks candidate variants with an upper-confidence-bound acquisition function.

## Dataset and validation design

- Feature rows used: 45,000

- Number of assays used: 3

- Repeated evaluation splits: 5

- Hyperparameter trials per split: 150

- Target: normalized experimental protein fitness score where higher is better.

- Primary metrics: Spearman/Pearson correlation, MAE/RMSE, high-fitness AUROC/AUPRC, and top-10% enrichment.


## Aggregate held-out performance

|   spearman |   pearson |   mae |   rmse |   auroc_high_fitness |   auprc_high_fitness |   top10_enrichment_high_fitness |    n_rows |
|------------|-----------|-------|--------|----------------------|----------------------|---------------------------------|-----------|
|      0.860 |     0.918 | 0.373 |  0.681 |                0.878 |                0.672 |                           3.766 | 45000.000 |


## Repeat-level robustness

|   repeat |   spearman |   pearson |   mae |   rmse |   auroc_high_fitness |   auprc_high_fitness |   top10_enrichment_high_fitness | best_model    |
|----------|------------|-----------|-------|--------|----------------------|----------------------|---------------------------------|---------------|
|        1 |      0.858 |     0.912 | 0.383 |  0.703 |                0.881 |                0.691 |                           3.844 | random_forest |
|        2 |      0.855 |     0.916 | 0.375 |  0.689 |                0.872 |                0.659 |                           3.683 | random_forest |
|        3 |      0.866 |     0.922 | 0.359 |  0.654 |                0.885 |                0.676 |                           3.828 | random_forest |
|        4 |      0.865 |     0.917 | 0.383 |  0.693 |                0.881 |                0.672 |                           3.706 | random_forest |
|        5 |      0.857 |     0.924 | 0.364 |  0.667 |                0.873 |                0.663 |                           3.767 | random_forest |


## Candidate active-learning output

| assay_id        | mutant   |   predicted_fitness_mean |   prediction_uncertainty |   ucb_acquisition |   recommended_priority |
|-----------------|----------|--------------------------|--------------------------|-------------------|------------------------|
| candidate_assay | K71R     |                    0.121 |                    0.059 |             0.165 |                      1 |
| candidate_assay | A23V     |                    0.080 |                    0.071 |             0.134 |                      2 |
| candidate_assay | D45N     |                    0.009 |                    0.076 |             0.067 |                      3 |
| candidate_assay | G12P     |                   -0.481 |                    0.280 |            -0.272 |                      4 |


## Interpretation

This project should be evaluated as a variant-prioritization and experimental-design pipeline, not as an autonomous therapeutic design system. The uncertainty estimates are used to balance exploitation of high predicted fitness with exploration of less certain variants. In a wet-lab workflow, shortlisted variants should still pass orthogonal structure checks, manufacturability filters, safety screens, and experimental assays.


## Reproducibility

The complete run is scripted in `scripts/run_full_pipeline.sh`. Environment metadata is saved to `results/environment_manifest.json`. Raw benchmark data are downloaded from public sources and ignored by git.

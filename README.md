# FitForge-Full

Full-scale reproducible protein fitness modeling with hyperparameter tuning, uncertainty-aware active learning, and ProteinGym data ingestion.

## Dataset and reproducibility

See [`DATASET.md`](DATASET.md) for the exact ProteinGym data source, assay selection, feature-table size, generated artifacts, and commands needed to reproduce the full 45,000-row benchmark run.

## What this repository does

FitForge-Full is designed as a proper research repository, not just a smoke-test demo. It downloads real public ProteinGym deep mutational scanning data, builds mutation and sequence features, tunes multiple model families with Optuna, evaluates repeated held-out splits, trains a seed-diverse deployment committee, and ranks new candidate variants using uncertainty-aware acquisition.

The project is clinically and translationally motivated because protein engineering decisions often involve expensive experimental validation. The model is intended to reduce the candidate search space before wet-lab assays. It is not a clinical diagnostic system and does not claim autonomous therapeutic design.

## Real dataset path

The main workflow uses ProteinGym DMS substitution data from the public AWS Open Data bucket. Raw benchmark data are downloaded locally and ignored by git.

The default pipeline uses a laptop-friendly subset of one or more large assays. You can increase the number of assays, rows per assay, trials, and repeats in `configs/default.yaml`.

## Repository structure

```text
fitforge_full/
├── configs/default.yaml
├── data/
│   ├── raw/          # downloaded ProteinGym data, ignored by git
│   └── processed/    # generated features, ignored by git
├── examples/candidate_variants.csv
├── models/           # trained committee artifact
├── reports/          # generated analysis report
├── results/          # metrics, predictions, ranked candidates
├── scripts/
├── src/fitforge_full/
└── tests/
```

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

## Laptop benchmark

This still downloads real ProteinGym data, but uses fewer tuning trials and repeats.

```bash
bash scripts/run_laptop_benchmark.sh
```

## Full benchmark

```bash
bash scripts/run_full_pipeline.sh configs/default.yaml 80 3
```

The arguments mean:

```text
80 = Optuna trials per evaluation split
3  = repeated held-out evaluation splits
```

For a heavier run, increase them:

```bash
bash scripts/run_full_pipeline.sh configs/default.yaml 150 5
```

## Individual commands

Download ProteinGym DMS substitutions:

```bash
python -m fitforge_full.data download --config configs/default.yaml
```

Inspect columns:

```bash
python -m fitforge_full.data inspect --config configs/default.yaml
```

Summarize available assays:

```bash
python -m fitforge_full.data summarize-assays --config configs/default.yaml
```

Build features:

```bash
python -m fitforge_full.features --config configs/default.yaml
```

Train with tuning:

```bash
python -m fitforge_full.train --config configs/default.yaml --n-trials 80 --n-repeats 3
```

Rank candidates:

```bash
python -m fitforge_full.active_learning \
  --config configs/default.yaml \
  --input examples/candidate_variants.csv \
  --output results/ranked_candidates.csv
```

Generate report:

```bash
python -m fitforge_full.report --config configs/default.yaml
```

## Methods

### Features

The pipeline computes:

- mutation count and position statistics
- amino-acid mass, charge, hydrophobicity deltas
- proline/glycine/aromatic mutation indicators
- sequence composition features
- assay identifiers as categorical features

### Model tuning

Optuna searches over:

- histogram gradient boosting
- random forest
- extra trees
- elastic net

The selected model is evaluated on repeated held-out splits. A separate deployment committee is refit on all selected data for candidate ranking.

### Uncertainty-aware active learning

Candidate variants are ranked by:

```text
UCB acquisition = mean predicted fitness + beta × committee uncertainty
```

This balances exploitation of high predicted fitness with exploration of variants where the committee disagrees.

## Outputs

After a full run:

```text
results/metrics.csv
results/fold_metrics.csv
results/holdout_predictions.csv
results/ranked_candidates.csv
results/environment_manifest.json
models/fitness_committee.joblib
reports/analysis_report.md
```

## Reproducibility

- All key parameters live in `configs/default.yaml`.
- Raw public data are regenerated via script and ignored by git.
- Model tuning is seeded.
- Evaluation uses repeated held-out splits.
- Environment metadata is written to `results/environment_manifest.json`.

## Limitations

- Classical feature models are used by default for MacBook-friendly reproducibility.
- Optional ESM/protein language model integration is scaffolded as an extension path, but not required for the default full run.
- Candidate rankings are prioritization recommendations, not experimentally validated therapeutic claims.
- Wet-lab validation, structure checks, manufacturability assessment, and safety screening remain essential.

## License

MIT License.

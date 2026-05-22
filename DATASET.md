# Dataset and Reproducibility Notes

## Dataset source

This project uses the public ProteinGym deep mutational scanning benchmark data.

The pipeline downloads the ProteinGym DMS substitutions parquet file from the public AWS Open Data mirror:

https://proteingym.s3.us-east-2.amazonaws.com/DMS_substitutions.parquet

The downloaded raw file is stored locally as:

data/raw/DMS_substitutions.parquet

This raw file is intentionally ignored by Git because it is a generated benchmark artifact, not source code.

## Raw dataset size observed in this run

In the completed local run, the downloaded ProteinGym substitutions file was approximately 88 MB.

The generated feature table was approximately 3.2 MB.

The trained deployment model was approximately 7.8 GB.

The model artifact is not committed to GitHub because it is too large for a normal Git repository.

## Assays used

The full run used 3 ProteinGym assays selected by the pipeline configuration and sampling logic:

- SPG1_STRSG_Olson_2014
- HIS7_YEAST_Pokusaeva_2019
- PHOT_CHLRE_Chen_2023

## Feature rows used

The final benchmark used:

- 45,000 feature rows
- 36 numeric model features
- 3 assays

The generated feature table is:

data/processed/proteingym_features.parquet

This processed feature table is ignored by Git because it is reproducible from the raw ProteinGym download and the project code.

## Target

The target variable is the processed experimental fitness score from ProteinGym:

DMS_score

The modeling task is to predict protein variant fitness and prioritize candidate variants for follow-up experimental testing.

## Validation design

The final reported run used:

- 5 repeated held-out evaluation splits
- 150 Optuna hyperparameter trials per repeat
- 36,000 training rows per repeat
- 9,000 held-out test rows per repeat

The reported aggregate performance is saved in:

results/metrics.csv

Repeat-level results are saved in:

results/fold_metrics.csv

Candidate prioritization output is saved in:

results/ranked_candidates.csv

## Reproducing the dataset and results

From a fresh clone, run:

    python3 -m venv .venv
    source .venv/bin/activate

    python -m pip install --upgrade pip
    pip install -e ".[dev]"

    python3 -m fitforge_full.data --config configs/default.yaml
    python3 -m fitforge_full.features --config configs/default.yaml
    python3 -m fitforge_full.train --config configs/default.yaml --n-trials 150 --n-repeats 5
    python3 -m fitforge_full.active_learning --config configs/default.yaml --input examples/candidate_variants.csv
    python3 -m fitforge_full.report --config configs/default.yaml

Or run the scripted pipeline:

    bash scripts/run_full_pipeline.sh configs/default.yaml 150 5

## Files intentionally not committed

The following files are generated locally and should not be pushed to GitHub:

- models/fitness_committee.joblib
- data/raw/DMS_substitutions.parquet
- data/processed/proteingym_features.parquet
- data/processed/*.csv
- .venv/
- __pycache__/

This keeps the repository lightweight while preserving full reproducibility.

#!/usr/bin/env bash
set -euo pipefail

CONFIG=${1:-configs/default.yaml}
TRIALS=${2:-80}
REPEATS=${3:-3}

python -m fitforge_full.data download --config "$CONFIG"
python -m fitforge_full.data summarize-assays --config "$CONFIG"
python -m fitforge_full.features --config "$CONFIG"
python -m fitforge_full.train --config "$CONFIG" --n-trials "$TRIALS" --n-repeats "$REPEATS"
python -m fitforge_full.active_learning --config "$CONFIG" --input examples/candidate_variants.csv --output results/ranked_candidates.csv
python -m fitforge_full.report --config "$CONFIG"

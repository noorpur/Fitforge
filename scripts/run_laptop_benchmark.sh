#!/usr/bin/env bash
set -euo pipefail

# A more MacBook-friendly run: still downloads real ProteinGym data, but uses fewer trials.
bash scripts/run_full_pipeline.sh configs/default.yaml 30 2

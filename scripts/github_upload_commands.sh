#!/usr/bin/env bash
set -euo pipefail

REMOTE=${1:-https://github.com/noorpur/fitforge-full.git}

git init
git add README.md pyproject.toml Makefile LICENSE .gitignore configs scripts src tests examples reports results models data/raw/.gitkeep data/processed/.gitkeep
git commit -m "Add full ProteinGym fitness modeling pipeline"
git branch -M main
git remote add origin "$REMOTE" || git remote set-url origin "$REMOTE"
git push -u origin main

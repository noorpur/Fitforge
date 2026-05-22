from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .features import mutation_features, sequence_features
from .utils import load_config


def candidate_feature_table(candidates: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in candidates.iterrows():
        feats = {
            "assay_id": str(row.get("assay_id", "candidate_assay")),
            "mutant": str(row.get("mutant", row.get("mutation", ""))),
            "sequence": str(row.get("sequence", row.get("mutated_sequence", ""))),
            "wildtype_sequence": str(row.get("wildtype_sequence", "")),
        }
        feats.update(mutation_features(feats["mutant"]))
        feats.update(sequence_features(feats["sequence"]))
        rows.append(feats)
    return pd.DataFrame(rows)


def rank_candidates(config_path: str, input_path: str, output_path: str | None = None) -> None:
    cfg = load_config(config_path)
    model_obj = joblib.load(cfg["paths"]["model_path"])
    committee = model_obj.get("committee", model_obj.get("models"))
    feature_columns = model_obj.get("feature_columns", model_obj.get("feature_cols"))
    beta = float(cfg["training"].get("acquisition_beta", 0.75))

    candidates = pd.read_csv(input_path)
    X = candidate_feature_table(candidates)
    for col in feature_columns:
        if col not in X.columns:
            X[col] = 0.0
    X = X[feature_columns]
    preds = np.vstack([m.predict(X) for m in committee])
    candidates["predicted_fitness_mean"] = preds.mean(axis=0)
    candidates["prediction_uncertainty"] = preds.std(axis=0)
    candidates["ucb_acquisition"] = candidates["predicted_fitness_mean"] + beta * candidates["prediction_uncertainty"]
    candidates["recommended_priority"] = candidates["ucb_acquisition"].rank(ascending=False, method="first").astype(int)
    candidates = candidates.sort_values("ucb_acquisition", ascending=False)
    out = Path(output_path or cfg["paths"]["ranked_candidates_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(out, index=False)
    print(f"[active-learning] Wrote ranked candidates to {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    rank_candidates(args.config, args.input, args.output)


if __name__ == "__main__":
    main()

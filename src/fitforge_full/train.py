"""Train tuned uncertainty-aware protein fitness models on ProteinGym features."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.metrics import average_precision_score, mean_absolute_error, mean_squared_error, roc_auc_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .utils import load_config


IDENTIFIER_COLS = {
    "fitness",
    "variant_id",
    "assay_id",
    "mutant",
    "mutation",
    "sequence",
    "mutated_sequence",
    "wildtype_sequence",
    "target_seq",
    "target_sequence",
}


def make_model_matrix(df: pd.DataFrame):
    """Return numeric-only model matrix and target.

    ProteinGym tables include identifier columns that look useful for debugging
    but must not enter the numeric imputer/model.
    """
    if "fitness" not in df.columns:
        raise ValueError(f"Expected a fitness column. Available columns: {list(df.columns)}")

    y = pd.to_numeric(df["fitness"], errors="coerce")
    feature_cols = [c for c in df.columns if c not in IDENTIFIER_COLS]

    X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    keep = y.notna()

    X = X.loc[keep].reset_index(drop=True)
    y = y.loc[keep].to_numpy(dtype=float)

    # Drop columns that are entirely missing after coercion.
    nonempty_cols = [c for c in X.columns if not X[c].isna().all()]
    X = X[nonempty_cols]

    return X, y, nonempty_cols


def build_model(params: dict, seed: int):
    model_name = params.get("model", "extra_trees")

    if model_name == "elastic_net":
        model = ElasticNet(
            alpha=float(params.get("en_alpha", 0.01)),
            l1_ratio=float(params.get("en_l1", 0.5)),
            max_iter=20000,
            random_state=seed,
        )
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", model),
        ])

    if model_name == "random_forest":
        model = RandomForestRegressor(
            n_estimators=int(params.get("n_estimators", 400)),
            max_depth=params.get("max_depth", None),
            min_samples_leaf=int(params.get("min_samples_leaf", 2)),
            max_features=params.get("max_features", "sqrt"),
            n_jobs=-1,
            random_state=seed,
        )
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", model),
        ])

    if model_name == "hist_gradient_boosting":
        model = HistGradientBoostingRegressor(
            learning_rate=float(params.get("learning_rate", 0.05)),
            max_leaf_nodes=int(params.get("max_leaf_nodes", 31)),
            min_samples_leaf=int(params.get("min_samples_leaf", 20)),
            l2_regularization=float(params.get("l2_regularization", 0.0)),
            random_state=seed,
        )
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", model),
        ])

    model = ExtraTreesRegressor(
        n_estimators=int(params.get("n_estimators", 500)),
        max_depth=params.get("max_depth", None),
        min_samples_leaf=int(params.get("min_samples_leaf", 2)),
        max_features=params.get("max_features", "sqrt"),
        n_jobs=-1,
        random_state=seed,
    )
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", model),
    ])


def suggest_params(trial: optuna.Trial):
    model = trial.suggest_categorical(
        "model",
        ["extra_trees", "random_forest", "hist_gradient_boosting", "elastic_net"],
    )

    if model == "elastic_net":
        return {
            "model": model,
            "en_alpha": trial.suggest_float("en_alpha", 1e-4, 1.0, log=True),
            "en_l1": trial.suggest_float("en_l1", 0.05, 0.95),
        }

    if model in {"extra_trees", "random_forest"}:
        return {
            "model": model,
            "n_estimators": trial.suggest_int("n_estimators", 200, 700, step=100),
            "max_depth": trial.suggest_categorical("max_depth", [None, 8, 12, 18, 24]),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 8),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5, 0.8]),
        }

    return {
        "model": model,
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
        "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 15, 63),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 80),
        "l2_regularization": trial.suggest_float("l2_regularization", 1e-6, 1.0, log=True),
    }


def safe_spearman(y_true, y_pred):
    try:
        value = spearmanr(y_true, y_pred).correlation
        return 0.0 if np.isnan(value) else float(value)
    except Exception:
        return 0.0


def objective_factory(X, y, seed: int):
    def objective(trial: optuna.Trial):
        params = suggest_params(trial)
        kf = KFold(n_splits=3, shuffle=True, random_state=seed)

        scores = []
        for tr_idx, val_idx in kf.split(X):
            model = build_model(params, seed + trial.number)
            model.fit(X.iloc[tr_idx], y[tr_idx])
            pred = model.predict(X.iloc[val_idx])
            scores.append(safe_spearman(y[val_idx], pred))

        return float(np.mean(scores))

    return objective


def compute_metrics(y_true, pred):
    rmse = mean_squared_error(y_true, pred) ** 0.5
    mae = mean_absolute_error(y_true, pred)
    spearman = safe_spearman(y_true, pred)

    try:
        pearson = pearsonr(y_true, pred).statistic
    except Exception:
        pearson = np.nan

    threshold = np.quantile(y_true, 0.8)
    binary = (y_true >= threshold).astype(int)

    try:
        auroc = roc_auc_score(binary, pred)
    except Exception:
        auroc = np.nan

    try:
        auprc = average_precision_score(binary, pred)
    except Exception:
        auprc = np.nan

    top_k = max(1, int(0.1 * len(y_true)))
    top_idx = np.argsort(pred)[-top_k:]
    baseline = binary.mean() if binary.mean() > 0 else np.nan
    top_rate = binary[top_idx].mean()
    enrichment = top_rate / baseline if baseline and baseline > 0 else np.nan

    return {
        "spearman": spearman,
        "pearson": float(pearson),
        "mae": float(mae),
        "rmse": float(rmse),
        "auroc_high_fitness": float(auroc),
        "auprc_high_fitness": float(auprc),
        "top10_enrichment_high_fitness": float(enrichment),
    }


def train(config_path: str, n_trials: int | None = None, n_repeats: int | None = None) -> None:
    cfg = load_config(config_path)

    if n_trials is not None:
        cfg["training"]["n_trials"] = int(n_trials)
    if n_repeats is not None:
        cfg["training"]["n_repeats"] = int(n_repeats)

    feat_path = Path(cfg["paths"]["feature_table"])
    if not feat_path.exists():
        raise FileNotFoundError(f"Missing {feat_path}. Run feature building first.")

    df = pd.read_parquet(feat_path)

    # HARD SAFETY CLEANUP:
    # Drop non-model identifier columns before any train/test split or imputer.
    # ProteinGym features include assay_id, mutant, sequence, etc. These are
    # useful for provenance but must not enter numeric sklearn pipelines.
    identifier_cols = [
        "variant_id",
        "assay_id",
        "mutant",
        "mutation",
        "sequence",
        "mutated_sequence",
        "wildtype_sequence",
        "target_seq",
        "target_sequence",
    ]
    df = df.drop(columns=[c for c in identifier_cols if c in df.columns], errors="ignore")

    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["fitness"]).reset_index(drop=True)
    X, y, feature_cols = make_model_matrix(df)

    print(f"[train] Rows: {len(X):,}; numeric features: {len(feature_cols)}")
    print(f"[train] Excluded identifiers: {sorted(IDENTIFIER_COLS)}")

    seed = int(cfg["project"].get("seed", 13))
    test_size = float(cfg["training"].get("test_size", 0.2))
    n_repeats = int(cfg["training"].get("n_repeats", 3))
    n_trials = int(cfg["training"].get("n_trials", 80))

    fold_rows = []
    prediction_frames = []
    deployment_models = []
    best_params_seen = []

    for repeat in range(n_repeats):
        split_seed = seed + repeat * 1000

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=split_seed,
        )

        study = optuna.create_study(direction="maximize")
        study.optimize(
            objective_factory(X_train.reset_index(drop=True), y_train, split_seed),
            n_trials=n_trials,
            show_progress_bar=True,
        )

        best_params = study.best_params
        best_params_seen.append(best_params)

        model = build_model(best_params, split_seed)
        model.fit(X_train, y_train)

        pred = model.predict(X_test)
        metrics = compute_metrics(y_test, pred)
        metrics.update({
            "repeat": repeat + 1,
            "n_train": len(X_train),
            "n_test": len(X_test),
            "best_cv_spearman": float(study.best_value),
            "best_model": best_params.get("model", "unknown"),
        })
        fold_rows.append(metrics)

        prediction_frames.append(pd.DataFrame({
            "repeat": repeat + 1,
            "y_true": y_test,
            "prediction": pred,
        }))

        deployment_models.append(model)

    fold_df = pd.DataFrame(fold_rows)
    metrics_df = fold_df.drop(columns=["repeat"]).mean(numeric_only=True).to_frame().T
    metrics_df["n_rows"] = len(X)
    metrics_df["n_features"] = len(feature_cols)
    metrics_df["n_assays"] = int(df["assay_id"].nunique()) if "assay_id" in df.columns else 1
    metrics_df["n_repeats"] = n_repeats
    metrics_df["n_trials"] = n_trials

    Path("results").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)

    fold_df.to_csv(cfg["paths"].get("fold_metrics_path", "results/fold_metrics.csv"), index=False)
    metrics_df.to_csv(cfg["paths"].get("metrics_path", "results/metrics.csv"), index=False)
    pd.concat(prediction_frames, ignore_index=True).to_csv(cfg["paths"].get("prediction_path", "results/holdout_predictions.csv"), index=False)

    model_obj = {
        "models": deployment_models,
        "feature_cols": feature_cols,
        "best_params": best_params_seen,
        "identifier_cols": sorted(IDENTIFIER_COLS),
    }
    joblib.dump(model_obj, cfg["paths"].get("model_path", "models/fitness_committee.joblib"))

    manifest = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "n_rows": int(len(X)),
        "n_features": int(len(feature_cols)),
        "n_trials": int(n_trials),
        "n_repeats": int(n_repeats),
        "feature_table": str(feat_path),
    }
    Path(cfg["paths"].get("environment_manifest", "results/environment_manifest.json")).write_text(
        json.dumps(manifest, indent=2)
    )

    print("[train] Saved model to", cfg["paths"].get("model_path", "models/fitness_committee.joblib"))
    print(metrics_df.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--n-trials", type=int, default=None)
    parser.add_argument("--n-repeats", type=int, default=None)
    args = parser.parse_args()
    train(args.config, n_trials=args.n_trials, n_repeats=args.n_repeats)


if __name__ == "__main__":
    main()

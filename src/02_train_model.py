"""Milestone 2: Leak-free training via Feast, MLflow tracking & @champion promotion."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

import matplotlib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from feast import FeatureStore
from lightgbm import LGBMClassifier
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.common.config import Settings

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RETENTION_SAVINGS_EUR = 13_000.0  # 15,000 replacement cost avoided - 2,000 intervention cost
INTERVENTION_COST_EUR = 2_000.0

CATEGORICAL_FEATURES = ["department", "seniority_level", "work_mode"]
NUMERIC_FEATURES = [
    "avg_daily_hours_7d",
    "avg_daily_hours_30d",
    "overtime_days_7d",
    "weekend_work_days_30d",
    "avg_billable_ratio_30d",
    "compa_ratio",
    "tenure_years",
    "months_since_promotion",
    "distance_km",
    "daily_hours",
    "enps_score",
    "work_life_balance",
    "compensation_fairness",
    "manager_support",
    "career_growth",
]
ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
FEAST_FEATURE_REFS = [f"employee_churn_features:{col}" for col in ALL_FEATURES]


def compute_business_profit(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute net retention profit in EUR: (TP * 13,000) - (FP * 2,000)."""
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    return float(tp * RETENTION_SAVINGS_EUR - fp * INTERVENTION_COST_EUR)


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float, float]:
    """Sweep probability thresholds to maximize business profit on validation data."""
    best_threshold = 0.5
    best_profit = float("-inf")
    best_f1 = 0.0

    for threshold in np.linspace(0.05, 0.95, 91):
        preds = (y_prob >= threshold).astype(int)
        profit = compute_business_profit(y_true, preds)
        if profit > best_profit:
            best_profit = profit
            best_threshold = float(round(threshold, 4))
            best_f1 = float(f1_score(y_true, preds, zero_division=0))

    return best_threshold, best_profit, best_f1


def build_pipeline(model_family: str, scale_numeric: bool = False) -> Pipeline:
    """Build a preprocessing + classifier Pipeline resilient to upstream NULLs."""
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_transformer = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), NUMERIC_FEATURES),
            ("cat", cat_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    if model_family == "logistic_regression":
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    elif model_family == "lightgbm":
        clf = LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
            verbose=-1,
        )
    else:
        raise ValueError(f"Unsupported model_family: {model_family}")

    return Pipeline([("preprocessor", preprocessor), ("classifier", clf)])


def save_feature_importance_plot(pipeline: Pipeline, model_family: str, out_path: Path) -> None:
    """Render top-15 feature importances or absolute coefficients to a PNG file."""
    preprocessor = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(clf, "feature_importances_"):
        importances = np.asarray(clf.feature_importances_, dtype=float)
        xlabel = "Feature Importance (Split Gain/Count)"
    elif hasattr(clf, "coef_"):
        importances = np.abs(np.asarray(clf.coef_[0], dtype=float))
        xlabel = "Absolute Coefficient Magnitude"
    else:
        importances = np.zeros(len(feature_names), dtype=float)
        xlabel = "Importance"

    top_idx = np.argsort(importances)[-15:]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(feature_names[top_idx], importances[top_idx], color="#2563eb")
    ax.set_xlabel(xlabel)
    ax.set_title(f"Top 15 Features — {model_family}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def load_feast_training_data(
    entity_input: Path,
    feast_repo: Path,
    emp_chunk_size: int = 100,
) -> pd.DataFrame:
    """Load labeled entity spine and join point-in-time-correct Feast features in chunks.

    Feast's FileOfflineStore performs an in-memory merge on `emp_id` before filtering by
    timestamp; passing all 211k rows at once creates ~37M intermediate rows (~14.7 GB RAM).
    Chunking by `emp_id` keeps peak memory under ~1 GB while preserving exact PIT joins.
    """
    if not entity_input.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {entity_input}. "
            "Run `.\\scripts\\run.ps1 -Task seed-data` first."
        )

    spine_df = pd.read_parquet(
        entity_input, columns=["emp_id", "event_timestamp", "churned_within_30d"]
    )
    spine_df["event_timestamp"] = pd.to_datetime(spine_df["event_timestamp"], utc=True)

    store = FeatureStore(repo_path=str(feast_repo))
    unique_emps = spine_df["emp_id"].unique()
    total_chunks = (len(unique_emps) + emp_chunk_size - 1) // emp_chunk_size
    chunks: list[pd.DataFrame] = []

    for idx, start in enumerate(range(0, len(unique_emps), emp_chunk_size), start=1):
        emp_batch = unique_emps[start : start + emp_chunk_size]
        sub_spine = spine_df[spine_df["emp_id"].isin(emp_batch)]
        print(
            f"Feast historical join: chunk {idx}/{total_chunks} ({len(sub_spine):,} rows)...",
            flush=True,
        )
        joined_chunk = store.get_historical_features(
            entity_df=sub_spine,
            features=FEAST_FEATURE_REFS,
        ).to_df()
        chunks.append(joined_chunk)

    joined_df = pd.concat(chunks, ignore_index=True)
    joined_df["event_timestamp"] = pd.to_datetime(joined_df["event_timestamp"], utc=True)
    return joined_df.sort_values(["event_timestamp", "emp_id"]).reset_index(drop=True)


def run(
    entity_input: Path,
    feast_repo: Path,
    experiment_name: str,
    model_name: str,
    champion_alias: str,
    cutoff_date: str,
) -> None:
    """Train model using Feast historical features and promote @champion in MLflow."""
    settings = Settings.from_env()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(experiment_name)

    df = load_feast_training_data(entity_input=entity_input, feast_repo=feast_repo)
    cutoff_ts = pd.Timestamp(cutoff_date, tz="UTC")

    train_df = df[df["event_timestamp"] < cutoff_ts].copy()
    val_df = df[df["event_timestamp"] >= cutoff_ts].copy()

    print(
        f"Temporal split (cutoff={cutoff_date}): "
        f"train={len(train_df):,} rows ({int(train_df['churned_within_30d'].sum()):,} positives), "
        f"val={len(val_df):,} rows ({int(val_df['churned_within_30d'].sum()):,} positives)",
        flush=True,
    )

    X_train = train_df[ALL_FEATURES].copy()
    for col in NUMERIC_FEATURES:
        X_train[col] = X_train[col].astype("float64")
    y_train = train_df["churned_within_30d"].to_numpy(dtype=int)

    X_val = val_df[ALL_FEATURES].copy()
    for col in NUMERIC_FEATURES:
        X_val[col] = X_val[col].astype("float64")
    y_val = val_df["churned_within_30d"].to_numpy(dtype=int)

    candidates = [
        ("logistic_regression", True),
        ("lightgbm", False),
    ]
    results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        for model_family, scale_numeric in candidates:
            pipeline = build_pipeline(model_family=model_family, scale_numeric=scale_numeric)
            pipeline.fit(X_train, y_train)

            val_prob = pipeline.predict_proba(X_val)[:, 1]
            roc_auc = float(roc_auc_score(y_val, val_prob))
            best_threshold, best_profit, best_f1 = find_optimal_threshold(y_val, val_prob)

            plot_path = tmp_path / f"feature_importance_{model_family}.png"
            save_feature_importance_plot(pipeline, model_family, plot_path)

            signature = infer_signature(X_train.head(100), pipeline.predict(X_train.head(100)))

            with mlflow.start_run(run_name=model_family) as active_run:
                mlflow.log_params(
                    {
                        "model_family": model_family,
                        "cutoff_date": cutoff_date,
                        "n_features": len(ALL_FEATURES),
                        "features": ",".join(ALL_FEATURES),
                        "optimal_threshold": best_threshold,
                        "train_rows": len(train_df),
                        "val_rows": len(val_df),
                    }
                )
                mlflow.log_metrics(
                    {
                        "roc_auc": roc_auc,
                        "f1": best_f1,
                        "business_profit_eur": best_profit,
                    }
                )
                mlflow.log_artifact(str(plot_path), artifact_path="plots")
                mlflow.sklearn.log_model(
                    sk_model=pipeline,
                    name="model",
                    signature=signature,
                    serialization_format="cloudpickle",
                )

                run_id = active_run.info.run_id
                print(
                    f"[{model_family}] run_id={run_id} | roc_auc={roc_auc:.4f} | "
                    f"f1={best_f1:.4f} | profit_eur={best_profit:,.0f} | "
                    f"threshold={best_threshold:.2f}",
                    flush=True,
                )
                results.append(
                    {
                        "model_family": model_family,
                        "run_id": run_id,
                        "roc_auc": roc_auc,
                        "f1": best_f1,
                        "business_profit_eur": best_profit,
                        "optimal_threshold": best_threshold,
                    }
                )

    best = max(results, key=lambda r: (r["business_profit_eur"], r["roc_auc"]))
    client = MlflowClient()

    try:
        champ_mv = client.get_model_version_by_alias(model_name, champion_alias)
        champ_run = client.get_run(champ_mv.run_id)
        champ_profit = float(champ_run.data.metrics.get("business_profit_eur", float("-inf")))
        champ_auc = float(champ_run.data.metrics.get("roc_auc", 0.0))
    except MlflowException:
        champ_mv = None
        champ_profit = float("-inf")
        champ_auc = 0.0

    should_promote = (
        champ_mv is None
        or best["business_profit_eur"] > champ_profit
        or (best["business_profit_eur"] == champ_profit and best["roc_auc"] > champ_auc)
    )

    if should_promote:
        mv = mlflow.register_model(model_uri=f"runs:/{best['run_id']}/model", name=model_name)
        client.set_registered_model_alias(
            name=model_name,
            alias=champion_alias,
            version=mv.version,
        )
        client.set_model_version_tag(
            name=model_name,
            version=mv.version,
            key="optimal_threshold",
            value=str(best["optimal_threshold"]),
        )
        print(
            f"Promoted {best['model_family']} (v{mv.version}) to @{champion_alias} "
            f"(profit={best['business_profit_eur']:,.0f} EUR vs previous={champ_profit:,.0f} EUR)."
        )
    else:
        print(
            f"Kept existing @{champion_alias} v{champ_mv.version} "
            f"(profit={champ_profit:,.0f} EUR >= {best['business_profit_eur']:,.0f} EUR)."
        )


def parse_args() -> argparse.Namespace:
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(
        description="Train churn model via Feast & register @champion in MLflow."
    )
    parser.add_argument(
        "--entity-input",
        type=Path,
        default=Path("data/raw_T0_train.parquet"),
        help="Path to labeled T0 entity dataset (default: data/raw_T0_train.parquet).",
    )
    parser.add_argument(
        "--feast-repo",
        type=Path,
        default=settings.feast_repo_path,
        help="Path to Feast repository (default: feature_repo).",
    )
    parser.add_argument(
        "--experiment-name",
        default="corptech-employee-churn",
        help="MLflow experiment name (default: corptech-employee-churn).",
    )
    parser.add_argument(
        "--model-name",
        default=settings.mlflow_model_name,
        help=f"MLflow registered model name (default: {settings.mlflow_model_name}).",
    )
    parser.add_argument(
        "--champion-alias",
        default=settings.mlflow_champion_alias,
        help=f"MLflow alias for production model (default: {settings.mlflow_champion_alias}).",
    )
    parser.add_argument(
        "--cutoff-date",
        default="2026-05-15",
        help="Temporal train/validation cutoff date YYYY-MM-DD (default: 2026-05-15).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        entity_input=args.entity_input,
        feast_repo=args.feast_repo,
        experiment_name=args.experiment_name,
        model_name=args.model_name,
        champion_alias=args.champion_alias,
        cutoff_date=args.cutoff_date,
    )

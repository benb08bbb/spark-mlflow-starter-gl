"""Milestone 3: Decoupled batch inference using MLflow Registry (@champion)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from pyspark.sql import Window
from pyspark.sql import functions as F

from src.common.config import Settings
from src.common.spark_session import get_spark_session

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


def _compute_inference_features(input_path: Path) -> pd.DataFrame:
    """Read raw batch Parquet in PySpark and compute leak-free rolling features."""
    spark = get_spark_session("batch-inference-features")
    try:
        raw_df = spark.read.parquet(str(input_path))
        w7 = Window.partitionBy("emp_id").orderBy("event_timestamp").rowsBetween(-6, 0)
        w30 = Window.partitionBy("emp_id").orderBy("event_timestamp").rowsBetween(-29, 0)

        enriched_df = (
            raw_df.withColumn(
                "avg_daily_hours_7d", F.avg(F.col("daily_hours")).over(w7).cast("double")
            )
            .withColumn("avg_daily_hours_30d", F.avg(F.col("daily_hours")).over(w30).cast("double"))
            .withColumn(
                "overtime_days_7d",
                F.sum(F.when(F.col("daily_hours") > 9.0, F.lit(1)).otherwise(F.lit(0)))
                .over(w7)
                .cast("long"),
            )
            .withColumn(
                "weekend_work_days_30d",
                F.sum(F.coalesce(F.col("is_weekend_work"), F.lit(0))).over(w30).cast("long"),
            )
            .withColumn(
                "avg_billable_ratio_30d",
                F.avg(F.col("billable_ratio")).over(w30).cast("double"),
            )
        )
        pdf = enriched_df.toPandas()
    finally:
        spark.stop()

    pdf["event_timestamp"] = pd.to_datetime(pdf["event_timestamp"], utc=True)
    return pdf.sort_values(["event_timestamp", "emp_id"]).reset_index(drop=True)


def _resolve_threshold(model_uri: str, default: float = 0.5) -> float:
    """Read the optimal decision threshold tag from MLflow Registry if available."""
    if not model_uri.startswith("models:/") or "@" not in model_uri:
        return default
    name_and_alias = model_uri.removeprefix("models:/")
    model_name, alias = name_and_alias.split("@", 1)
    try:
        mv = MlflowClient().get_model_version_by_alias(model_name, alias)
        raw_thr = mv.tags.get("optimal_threshold")
        return float(raw_thr) if raw_thr is not None else default
    except (MlflowException, ValueError):
        return default


def run(
    input_path: Path,
    output_path: Path,
    batch_name: str,
    model_uri: str,
) -> None:
    """Score a production batch using the @champion model from MLflow Registry."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input batch Parquet not found: {input_path}")

    settings = Settings.from_env()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    df = _compute_inference_features(input_path)
    model = mlflow.sklearn.load_model(model_uri)
    threshold = _resolve_threshold(model_uri, default=0.5)

    feature_cols = list(
        getattr(model, "feature_names_in_", CATEGORICAL_FEATURES + NUMERIC_FEATURES)
    )
    X = df[feature_cols].copy()
    for col in NUMERIC_FEATURES:
        if col in X.columns:
            X[col] = X[col].astype("float64")

    probas = model.predict_proba(X)[:, 1].astype("float64")
    preds = (probas >= threshold).astype("int32")

    df["prediction_proba"] = probas
    df["prediction"] = preds
    df["batch_name"] = batch_name
    df["model_uri"] = model_uri

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)

    print(
        f"[{batch_name}] Scored {len(df):,} rows -> {output_path} | "
        f"threshold={threshold:.2f} | positives={int(preds.sum()):,} ({preds.mean():.2%}) | "
        f"mean_proba={probas.mean():.4f} | enps_nulls={int(df['enps_score'].isna().sum())} | "
        f"pred_nans={int(df['prediction_proba'].isna().sum())}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    settings = Settings.from_env()
    default_uri = f"models:/{settings.mlflow_model_name}@{settings.mlflow_champion_alias}"
    parser = argparse.ArgumentParser(description="Run batch inference via MLflow @champion.")
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Input production batch Parquet (e.g. data/raw_T1_prod_normal.parquet).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output predictions Parquet (e.g. data/predictions_T1_normal.parquet).",
    )
    parser.add_argument(
        "--batch-name",
        required=True,
        help="Logical batch identifier (e.g. T1_normal or T2_drift).",
    )
    parser.add_argument(
        "--model-uri",
        default=default_uri,
        help=f"MLflow Model Registry URI (default: {default_uri}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        input_path=args.input,
        output_path=args.output,
        batch_name=args.batch_name,
        model_uri=args.model_uri,
    )

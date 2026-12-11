"""Milestone 1: PySpark feature engineering & Feast offline/online materialization."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

from feast import FeatureStore
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from feature_repo.features import (
    OFFLINE_FEATURES_URI,
    emp_id,
    employee_churn_features,
)
from src.common.spark_session import get_spark_session

FEATURE_COLUMNS = [
    "avg_daily_hours_7d",
    "avg_daily_hours_30d",
    "overtime_days_7d",
    "weekend_work_days_30d",
    "avg_billable_ratio_30d",
    "department",
    "seniority_level",
    "work_mode",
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


def build_rolling_features(df: DataFrame) -> DataFrame:
    """Compute leak-free 7d and 30d rolling behavioral features per employee."""
    w7 = Window.partitionBy("emp_id").orderBy("event_timestamp").rowsBetween(-6, 0)
    w30 = Window.partitionBy("emp_id").orderBy("event_timestamp").rowsBetween(-29, 0)

    return (
        df.withColumn("avg_daily_hours_7d", F.avg(F.col("daily_hours")).over(w7).cast("double"))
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
        .withColumn("created_timestamp", F.current_timestamp())
        .select(
            "emp_id",
            "event_timestamp",
            "created_timestamp",
            *FEATURE_COLUMNS,
        )
    )


def _to_utc_datetime(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def run(
    input_path: Path,
    output_uri: str = OFFLINE_FEATURES_URI,
    feast_repo: Path = Path("feature_repo"),
    skip_materialize: bool = False,
) -> None:
    """Compute PySpark rolling features and materialize them into Feast."""
    spark = get_spark_session("build-employee-churn-features")
    try:
        raw_df = spark.read.parquet(str(input_path))
        features_df = build_rolling_features(raw_df).cache()
        row_count = features_df.count()

        s3a_uri = (
            output_uri.replace("s3://", "s3a://", 1)
            if output_uri.startswith("s3://")
            else output_uri
        )
        features_df.coalesce(1).write.mode("overwrite").parquet(s3a_uri)
        print(f"Wrote {row_count:,} feature rows to {s3a_uri}")

        min_ts, max_ts = features_df.agg(F.min("event_timestamp"), F.max("event_timestamp")).first()
        sample_entities = (
            features_df.select("emp_id", "event_timestamp").orderBy("event_timestamp").limit(5)
        ).toPandas()
    finally:
        spark.stop()

    if skip_materialize:
        print("Skipping Feast apply/materialize (--skip-materialize set).")
        return

    store = FeatureStore(repo_path=str(feast_repo))
    store.apply([emp_id, employee_churn_features])
    print("Applied Feast Entity and FeatureView definitions.")

    start_dt = _to_utc_datetime(min_ts) - timedelta(days=1)
    end_dt = _to_utc_datetime(max_ts) + timedelta(days=1)
    store.materialize(start_date=start_dt, end_date=end_dt)
    print(f"Materialized features to Redis for window {start_dt.date()} .. {end_dt.date()}.")

    if sample_entities["event_timestamp"].dt.tz is None:
        sample_entities["event_timestamp"] = sample_entities["event_timestamp"].dt.tz_localize(
            "UTC"
        )
    else:
        sample_entities["event_timestamp"] = sample_entities["event_timestamp"].dt.tz_convert("UTC")
    hist_df = store.get_historical_features(
        entity_df=sample_entities,
        features=[f"employee_churn_features:{col}" for col in FEATURE_COLUMNS[:5]],
    ).to_df()
    print(f"Historical feature check: {len(hist_df)} rows, columns={list(hist_df.columns)}")

    online_resp = store.get_online_features(
        features=[
            "employee_churn_features:avg_daily_hours_7d",
            "employee_churn_features:avg_daily_hours_30d",
            "employee_churn_features:overtime_days_7d",
        ],
        entity_rows=[{"emp_id": "EMP_0001"}],
    ).to_dict()
    print(f"Online feature check (EMP_0001): {online_resp}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build employee churn features and sync Feast.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw_T0_train.parquet"),
        help="Input raw Parquet dataset (default: data/raw_T0_train.parquet).",
    )
    parser.add_argument(
        "--output-uri",
        default=OFFLINE_FEATURES_URI,
        help=f"Target MinIO S3 URI for offline features (default: {OFFLINE_FEATURES_URI}).",
    )
    parser.add_argument(
        "--feast-repo",
        type=Path,
        default=Path("feature_repo"),
        help="Path to the Feast repository (default: feature_repo).",
    )
    parser.add_argument(
        "--skip-materialize",
        action="store_true",
        help="Skip Feast apply/materialize step after writing offline features.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        input_path=args.input,
        output_uri=args.output_uri,
        feast_repo=args.feast_repo,
        skip_materialize=args.skip_materialize,
    )

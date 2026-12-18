"""Shared leak-free PySpark rolling feature transformations (Milestones 1 & 3)."""

from __future__ import annotations

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

ROLLING_FEATURE_COLUMNS = [
    "avg_daily_hours_7d",
    "avg_daily_hours_30d",
    "overtime_days_7d",
    "weekend_work_days_30d",
    "avg_billable_ratio_30d",
]


def add_rolling_features(df: DataFrame) -> DataFrame:
    """Append leak-free 7d and 30d backward-looking behavioral features per employee."""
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
    )

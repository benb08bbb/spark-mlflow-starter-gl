"""Milestone 4: Evidently drift detection -> Prometheus Pushgateway & Postgres/Grafana."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

import mlflow
import pandas as pd
import psycopg2
from evidently import Report
from evidently.metrics import MissingValueCount, ValueDrift
from evidently.presets import DataDriftPreset
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

from src.common.config import (
    METRIC_DATA_DRIFT_PSI,
    METRIC_DATASET_DRIFT_DETECTED,
    METRIC_DATASET_DRIFT_SHARE,
    METRIC_MEAN_PREDICTED_PROB,
    METRIC_MISSING_VALUE_RATIO,
    METRIC_PREDICTION_DRIFT_SCORE,
    PUSHGATEWAY_JOB_NAME,
    Settings,
)

MONITORED_RAW_COLUMNS = [
    "department",
    "seniority_level",
    "work_mode",
    "hourly_rate_eur",
    "compa_ratio",
    "tenure_years",
    "months_since_promotion",
    "distance_km",
    "daily_hours",
    "is_weekend_work",
    "billable_ratio",
    "enps_score",
    "work_life_balance",
    "compensation_fairness",
    "manager_support",
    "career_growth",
]


def _extract_evidently_metrics(
    result: dict[str, Any], monitored_cols: list[str]
) -> tuple[float, dict[str, float], float]:
    """Parse drifted share, per-feature PSI, and prediction PSI from Evidently 0.7 dict."""
    drifted_share = 0.0
    feature_psi: dict[str, float] = {}
    prediction_psi = 0.0

    for metric in result.get("metrics", []):
        metric_name = str(metric.get("metric_name") or metric.get("metric_id") or "")
        config = metric.get("config") or {}
        value = metric.get("value")

        if "DriftedColumnsCount" in metric_name and isinstance(value, dict):
            drifted_share = float(value.get("share", 0.0))
        elif "ValueDrift" in metric_name and value is not None:
            col = config.get("column")
            if col is None and "column=" in metric_name:
                col = metric_name.split("column=", 1)[1].split(",", 1)[0].rstrip(")")
            if col == "prediction_proba":
                prediction_psi = float(value)
            elif col in monitored_cols:
                feature_psi[str(col)] = float(value)

    return drifted_share, feature_psi, prediction_psi


def _resolve_champion_version(settings: Settings) -> str:
    """Fetch the active @champion model version string from MLflow Registry."""
    try:
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mv = MlflowClient().get_model_version_by_alias(
            settings.mlflow_model_name, settings.mlflow_champion_alias
        )
        return str(mv.version)
    except MlflowException:
        return "unknown"


def _push_prometheus_metrics(
    settings: Settings,
    batch_name: str,
    feature_psi: dict[str, float],
    drifted_features_share: float,
    dataset_drift_detected: float,
    prediction_drift_score: float,
    enps_missing_ratio: float,
    mean_predicted_prob: float,
) -> None:
    """Push drift and data-quality gauges to Prometheus Pushgateway."""
    registry = CollectorRegistry()

    psi_gauge = Gauge(
        METRIC_DATA_DRIFT_PSI,
        "Per-feature PSI drift score",
        ["feature"],
        registry=registry,
    )
    for feat, psi in feature_psi.items():
        psi_gauge.labels(feature=feat).set(psi)

    Gauge(
        METRIC_DATASET_DRIFT_SHARE,
        "Share of monitored columns with detected drift",
        registry=registry,
    ).set(drifted_features_share)

    Gauge(
        METRIC_DATASET_DRIFT_DETECTED,
        "Dataset drift detected flag (1.0=drift, 0.0=stable)",
        registry=registry,
    ).set(dataset_drift_detected)

    Gauge(
        METRIC_PREDICTION_DRIFT_SCORE,
        "PSI score on prediction_proba",
        registry=registry,
    ).set(prediction_drift_score)

    Gauge(
        METRIC_MISSING_VALUE_RATIO,
        "Missing value ratio for monitored feature",
        ["feature"],
        registry=registry,
    ).labels(feature="enps_score").set(enps_missing_ratio)

    Gauge(
        METRIC_MEAN_PREDICTED_PROB,
        "Mean predicted churn probability",
        registry=registry,
    ).set(mean_predicted_prob)

    push_to_gateway(
        settings.pushgateway_url,
        job=PUSHGATEWAY_JOB_NAME,
        registry=registry,
        grouping_key={"batch": batch_name},
    )


def _insert_postgres_drift_run(
    settings: Settings,
    batch_name: str,
    model_version: str,
    dataset_drift_detected: bool,
    drifted_features_share: float,
    max_feature_psi: float,
    prediction_drift_score: float,
    enps_missing_ratio: float,
    daily_hours_mean: float,
    mean_predicted_prob: float,
    report_path: str | None,
) -> None:
    """Insert a summary audit row into Postgres mlops_monitoring.drift_runs."""
    with psycopg2.connect(settings.monitoring_postgres_dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO drift_runs (
                    batch_name,
                    model_name,
                    model_version,
                    dataset_drift_detected,
                    drifted_features_share,
                    max_feature_psi,
                    prediction_drift_score,
                    enps_missing_ratio,
                    daily_hours_mean,
                    mean_predicted_prob,
                    report_path
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    batch_name,
                    settings.mlflow_model_name,
                    model_version,
                    dataset_drift_detected,
                    drifted_features_share,
                    max_feature_psi,
                    prediction_drift_score,
                    enps_missing_ratio,
                    daily_hours_mean,
                    mean_predicted_prob,
                    report_path,
                ),
            )


def _load_prediction_reference(
    reference_raw: pd.DataFrame, prediction_reference_path: Path | None
) -> pd.DataFrame:
    """Return the scored reference used for prediction drift on ``prediction_proba``.

    Raw T0 carries no model output, so prediction drift needs a separately scored reference
    (``data/predictions_T0_reference.parquet``, the out-of-sample T0 validation window).
    Fails loudly instead of silently reporting a prediction PSI of 0.0.
    """
    if prediction_reference_path is not None:
        if not prediction_reference_path.exists():
            raise FileNotFoundError(
                f"Prediction reference Parquet not found: {prediction_reference_path}. "
                "Score it with `03_batch_inference.py --input data/raw_T0_train.parquet "
                "--output data/predictions_T0_reference.parquet --batch-name T0_reference "
                "--start-date 2026-05-15`."
            )
        pred_ref = pd.read_parquet(prediction_reference_path, columns=["prediction_proba"])
    elif "prediction_proba" in reference_raw.columns:
        pred_ref = reference_raw[["prediction_proba"]]
    else:
        raise ValueError(
            "Reference data has no `prediction_proba` column, so prediction drift cannot be "
            "computed. Pass --prediction-reference data/predictions_T0_reference.parquet."
        )
    if pred_ref["prediction_proba"].isna().all():
        raise ValueError("Prediction reference contains no `prediction_proba` values.")
    return pred_ref


def compute_drift_metrics(
    reference_raw: pd.DataFrame,
    current: pd.DataFrame,
    prediction_reference: pd.DataFrame,
) -> tuple[float, dict[str, float], float, list[Any]]:
    """Run Evidently on input features and on ``prediction_proba``.

    Input-feature drift (PSI) and the eNPS missing-value check compare against the raw T0
    reference; prediction drift compares ``prediction_proba`` against the scored reference.
    Returns ``(drifted_share, per_feature_psi, prediction_psi, snapshots)``.
    """
    if "prediction_proba" not in current.columns:
        raise ValueError(
            "Current batch has no `prediction_proba` column: pass the scored predictions "
            "Parquet from 03_batch_inference.py, not the raw batch."
        )

    monitored_cols = [
        c for c in MONITORED_RAW_COLUMNS if c in reference_raw.columns and c in current.columns
    ]

    feature_report = Report(
        [
            DataDriftPreset(method="psi"),
            MissingValueCount(column="enps_score"),
        ],
        include_tests=True,
    )
    feature_snapshot = feature_report.run(
        reference_data=reference_raw[monitored_cols], current_data=current[monitored_cols]
    )

    prediction_report = Report(
        [ValueDrift(column="prediction_proba", method="psi")],
        include_tests=True,
    )
    prediction_snapshot = prediction_report.run(
        reference_data=prediction_reference[["prediction_proba"]],
        current_data=current[["prediction_proba"]],
    )

    drifted_share, feature_psi, _ = _extract_evidently_metrics(
        feature_snapshot.dict(), monitored_cols
    )
    _, _, prediction_psi = _extract_evidently_metrics(prediction_snapshot.dict(), monitored_cols)
    return drifted_share, feature_psi, prediction_psi, [feature_snapshot, prediction_snapshot]


def run(
    reference_path: Path,
    current_path: Path,
    batch_name: str,
    html_report_path: Path | None = None,
    prediction_reference_path: Path | None = None,
) -> None:
    """Compute data/prediction drift with Evidently and publish to Prometheus + Postgres."""
    if not reference_path.exists():
        raise FileNotFoundError(f"Reference Parquet not found: {reference_path}")
    if not current_path.exists():
        raise FileNotFoundError(f"Current batch Parquet not found: {current_path}")

    settings = Settings.from_env()
    ref_raw = pd.read_parquet(reference_path)
    curr_raw = pd.read_parquet(current_path)
    pred_ref = _load_prediction_reference(ref_raw, prediction_reference_path)

    drifted_features_share, feature_psi, prediction_drift_score, snapshots = compute_drift_metrics(
        ref_raw, curr_raw, pred_ref
    )

    if html_report_path is not None:
        html_report_path.parent.mkdir(parents=True, exist_ok=True)
        feature_snapshot, prediction_snapshot = snapshots
        feature_snapshot.save_html(str(html_report_path))
        prediction_snapshot.save_html(
            str(html_report_path.with_name(f"{html_report_path.stem}_prediction.html"))
        )

    max_feature_psi = max(feature_psi.values(), default=0.0)
    dataset_drift_detected = (
        1.0
        if (
            drifted_features_share >= 0.3 or prediction_drift_score >= 0.2 or max_feature_psi >= 1.0
        )
        else 0.0
    )

    enps_missing_ratio = float(curr_raw["enps_score"].isna().mean())
    daily_hours_mean = float(curr_raw["daily_hours"].mean())
    mean_predicted_prob = float(curr_raw["prediction_proba"].mean())

    _push_prometheus_metrics(
        settings=settings,
        batch_name=batch_name,
        feature_psi=feature_psi,
        drifted_features_share=drifted_features_share,
        dataset_drift_detected=dataset_drift_detected,
        prediction_drift_score=prediction_drift_score,
        enps_missing_ratio=enps_missing_ratio,
        mean_predicted_prob=mean_predicted_prob,
    )

    model_version = _resolve_champion_version(settings)
    _insert_postgres_drift_run(
        settings=settings,
        batch_name=batch_name,
        model_version=model_version,
        dataset_drift_detected=bool(dataset_drift_detected > 0.0),
        drifted_features_share=drifted_features_share,
        max_feature_psi=max_feature_psi,
        prediction_drift_score=prediction_drift_score,
        enps_missing_ratio=enps_missing_ratio,
        daily_hours_mean=daily_hours_mean,
        mean_predicted_prob=mean_predicted_prob,
        report_path=str(html_report_path) if html_report_path else None,
    )

    print(
        f"[{batch_name}] Drift={bool(dataset_drift_detected)} | "
        f"drifted_share={drifted_features_share:.3f} | "
        f"daily_hours_psi={feature_psi.get('daily_hours', 0.0):.4f} | "
        f"max_psi={max_feature_psi:.4f} | "
        f"enps_null_ratio={enps_missing_ratio:.4f} | "
        f"daily_hours_mean={daily_hours_mean:.2f} | "
        f"mean_prob={mean_predicted_prob:.4f}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate data & prediction drift with Evidently AI."
    )
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="Reference dataset Parquet (e.g. data/raw_T0_train.parquet).",
    )
    parser.add_argument(
        "--current",
        type=Path,
        required=True,
        help="Current scored production batch Parquet (e.g. data/predictions_T1_normal.parquet).",
    )
    parser.add_argument(
        "--batch-name",
        required=True,
        help="Batch label shown in Grafana and Postgres (e.g. T1_normal or T2_drift).",
    )
    parser.add_argument(
        "--html-report",
        type=Path,
        default=None,
        help="Optional HTML report path (e.g. reports/drift_T1_normal.html).",
    )
    parser.add_argument(
        "--prediction-reference",
        type=Path,
        default=None,
        help=(
            "Scored reference Parquet for prediction drift on `prediction_proba` "
            "(e.g. data/predictions_T0_reference.parquet). Required unless --reference "
            "already contains `prediction_proba`."
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        reference_path=args.reference,
        current_path=args.current,
        batch_name=args.batch_name,
        html_report_path=args.html_report,
        prediction_reference_path=args.prediction_reference,
    )

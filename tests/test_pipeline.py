"""Unit tests for MLOps pipeline helpers, decoupling, and drift extraction."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_compute_business_profit_and_threshold_tuning() -> None:
    m2 = importlib.import_module("src.02_train_model")
    y_true = np.array([1, 1, 0, 0, 0])
    y_pred = np.array([1, 0, 1, 0, 0])
    # 1 TP (13,000) - 1 FP (2,000) = 11,000 EUR
    assert m2.compute_business_profit(y_true, y_pred) == 11_000.0

    y_prob = np.array([0.9, 0.7, 0.4, 0.2, 0.1])
    thr, profit, f1 = m2.find_optimal_threshold(y_true, y_prob)
    assert 0.4 < thr <= 0.7
    assert profit == 26_000.0
    assert f1 == 1.0


def test_pipeline_handles_missing_enps_score() -> None:
    m2 = importlib.import_module("src.02_train_model")
    rng = np.random.default_rng(42)
    n = 40
    df = pd.DataFrame(
        {
            "department": rng.choice(["Engineering", "Data", "Sales"], size=n),
            "seniority_level": rng.choice(["Junior", "Mid", "Senior"], size=n),
            "work_mode": rng.choice(["Remote", "Hybrid", "Onsite"], size=n),
            "avg_daily_hours_7d": rng.uniform(4.0, 10.0, size=n),
            "avg_daily_hours_30d": rng.uniform(4.0, 10.0, size=n),
            "overtime_days_7d": rng.integers(0, 5, size=n).astype("float64"),
            "weekend_work_days_30d": rng.integers(0, 4, size=n).astype("float64"),
            "avg_billable_ratio_30d": rng.uniform(0.3, 1.0, size=n),
            "compa_ratio": rng.uniform(0.8, 1.2, size=n),
            "tenure_years": rng.uniform(0.5, 8.0, size=n),
            "months_since_promotion": rng.uniform(1.0, 48.0, size=n),
            "distance_km": rng.uniform(1.0, 50.0, size=n),
            "daily_hours": rng.uniform(0.0, 12.0, size=n),
            "enps_score": rng.uniform(0.0, 10.0, size=n),
            "work_life_balance": rng.uniform(1.0, 5.0, size=n),
            "compensation_fairness": rng.uniform(1.0, 5.0, size=n),
            "manager_support": rng.uniform(1.0, 5.0, size=n),
            "career_growth": rng.uniform(1.0, 5.0, size=n),
        }
    )
    y = np.array([0] * 30 + [1] * 10)
    pipe = m2.build_pipeline("logistic_regression", scale_numeric=True)
    pipe.fit(df, y)

    df_with_nulls = df.copy()
    df_with_nulls.loc[:9, "enps_score"] = np.nan
    probas = pipe.predict_proba(df_with_nulls)[:, 1]
    assert probas.shape == (n,)
    assert not np.isnan(probas).any()


def test_batch_inference_is_decoupled_from_training() -> None:
    infer_src = (REPO_ROOT / "src" / "03_batch_inference.py").read_text("utf-8")
    assert "02_train_model" not in infer_src


def test_rolling_features_shared_across_milestone1_and_milestone3() -> None:
    m1 = importlib.import_module("src.01_build_features")
    m3 = importlib.import_module("src.03_batch_inference")
    common_features = importlib.import_module("src.common.features")

    assert m1.add_rolling_features is common_features.add_rolling_features
    assert m3.add_rolling_features is common_features.add_rolling_features
    assert common_features.ROLLING_FEATURE_COLUMNS == [
        "avg_daily_hours_7d",
        "avg_daily_hours_30d",
        "overtime_days_7d",
        "weekend_work_days_30d",
        "avg_billable_ratio_30d",
    ]

    features_src = (REPO_ROOT / "src" / "common" / "features.py").read_text("utf-8")
    assert "rowsBetween(-6, 0)" in features_src
    assert "rowsBetween(-29, 0)" in features_src


def test_missing_input_raises_file_not_found(tmp_path: Path) -> None:
    m3 = importlib.import_module("src.03_batch_inference")
    m4 = importlib.import_module("src.04_drift_monitoring")

    with pytest.raises(FileNotFoundError):
        m3.run(
            input_path=tmp_path / "missing.parquet",
            output_path=tmp_path / "out.parquet",
            batch_name="test",
            model_uri="models:/corptech_employee_churn@champion",
        )

    with pytest.raises(FileNotFoundError):
        m4.run(
            reference_path=tmp_path / "missing_ref.parquet",
            current_path=tmp_path / "missing_curr.parquet",
            batch_name="test",
        )


def test_extract_evidently_metrics_parses_dict() -> None:
    m4 = importlib.import_module("src.04_drift_monitoring")
    sample_result = {
        "metrics": [
            {"metric_name": "DriftedColumnsCount()", "value": {"count": 3, "share": 0.1875}},
            {
                "metric_name": "ValueDrift(column=daily_hours,method=psi)",
                "config": {"column": "daily_hours"},
                "value": 4.4115,
            },
            {
                "metric_name": "ValueDrift(column=prediction_proba,method=psi)",
                "config": {"column": "prediction_proba"},
                "value": 0.25,
            },
        ]
    }
    share, feat_psi, pred_psi = m4._extract_evidently_metrics(
        sample_result, ["daily_hours", "enps_score"]
    )
    assert share == pytest.approx(0.1875)
    assert feat_psi == {"daily_hours": pytest.approx(4.4115)}
    assert pred_psi == pytest.approx(0.25)


def _drift_frame(rng: np.random.Generator, n: int, hours_scale: float, beta: tuple) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "department": rng.choice(["Engineering", "Data", "Sales"], size=n),
            "daily_hours": rng.normal(5.5, 2.0, size=n) * hours_scale,
            "enps_score": rng.uniform(0.0, 10.0, size=n),
            "prediction_proba": rng.beta(*beta, size=n),
        }
    )


def test_compute_drift_metrics_reports_prediction_psi() -> None:
    m4 = importlib.import_module("src.04_drift_monitoring")
    rng = np.random.default_rng(7)
    reference = _drift_frame(rng, 2_000, 1.0, (2, 30))
    stable = _drift_frame(rng, 2_000, 1.0, (2, 30))
    drifted = _drift_frame(rng, 2_000, 1.4, (6, 20))

    ref_raw = reference.drop(columns="prediction_proba")
    pred_ref = reference[["prediction_proba"]]

    _, stable_psi, stable_pred_psi, _ = m4.compute_drift_metrics(ref_raw, stable, pred_ref)
    share, drift_psi, drift_pred_psi, snapshots = m4.compute_drift_metrics(
        ref_raw, drifted, pred_ref
    )

    assert len(snapshots) == 2
    assert "prediction_proba" not in stable_psi
    assert 0.0 < stable_pred_psi < 0.1
    assert drift_pred_psi > 0.2
    assert drift_psi["daily_hours"] > stable_psi["daily_hours"]
    assert share > 0.0


def test_prediction_reference_is_required(tmp_path: Path) -> None:
    m4 = importlib.import_module("src.04_drift_monitoring")
    raw_ref = pd.DataFrame({"daily_hours": [1.0, 2.0]})

    with pytest.raises(ValueError, match="prediction-reference"):
        m4._load_prediction_reference(raw_ref, None)
    with pytest.raises(FileNotFoundError):
        m4._load_prediction_reference(raw_ref, tmp_path / "missing.parquet")

    scored_path = tmp_path / "scored.parquet"
    pd.DataFrame({"prediction_proba": [0.1, 0.2], "emp_id": ["a", "b"]}).to_parquet(scored_path)
    loaded = m4._load_prediction_reference(raw_ref, scored_path)
    assert list(loaded.columns) == ["prediction_proba"]

    with pytest.raises(ValueError, match="prediction_proba"):
        m4.compute_drift_metrics(raw_ref, raw_ref, loaded)


def test_monitor_tasks_pass_scored_prediction_reference() -> None:
    makefile = (REPO_ROOT / "Makefile").read_text("utf-8")
    run_ps1 = (REPO_ROOT / "scripts" / "run.ps1").read_text("utf-8")
    for text in (makefile, run_ps1):
        assert "data/predictions_T0_reference.parquet" in text
        assert text.count("--prediction-reference data/predictions_T0_reference.parquet") == 2
        assert "--start-date 2026-05-15" in text

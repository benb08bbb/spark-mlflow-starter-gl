# MLOps Architecture Design Document

---

## 1. End-to-End System Architecture

```mermaid
flowchart LR
    Raw["Parquet Splits (T0 / T1 / T2)"] --> Spark["PySpark Feature Engineering"]
    Spark --> MinIO[("MinIO: feast-offline")]
    MinIO --> Feast["Feast Feature Store"]
    Feast --> Redis[("Redis Online Store")]
    Feast --> Train["02_train_model.py (Temporal Split)"]
    Train --> MLflow["MLflow Tracking & Registry (@champion)"]
    MLflow --> MinIOArt[("MinIO: mlflow artifacts")]
    MLflow --> Infer["03_batch_inference.py"]
    Raw --> Infer
    Infer --> Preds["Predictions Parquet (T0 reference / T1 / T2)"]
    Preds --> Monitor["04_drift_monitoring.py (Evidently 0.7)"]
    Monitor --> Pushgw["Prometheus Pushgateway"]
    Pushgw --> Prom["Prometheus"]
    Monitor --> PG[("Postgres: mlops_monitoring.drift_runs")]
    Prom --> Grafana["Grafana Dashboard & Alerts"]
    PG --> Grafana
```

---

## 2. Feast Point-in-Time Join & Leakage Prevention (Milestone 1)

1. **Shared Leak-Free Rolling Windows in PySpark (`src/common/features.py` -> `src/01_build_features.py` & `src/03_batch_inference.py`):**
   Features are computed per employee in the shared `add_rolling_features()` helper using `Window.partitionBy("emp_id").orderBy("event_timestamp")` with strictly backward-looking bounds (`rowsBetween(-6, 0)` for 7-day windows and `rowsBetween(-29, 0)` for 30-day windows). Because the upper bound is `0` (current row), future rows never leak into historical feature values, and reusing the same transformation across Milestone 1 and Milestone 3 guarantees training-serving parity.
2. **Feast Configuration (`feature_repo/features.py`):**
   - `Entity`: `emp_id` (`join_keys=["emp_id"]`)
   - `FileSource`: `s3://feast-offline/features/employee_churn_features.parquet` with `timestamp_field="event_timestamp"`, `created_timestamp_column="created_timestamp"`, and `s3_endpoint_override=S3_ENDPOINT_URL`.
   - `FeatureView`: `employee_churn_features` (`online=True`, `ttl=365 days`) exposing 5 rolling behavioral features and 13 profile/survey attributes, materialized to Redis (`redis:6379`) for the full `2025-12-31 .. 2026-07-01` window (`211,051` rows).
3. **Chunked Point-in-Time Join (`src/02_train_model.py`):**
   `store.get_historical_features()` joins `(emp_id, event_timestamp, churned_within_30d)` against the offline Parquet table in `emp_chunk_size=100` employee batches (`12` chunks). This preserves exact point-in-time semantics while keeping peak memory under ~1 GB in Feast's `FileOfflineStore` (avoiding the ~14.7 GB intermediate cross-join on 211k rows).

- **Offline Store URI:** `s3://feast-offline/features/employee_churn_features.parquet`
- **Online Store:** Redis (`redis:6379`)
- **Rolling Features Implemented:** `avg_daily_hours_7d`, `avg_daily_hours_30d`, `overtime_days_7d` (`daily_hours > 9.0`), `weekend_work_days_30d`, `avg_billable_ratio_30d`

---

## 3. Experiment Comparison & Champion Promotion Policy (Milestone 2)

Training uses a strict chronological split at `--cutoff-date 2026-05-15`:
- **Train (`event_timestamp < 2026-05-15`):** `158,434` rows (`2,246` positives, `1.42%`)
- **Validation (`event_timestamp >= 2026-05-15`):** `52,617` rows (`1,016` positives, `1.93%`)

| Model | Temporal Split Cutoff | Validation ROC-AUC | Validation F1 | Business Profit (EUR) | Promoted to `@champion`? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | `2026-05-15` | `0.8584` | `0.2536` | `1,850,000` (`thr=0.92`) | No |
| LightGBM (Challenger) | `2026-05-15` | `0.8014` | `0.3777` | `3,139,000` (`thr=0.41`) | **Yes (`v1` `@champion`)** |

- **Promotion Gate Logic:** `src/02_train_model.py` selects the candidate maximizing `business_profit_eur = (TP * 13_000) - (FP * 2_000)` (tie-breaking on `roc_auc`), queries `MlflowClient().get_model_version_by_alias("corptech_employee_churn", "champion")`, and promotes the challenger via `set_registered_model_alias` only if no `@champion` exists yet (`MlflowException`) or if the challenger strictly outperforms the current champion. The optimal threshold (`0.41`) is stored on the model version as tag `optimal_threshold`.

---

## 4. Drift Monitoring, Alert Thresholds & Incident Diagnosis (Milestones 3–4)

| Batch | Dataset Drift Detected | Drifted Features Share | Max Feature PSI (`daily_hours` PSI) | Prediction PSI (`prediction_proba`) | `enps_score` Missing Ratio | Mean `daily_hours` | Mean Predicted Churn Prob |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `T1_normal` | `False` (`0.0`) | `0.125` | `0.7051` (`0.0043`) | `0.0892` | `0.0000` (`0` NULLs) | `5.28` | `0.0073` |
| `T2_drift` | `True` (`1.0`) | `0.188` | `4.4115` (`4.4115`) | `0.1016` | `0.1500` (`3,117` NULLs) | `7.40` | `0.0049` |

> **Prediction drift reference:** raw `T0` has no model output, so `prediction_proba` PSI is computed against `data/predictions_T0_reference.parquet` — the T0 validation window (`>= 2026-05-15`, `52,617` rows) scored by `@champion`. Using validation rows rather than all of `T0` keeps the reference out-of-sample: in-sample training scores are overconfident and would inflate prediction PSI on every batch. Input-feature PSI and the eNPS missing check still use the full raw `T0`. Earlier runs passed only raw `T0`, so `mlops_prediction_drift_score` was always reported as `0.0`; the values above and the screenshots below come from the corrected pipeline (reference mean predicted probability `0.0134`).

### Root-Cause Diagnosis
1. **Healthy Batch (`T1_normal`):** Only natural calendar growth in `months_since_promotion` (`PSI=0.7051`) and `tenure_years` (`PSI=0.2331`) drifts slightly (`2/16 = 0.125`), while `daily_hours` (`PSI=0.0043`) and `enps_score` (`0%` NULLs) remain stable. Grafana reports **STABLE** with zero alerts firing.
2. **Degraded Batch (`T2_drift`):** Two simultaneous production incidents occur:
   - **Severe Covariate Shift:** `daily_hours` shifts `+40%` (`5.28` -> `7.40`, `PSI=4.4115`), triggering **Dataset Drift Detected**.
   - **Upstream Data-Quality Breakage:** `enps_score` drops `15.0%` of values (`3,117` NULLs), triggering **Upstream eNPS Missing Values Spike** (`> 5%`).
3. **Why `03_batch_inference.py` Did Not Crash:** Both numeric and categorical branches of the registered scikit-learn `Pipeline` include `SimpleImputer(strategy="median")` / `SimpleImputer(strategy="most_frequent")`, so `T2` completes with `0` NaN predictions (`20,781` rows scored). However, imputing missing `enps_score` values to the training median plus out-of-distribution `daily_hours` values shifts `mean_predicted_prob` (`0.0073` -> `0.0049`). Prediction PSI rises only modestly (`0.0892` -> `0.1016`) and stays below the `0.2` prediction-drift threshold: median-imputed `enps_score` and the inflated `daily_hours` partly offset each other in the model output, so the incident is caught by input-feature PSI and the missing-value check rather than by prediction drift alone — a reminder to monitor inputs, not only scores.
4. **Recommended Remediation:**
   - Add an upstream data-quality gate (fail/quarantine batches when `enps_score` null ratio exceeds `5%`) and fix the survey ingestion pipeline before retraining.
   - Once upstream `enps_score` is restored, evaluate whether the `+40%` `daily_hours` shift reflects a real operational change requiring model retraining on recent labeled data.

### Grafana Dashboard Screenshots

- **Healthy Batch (`T1_normal`):** ![Grafana T1 Normal](./images/grafana_t1_normal.png)
- **Drift & DQ Alert (`T2_drift`):** ![Grafana T2 Drift](./images/grafana_t2_drift.png)

# Operations Runbook

---

## 1. Prerequisites & First Boot

- **Required:** Docker Desktop (with Docker Compose v2 / WSL2 backend on Windows)
- **Optional (local linting / tests without Docker):** [`uv`](https://docs.astral.sh/uv/)

1. Create `.env` from the example template and configure `R2_*`, `POSTGRES_PORT=5433`, `MLFLOW_PORT=5000`, etc.:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Build and start all services:
   ```powershell
   .\scripts\run.ps1 -Task up
   # Linux / macOS: make up
   ```
3. Verify all containers are running / healthy (`minio-init` should exit `0`):
   ```powershell
   .\scripts\run.ps1 -Task ps
   ```

---

## 2. Downloading & Seeding Datasets (`T0`, `T1`, `T2`)

### Primary: Cloudflare R2 Landing Dataset
1. Populate `R2_ACCOUNT_ID`, `R2_BUCKET_NAME`, `R2_PREFIX=course-2026`, `R2_STUDENT_ACCESS_KEY_ID`, and `R2_STUDENT_SECRET_ACCESS_KEY` in `.env`.
2. Download & verify checksums into `./data/landing`:
   ```powershell
   .\scripts\download_data.ps1
   # Verify existing files only: .\scripts\download_data.ps1 -VerifyOnly
   ```
3. Build `data/raw_T0_train.parquet`, `data/raw_T1_prod_normal.parquet`, and `data/raw_T2_prod_drift.parquet`:
   ```powershell
   .\scripts\run.ps1 -Task seed-data
   ```

### Optional Fallbacks: Custom Landing Path or Offline Synthetic Demo
```powershell
# Convert an already-downloaded landing directory from another path:
.\scripts\run.ps1 -Task seed-data -FromLanding ..\spark-lakehouse-starter\data\landing

# Offline synthetic dataset when Cloudflare R2 credentials are not set:
.\scripts\run.ps1 -Task seed-data-synthetic
```

---

## 3. Running Milestones 1–4 (Windows PowerShell)

```powershell
# Milestone 1: Compute PySpark features & materialize Feast (MinIO + Redis)
.\scripts\run.ps1 -Task build-features

# Milestone 2: Train & register @champion model in MLflow
.\scripts\run.ps1 -Task train

# Milestone 3: Score the T0 validation reference (>= 2026-05-15), T1_normal and T2_drift via models:/corptech_employee_churn@champion
.\scripts\run.ps1 -Task infer

# Milestone 4: Run Evidently AI drift checks (prediction PSI vs data/predictions_T0_reference.parquet) -> Prometheus Pushgateway & Postgres
.\scripts\run.ps1 -Task monitor
```

*(On Linux/macOS with GNU `make`, substitute `make <task>`.)*

---

## 4. Service Endpoints & Default Credentials

| Service | URL | Default Credentials |
| :--- | :--- | :--- |
| JupyterLab | `http://localhost:8888` | Token disabled (local dev) |
| Spark UI *(active job)* | `http://localhost:4040` | — |
| MLflow UI | `http://localhost:5000` | — |
| MinIO Console | `http://localhost:9001` | `minioadmin` / `minioadmin` |
| Prometheus | `http://localhost:9090` | — |
| Pushgateway | `http://localhost:9091` | — |
| Grafana | `http://localhost:3000` | `admin` / `admin` |

---

## 5. Verification & Troubleshooting

See [**`docs/SANITY_CHECKS.md`**](./SANITY_CHECKS.md) for expected row counts, class balance numbers, Feast/MLflow verification steps, and Grafana drift benchmarks across `T0`, `T1`, and `T2`.

```powershell
# Run unit tests
.\scripts\run.ps1 -Task test

# Run Ruff lint & format checks
.\scripts\run.ps1 -Task lint

# Inspect Grafana or MLflow logs
docker compose logs -f grafana mlflow
```

### Troubleshooting Notes (Verified on Windows / WSL2)
- **Host vs. Container Postgres Port:** `POSTGRES_PORT=5433` in `.env` only remaps the Windows host port (`localhost:5433`). Inside `spark-jupyter`, `MONITORING_POSTGRES_DSN` always connects to `postgres:5432`.
- **Feast `FileOfflineStore` Memory in WSL2:** Passing all `211,051` rows of `T0` to `store.get_historical_features()` at once causes Feast's in-memory Pandas merge to expand to ~37M intermediate rows (~14.7 GB RAM). `src/02_train_model.py` chunks `entity_df` by `emp_chunk_size=100` employees to keep peak RAM under ~1 GB.
- **MLflow 3.18+ `skops` Serialization:** `mlflow.sklearn.log_model()` uses `serialization_format="cloudpickle"` and casts numeric features to `float64` so `SimpleImputer` + `LGBMClassifier` pipelines serialize without `UntrustedTypesFoundException` or integer-missing-value schema warnings.
- **Grafana Alert State:** Alerts (`Dataset Drift Detected`, `Upstream eNPS Missing Values Spike`) evaluate every `10s` (`for: 0s`) against Prometheus Pushgateway (`http://pushgateway:9091/metrics`). To re-verify `T1_normal` alone after `T2_drift`, delete the `T2_drift` group in Pushgateway or re-run `04_drift_monitoring.py` for `T1_normal`.

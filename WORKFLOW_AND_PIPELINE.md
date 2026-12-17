# MLOps Workflow & Pipeline Architecture — House Price Prediction

This document details the architecture, operational workflow, and every stage of the end-to-end Machine Learning Operations (**MLOps**) pipeline for the **House Price Prediction** project (built on the *Kaggle House Prices: Advanced Regression Techniques* dataset).

---

## Table of Contents

1. [End-to-End Architecture Overview](#1-end-to-end-architecture-overview)
2. [Modular Code Structure & Responsibilities](#2-modular-code-structure--responsibilities)
3. [Data & Feature Engineering Pipeline](#3-data--feature-engineering-pipeline)
4. [Training, Evaluation, & MLflow Tracking Workflow](#4-training-evaluation--mlflow-tracking-workflow)
5. [Structured Logging & Monitoring Architecture](#5-structured-logging--monitoring-architecture)
6. [FastAPI Model Serving & Web UI Workflow](#6-fastapi-model-serving--web-ui-workflow)
7. [Docker Containerization & Compose Topology](#7-docker-containerization--compose-topology)
8. [Step-by-Step Execution Guide](#8-step-by-step-execution-guide)
9. [MLOps Capability Matrix](#9-mlops-capability-matrix)

---

## 1. End-to-End Architecture Overview

The MLOps pipeline establishes a clear separation between the **Offline Training Pipeline** (data ingestion, multi-model experimentation, MLflow tracking, and artifact export) and the **Online Serving & Monitoring Pipeline** (FastAPI REST API, interactive Web UI, request validation, structured JSON logging, Prometheus scraping, and Grafana visualization).

A central architectural principle is unifying all *feature engineering*, *preprocessing*, *log-target transformation*, and *regression estimation* inside a **single `scikit-learn Pipeline` object**. This guarantees identical transformations during training and production API inference (**zero training-serving skew**).

```mermaid
flowchart TD
    subgraph DATA["1. Data Layer"]
        A["Kaggle train.csv / OpenML ID 42165"] --> B["HousePriceDataLoader (data_loader.py)"]
        B --> C["Schema Validation & Train/Val Split (80/20)"]
    end

    subgraph PREP["2. Preprocessing & Feature Engineering"]
        C --> D["Outlier Filtering (Training Partition Only)"]
        D --> E["HousePriceFeatureEngineer (Schema Alignment + Domain NA + 10 Features)"]
        E --> F["ColumnTransformer (Numeric: Median+RobustScaler | Cat: Mode+OneHot)"]
    end

    subgraph TRAIN["3. Training & MLflow Experiment Tracking"]
        F --> G["HousePriceModelFactory (Ridge, RandomForest, GradientBoosting, XGBoost)"]
        G --> H["TransformedTargetRegressor (log1p on fit, expm1 on predict)"]
        H --> I["K-Fold Cross-Validation & Evaluation (RMSE, MAE, R2, RMSLE, MAPE)"]
        I --> J["MLflow Tracking Server (Params, Metrics, Reports, Model Artifact)"]
        I --> K["Best Model Selection (Lowest Val RMSE)"]
        K --> L["Export artifacts/best_model.joblib & model_metadata.json"]
    end

    subgraph SERVE["4. FastAPI Production Serving"]
        L --> M["ModelService (Local Joblib or MLflow Registry)"]
        N["HTTP Request (Web UI /ui, POST /predict, POST /predict/batch)"] --> O["Middleware (X-Request-ID & Latency Timer)"]
        O --> P["Pydantic v2 Validation (HouseFeaturesInput)"]
        P --> M
        M --> Q["Structured JSON Response + Error Handling (422 / 503 / 500)"]
    end

    subgraph OBS["5. Logging & Monitoring Stack"]
        E -.-> R["Structured JSON Logs (logs/training.jsonl & logs/app.jsonl)"]
        I -.-> R
        Q -.-> R
        M --> S["Endpoint /metrics (Prometheus Exposition)"]
        S --> T["Prometheus Server (Scrape every 10s)"]
        T --> U["Grafana Dashboard (Latency, Rate, Price Drift, CPU/RAM)"]
    end
```

---

## 2. Modular Code Structure & Responsibilities

The codebase follows strict *Separation of Concerns* to ensure unit testability, maintainability, and production scalability:

```text
house_price_prediction/
├── .devcontainer/                  # GitHub Codespaces config & automated bootstrap scripts
│   ├── devcontainer.json
│   ├── setup.sh
│   └── start.sh
├── src/
│   ├── data/
│   │   ├── data_loader.py          # CSV loading, OpenML fallback download, schema checks, split
│   │   └── data_preprocessor.py    # Outlier filter, custom feature engineer, ColumnTransformer
│   ├── models/
│   │   ├── model.py                # Model factory, log-target wrapper, feature importances
│   │   └── trainer.py              # K-Fold CV, metric evaluation, MLflow tracking, artifact export
│   ├── api/
│   │   ├── schemas.py              # Pydantic v2 request/response/error validation contracts
│   │   ├── ui.py                   # Interactive HTML/CSS/JS Web UI served at /ui
│   │   └── app.py                  # FastAPI app, middleware, error handlers, Prometheus /metrics
│   └── utils/
│       ├── config.py               # Typed YAML config loader + environment variable overrides
│       └── logger.py               # Structured JSON logger + system metrics collector (psutil)
├── tests/                          # Unit & integration test suite (pytest)
├── config/                         # config.yaml, prometheus.yml, Grafana auto-provisioning
├── notebooks/                      # Exploratory data analysis & interactive experiments
├── scripts/                        # CLI entrypoints (download_data.py, train.py)
├── data/raw/                       # Raw dataset directory (train.csv / test.csv)
├── artifacts/                      # Exported winning model (.joblib) & metadata (.json)
├── logs/                           # Rotating structured JSON log files (.jsonl)
├── Dockerfile                      # Production container image based on python:3.11-slim
├── docker-compose.yml              # Orchestration: mlflow, trainer, fastapi, prometheus, grafana
├── requirements.txt                # Pinned Python dependencies
├── README.md                       # Project overview & quickstart guide
└── WORKFLOW_AND_PIPELINE.md        # Technical architecture & pipeline documentation
```

### Applied Design Patterns

| Design Pattern | Module Location | Technical Benefit |
|---|---|---|
| **Centralized Typed Config** | `config/config.yaml` + `src/utils/config.py` | Centralizes hyperparameters, file paths, and service URIs in YAML while supporting environment variable overrides (such as `MLFLOW_TRACKING_URI` in Docker) without code modifications. |
| **Unified Scikit-Learn Pipeline** | `src/data/data_preprocessor.py` + `src/models/model.py` | Guarantees identical preprocessing and inverse target transformation across offline training and online API inference. |
| **Factory Pattern** | `HousePriceModelFactory` & `create_app()` | Simplifies registering new regression algorithms and creating isolated FastAPI instances for unit testing. |
| **ContextVar Correlation ID** | `src/utils/logger.py` + `src/api/app.py` | Assigns a unique `X-Request-ID` to every HTTP request and propagates the identifier automatically across all structured JSON log entries for that request lifecycle. |

---

## 3. Data & Feature Engineering Pipeline

The data layer prevents **data leakage** from validation data into training while addressing domain-specific properties of the Ames/Kaggle House Prices dataset.

### 3.1 Data Acquisition & Validation (`src/data/data_loader.py`)
1. **Dataset Loading**: Reads `data/raw/train.csv`. When the local CSV is absent and `--auto-download` is passed, `HousePriceDataLoader.download_openml_dataset()` retrieves the exact equivalent dataset from OpenML (`data_id=42165`, 1,460 rows × 81 columns).
2. **Schema & Integrity Validation (`validate_dataframe`)**:
   - Verifies the dataset is non-empty.
   - Verifies core predictive columns (`OverallQual`, `GrLivArea`, `YearBuilt`) exist.
   - For training datasets, validates that `SalePrice` contains no missing values and consists strictly of positive values (`> 0`).
3. **Train/Validation Split (`train_val_split`)**: Drops `Id`, separates feature matrix `X` and target vector `y`, and performs an 80/20 split (`random_state=42`) **prior** to fitting any preprocessor.

### 3.2 Training-Only Outlier Filtering (`remove_training_outliers`)
The Ames/Kaggle House Prices dataset contains well-known extreme partial-sale outliers (properties with `GrLivArea > 4000` sq ft and `SalePrice < \$300,000`).
- Outliers are removed **exclusively from the training partition (`X_train, y_train`)** and **never** from the validation partition or live inference inputs, keeping evaluation unbiased.

### 3.3 Custom Transformer (`HousePriceFeatureEngineer`)
This scikit-learn compatible transformer (`BaseEstimator`, `TransformerMixin`) executes three ordered stages:

1. **Schema & Dtype Alignment**:
   - On `fit()`, records the exact `input_columns_`, `numeric_columns_`, and `categorical_columns_`.
   - On `transform()` (including partial API payloads containing only core features), missing optional columns are populated as `np.nan` with consistent dtypes while unexpected extra columns are dropped, preventing production dtype mismatch errors.
2. **Domain-Aware Missing Value Handling**:
   - In Kaggle House Prices, `NA` in columns such as `Alley`, `PoolQC`, `BsmtQual`, `FireplaceQu`, `GarageType`, `Fence`, and `MiscFeature` indicates **absence of the amenity**, not missing data. These columns are filled with `"None"`.
   - Associated numeric columns representing absent amenities (such as `GarageArea`, `TotalBsmtSF`, `MasVnrArea`, `BsmtFullBath`) are filled with `0.0`.
3. **Domain Feature Engineering (10 Engineered Features)**:
   - `TotalSF` = `TotalBsmtSF + 1stFlrSF + 2ndFlrSF` (combined indoor square footage)
   - `TotalBath` = `FullBath + 0.5*HalfBath + BsmtFullBath + 0.5*BsmtHalfBath`
   - `TotalPorchSF` = `OpenPorchSF + 3SsnPorch + EnclosedPorch + ScreenPorch + WoodDeckSF`
   - `HouseAge` = `max(0, YrSold - YearBuilt)`
   - `RemodAge` = `max(0, YrSold - YearRemodAdd)`
   - `IsRemodeled` = binary indicator (`1` if `YearRemodAdd > YearBuilt`, else `0`)
   - `HasPool`, `HasGarage`, `HasBasement`, `HasFireplace` = binary presence flags for key amenities

### 3.4 Imputation, Scaling, & Encoding (`ColumnTransformer`)
- **Numeric Branch**: `SimpleImputer(strategy="median")` → `RobustScaler()` (scales via median and IQR, providing robustness against extreme area values).
- **Categorical Branch**: `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` (gracefully ignores unseen categories at inference time).

---

## 4. Training, Evaluation, & MLflow Tracking Workflow

### 4.1 Automatic Target Transformation (`TransformedTargetRegressor`)
Because `SalePrice` is right-skewed, every regression model in `src/models/model.py` is wrapped in:

```python
TransformedTargetRegressor(
    regressor=base_estimator,
    func=np.log1p,
    inverse_func=np.expm1,
)
```

- During `.fit(X, y)`: transforms target values via $\log(1 + \text{SalePrice})$ to stabilize variance and reduce bias toward luxury outliers.
- During `.predict(X)`: automatically applies the inverse transform $e^{\hat{y}} - 1$, returning predictions directly in **USD**.

### 4.2 Multi-Model Experimentation & MLflow Sequence

```mermaid
sequenceDiagram
    participant CLI as scripts/train.py
    participant Loader as HousePriceDataLoader
    participant Trainer as HousePriceTrainer
    participant MLflow as MLflow Tracking Server
    participant Disk as artifacts/

    CLI->>Loader: load_train_data(auto_download)
    Loader-->>CLI: Validated DataFrame
    CLI->>Trainer: train_and_select_best(df)
    Trainer->>Loader: train_val_split(df)
    Loader-->>Trainer: X_train, X_val, y_train, y_val

    loop For each candidate model (ridge, random_forest, gradient_boosting, xgboost)
        Trainer->>Trainer: remove_training_outliers(X_train, y_train)
        Trainer->>Trainer: K-Fold Cross-Validation (5-fold RMSE)
        Trainer->>Trainer: pipeline.fit(X_train_clean, y_train_clean)
        Trainer->>Trainer: Evaluate RMSE, MAE, R2, RMSLE, MAPE (Train & Val)
        Trainer->>MLflow: start_run() -> log_params(), log_metrics()
        Trainer->>MLflow: log_dict(evaluation_report.json, feature_importances.json)
        Trainer->>MLflow: mlflow.sklearn.log_model(signature, input_example, registry)
    end

    Trainer->>Trainer: Select best model (lowest val_rmse)
    Trainer->>Disk: Save best_model.joblib & model_metadata.json
    Trainer-->>CLI: Comparison summary & winning MLflow Run ID
```

### 4.3 Tracked MLflow Metadata & Artifacts
1. **Tags**: `model_name`, `project`, `dataset`, `log_transform_target`.
2. **Parameters**: all model hyperparameters (prefixed with `hp_*`), `test_size`, `random_state`, `cv_folds`, preprocessing flags, row counts, and raw feature counts.
3. **Metrics**:
   - Training: `train_rmse`, `train_mae`, `train_r2`, `train_rmsle`, `train_mape`
   - Validation: `val_rmse`, `val_mae`, `val_r2`, `val_rmsle`, `val_mape`
   - Cross-Validation: `cv_rmse_mean`, `cv_rmse_std`
   - Efficiency: `training_duration_sec`
4. **Artifacts & Model Versioning**:
   - `model/` — serialized scikit-learn pipeline with inferred *model signature* and *input example*, registered automatically in the MLflow Model Registry (`house-price-regressor`) when backed by SQLite/HTTP tracking.
   - `reports/evaluation_report.json` — structured run evaluation report.
   - `reports/feature_importances.json` — top 25 most influential features.

---

## 5. Structured Logging & Monitoring Architecture

### 5.1 Four Domains of Structured JSON Logging (`src/utils/logger.py`)
All logs are emitted as **single-line JSON** (`JSONFormatter`) suitable for log aggregation platforms (ELK, Loki, Datadog) and written concurrently to `stdout` and rotating files (`RotatingFileHandler`, 10 MB max × 5 backups):

| Operational Domain | Event Names (`event`) | Log File | Logged Fields |
|---|---|---|---|
| **1. Data Preprocessing** | `preprocessing.data_loaded`, `preprocessing.data_validated`, `preprocessing.train_val_split`, `preprocessing.outlier_filtering`, `preprocessing.feature_engineer_fit`, `preprocessing.feature_engineer_transform` | `logs/training.jsonl` | Input/output shape, filtered outlier count, missing counts before/after, engineered feature count, duration (ms). |
| **2. Model Training** | `training.mlflow_configured`, `training.experiment_batch_start`, `training.model_training_start`, `training.cross_validation_complete`, `training.model_training_complete`, `training.model_selection_complete`, `training.model_artifact_saved` | `logs/training.jsonl` | Model name, hyperparameters, CV RMSE, train/val metrics (RMSE, MAE, R², RMSLE), `mlflow_run_id`, artifact path & size, duration (sec). |
| **3. Prediction Requests** | `prediction.request_received`, `prediction.request_completed`, `prediction.batch_request_received`, `prediction.batch_request_completed`, `prediction.validation_error`, `prediction.model_unavailable` | `logs/app.jsonl` | Correlation `request_id`, endpoint, input summary / batch size, predicted price (or batch min/max/mean), `latency_ms`, model version, validation error details. |
| **4. System Performance** | `system.performance_metrics` | `logs/training.jsonl` & `logs/app.jsonl` | `cpu_percent`, `memory_percent`, `memory_available_mb`, `process_rss_mb`, `disk_usage_percent`, `active_threads`, `uptime_sec`. |

Example JSON log entry:
```json
{
  "timestamp": "2026-12-09T01:15:30.482910+00:00",
  "level": "INFO",
  "logger": "house_price.api",
  "event": "prediction.request_completed",
  "message": "Completed single house price prediction",
  "module": "app",
  "function": "predict",
  "line": 445,
  "pid": 1,
  "request_id": "9f8c2a41e50741b299b18f330f22ac10",
  "context": {
    "endpoint": "/predict",
    "predicted_price": 208452.18,
    "latency_ms": 14.32,
    "model_name": "ridge",
    "mlflow_run_id": "8935d374d4de4ee2b00522f67bcb9f49"
  }
}
```

### 5.2 Prometheus & Grafana Monitoring
FastAPI exposes live metrics at `GET /metrics` via `prometheus_client`:

- `http_requests_total{method, endpoint, status_code}` — traffic volume and HTTP status distribution.
- `http_request_duration_seconds` — overall HTTP request latency histogram.
- `prediction_requests_total{endpoint, status}` — successful vs failed prediction counters (`validation_error`, `model_unavailable`, `internal_error`).
- `prediction_latency_seconds` — model inference latency histogram (P50 / P95 tracking).
- `predicted_house_price_dollars` — histogram of predicted house prices in USD for early *prediction drift* visibility.
- `system_cpu_usage_percent`, `system_memory_usage_percent`, `process_memory_rss_bytes` — host and process resource utilization gauges.
- `model_loaded_status` — readiness indicator (`1` = ready, `0` = not loaded).

Prometheus scrapes `fastapi:8000/metrics` every 10 seconds, while **Grafana** auto-provisions the Prometheus datasource and the 8-panel **House Price Prediction - MLOps Monitoring** dashboard as the default home view in read-only **Viewer** mode.

---

## 6. FastAPI Model Serving & Web UI Workflow

```mermaid
sequenceDiagram
    participant Client as Web UI / API Client
    participant MW as Request Context Middleware
    participant Val as Pydantic v2 Validator
    participant Svc as ModelService
    participant Pipe as Sklearn Pipeline (.joblib)
    participant Obs as Logger & Prometheus

    Client->>MW: POST /predict (House feature JSON)
    MW->>MW: Generate/Read X-Request-ID & start timer
    MW->>Val: Validate types, bounds, & cross-field consistency
    alt Invalid input (e.g. OverallQual=15 or YearRemodAdd < YearBuilt)
        Val-->>Obs: Log prediction.validation_error + increment error counter
        Val-->>Client: HTTP 422 structured ErrorResponse + request_id
    else Valid input
        Val->>Svc: predict_records([to_feature_dict()])
        alt Model not loaded
            Svc-->>Obs: Log prediction.model_unavailable
            Svc-->>Client: HTTP 503 ModelNotLoadedError
        else Model ready
            Svc->>Pipe: pipeline.predict(DataFrame)
            Pipe->>Pipe: FeatureEngineer -> ColumnTransformer -> Regressor -> expm1
            Pipe-->>Svc: Predicted price (USD)
            Svc-->>Obs: Log prediction.request_completed + observe latency & price histogram
            Svc-->>MW: PredictionResponse
            MW-->>Client: HTTP 200 JSON + X-Request-ID & X-Process-Time-Ms headers
        end
    end
```

### API Endpoint Catalog

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Service metadata and endpoint directory. |
| `GET` | `/ui` | Interactive Web UI (property feature form, quick presets, live price estimation, session history, & dynamic service links). |
| `GET` | `/docs` | Interactive OpenAPI / Swagger UI documentation. |
| `GET` | `/health` | Liveness/readiness check (`healthy` / `degraded`), model status, uptime, and host system metrics. |
| `GET` | `/model/info` | Active model metadata, training evaluation metrics, `mlflow_run_id`, and top features. |
| `POST` | `/model/reload` | Hot-reloads the latest model artifact from disk or MLflow without restarting the server. |
| `POST` | `/predict` | Single house price prediction with strict Pydantic v2 validation. |
| `POST` | `/predict/batch` | Batch house price prediction with `max_batch_size` enforcement and `min`/`max`/`mean` summary. |
| `GET` | `/metrics` | Prometheus exposition format metrics endpoint. |

---

## 7. Docker Containerization & Compose Topology

### 7.1 `Dockerfile` Design
- Based on lightweight `python:3.11-slim`.
- Separates `COPY requirements.txt` and `pip install` before copying application code to maximize Docker layer cache reuse.
- Runs under a dedicated non-root user (`appuser`, UID 1000) following container security best practices.
- Includes a `HEALTHCHECK` probing `GET http://localhost:8000/health`.

### 7.2 `docker-compose.yml` Network Topology

```mermaid
flowchart LR
    subgraph NET["Docker Bridge Network (mlops-network)"]
        MLF["mlflow (:5000) - SQLite & Proxied Artifacts"]
        TRN["trainer (profile: train) - One-shot Training"]
        API["fastapi (:8000) - Serving, Web UI & /metrics"]
        PRM["prometheus (:9090) - Metrics Scraper"]
        GRF["grafana (:3000) - Read-Only Viewer Dashboard"]

        TRN -->|"Log Runs & Models"| MLF
        TRN -->|"Export best_model.joblib"| VOL_ART["Bind Volume ./artifacts"]
        VOL_ART -->|"Mount Model"| API
        API -->|"MLflow Metadata/Registry"| MLF
        PRM -->|"Scrape /metrics (10s)"| API
        GRF -->|"PromQL Query"| PRM
    end
```

| Service | Local Port | Role |
|---|---|---|
| `mlflow` | `http://localhost:5000` | MLflow Tracking UI, proxied artifact store (`--serve-artifacts`), & Model Registry (`mlflow_data` volume), configured with `MLFLOW_SERVER_ALLOWED_HOSTS` for Codespaces compatibility. |
| `trainer` | *(one-shot `train` profile)* | Runs `scripts/train.py --auto-download`, logs all candidate models to `mlflow`, and exports the winning model to `./artifacts`. |
| `fastapi` | `http://localhost:8000` *(overridable via `FASTAPI_PORT`)* | Production REST API, interactive Web UI (`/ui`), and Prometheus `/metrics` exporter. |
| `prometheus` | `http://localhost:9090` | Time-series metrics scraper targeting `fastapi:8000/metrics`. |
| `grafana` | `http://localhost:3000` | Pre-provisioned monitoring dashboard opening directly in read-only **Viewer** mode (`admin` / `admin` login available for edits). |

---

## 8. Step-by-Step Execution Guide

### Scenario A — Cloud Execution via GitHub Codespaces

The repository includes `.devcontainer/devcontainer.json` (*Docker-in-Docker*), enabling full-stack cloud execution directly in a browser:

1. Open the GitHub repository → click **Open in GitHub Codespaces** (or **Code → Codespaces → Create codespace on main**).
2. `.devcontainer/setup.sh` runs automatically to:
   - Build and start `mlflow`, `fastapi`, `prometheus`, and `grafana`,
   - Execute the training pipeline + MLflow tracking (auto-downloading the dataset),
   - Hot-reload the best model into FastAPI and send warmup predictions to `/predict`.
3. Open the **Ports** tab in VS Code Web (`8000`, `5000`, `9090`, `3000` are automatically forwarded with descriptive labels):
   - Navigation buttons inside the FastAPI Web UI (`/ui`) automatically resolve Codespaces domains (`https://<codespace>-<port>.app.github.dev`).
   - MLflow accepts Codespaces host headers via `MLFLOW_SERVER_ALLOWED_HOSTS`.
   - Grafana opens directly in **Viewer (read-only)** mode on the MLOps dashboard without requiring admin credentials.

### Scenario B — Local Full Stack via Docker Compose

1. *(Optional)* Place Kaggle `train.csv` in `data/raw/train.csv`. *(If omitted, the `trainer` service automatically downloads the identical OpenML dataset ID `42165`).*
2. **Build and start all services (`mlflow`, `fastapi`, `prometheus`, `grafana`)**:
   ```bash
   docker compose up -d --build
   ```
3. **Run the training pipeline and MLflow tracking**:
   ```bash
   docker compose --profile train run --rm trainer
   ```
4. **Hot-reload the winning model into FastAPI**:
   ```bash
   curl -X POST http://localhost:8000/model/reload
   ```
5. **Send a test prediction (or use the Web UI at `http://localhost:8000/ui`)**:
   ```bash
   curl -X POST http://localhost:8000/predict \
     -H "Content-Type: application/json" \
     -d '{
       "OverallQual": 7,
       "GrLivArea": 1710,
       "YearBuilt": 2003,
       "TotalBsmtSF": 856,
       "1stFlrSF": 856,
       "2ndFlrSF": 854,
       "FullBath": 2,
       "GarageCars": 2,
       "Neighborhood": "CollgCr"
     }'
   ```
6. **Access service interfaces**:
   - FastAPI Interactive Web UI: `http://localhost:8000/ui`
   - FastAPI Swagger UI: `http://localhost:8000/docs`
   - MLflow Tracking UI: `http://localhost:5000`
   - Prometheus UI: `http://localhost:9090`
   - Grafana Dashboard *(Viewer mode, or admin: `admin` / `admin`)*: `http://localhost:3000`
7. **Run the pytest suite inside the container**:
   ```bash
   docker compose exec fastapi pytest
   ```
8. **Stop all containers**:
   ```bash
   docker compose down
   ```

### Scenario C — Local Execution via Python Virtual Environment

```bash
python -m venv .venv

# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt

# 1. Download dataset (or place Kaggle train.csv in data/raw/train.csv)
python scripts/download_data.py

# 2. Run unit & integration tests
pytest

# 3. Run multi-model training + MLflow tracking
python scripts/train.py --auto-download

# 4. Launch MLflow UI (separate terminal)
mlflow ui --backend-store-uri file:./mlruns --port 5000

# 5. Launch FastAPI server
uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload
```

---

## 9. MLOps Capability Matrix

| Pillar | Component | Implementation Summary |
|---|---|---|
| **1. Modular Code** | `src/data/`, `src/models/`, `src/utils/`, `src/api/`, `config/`, `tests/`, `notebooks/` | Strict separation of concerns, unified scikit-learn pipeline preventing training-serving skew, centralized YAML + env config, and 17 pytest unit/integration tests. |
| **2. MLflow Integration** | `src/models/trainer.py`, `mlflow` service | Tracks hyperparameters, train/val metrics (`RMSE`, `MAE`, `R²`, `RMSLE`, `MAPE`, 5-fold `CV RMSE`), JSON reports, feature importances, model signatures, and Model Registry versions. |
| **3. Logging & Monitoring** | `src/utils/logger.py`, `prometheus`, `grafana` | Rotating structured JSON logs across all four operational domains (preprocessing, training, predictions, system metrics via `psutil`), Prometheus `/metrics`, and auto-provisioned Grafana dashboard. |
| **4. FastAPI Serving** | `src/api/app.py`, `src/api/schemas.py`, `src/api/ui.py` | Production REST API (`/predict`, `/predict/batch`, `/health`, `/model/info`, `/model/reload`, `/metrics`) + interactive Web UI (`/ui`), strict Pydantic v2 validation, and global error handlers (`422`, `503`, `500`). |
| **5. Docker & Cloud Deployment** | `Dockerfile`, `docker-compose.yml`, `.devcontainer/` | Non-root container image with healthcheck, multi-service Compose stack (`mlflow`, `trainer`, `fastapi`, `prometheus`, `grafana`), and GitHub Codespaces auto-setup. |

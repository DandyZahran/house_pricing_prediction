# House Price Prediction — End-to-End MLOps Pipeline

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/DandyZahran/house_pricing_prediction)

An end-to-end Python MLOps pipeline built on the **Kaggle House Prices: Advanced Regression Techniques** dataset. The project implements modular production code, experiment tracking and model versioning with **MLflow**, structured JSON logging, real-time monitoring (**Prometheus + Grafana**), production model serving and an interactive Web UI with **FastAPI**, and full containerization via **Docker & Docker Compose**.

> For a detailed walkthrough of the architecture, data flow, sequence diagrams, and each pipeline stage, see **[WORKFLOW_AND_PIPELINE.md](WORKFLOW_AND_PIPELINE.md)**.

---

## Architecture & Key Features

1. **Modular Codebase (`src/`)**
   Clear separation of responsibilities across `data_loader.py`, `data_preprocessor.py`, `model.py`, `trainer.py`, `logger.py`, `config.py`, and the `api/` serving layer (`app.py`, `schemas.py`, `ui.py`).
2. **MLflow Experiment Tracking & Model Registry**
   Automated training and comparison across `Ridge`, `RandomForest`, `GradientBoosting`, and `XGBoost`; logs hyperparameters, evaluation metrics (`RMSE`, `MAE`, `R²`, `RMSLE`, `CV RMSE`), JSON evaluation reports, feature importances, and model artifacts with inferred signatures.
3. **Structured JSON Logging & Monitoring Stack**
   Structured JSON logging across four operational domains (*data preprocessing*, *model training*, *prediction requests*, and *system performance metrics*), paired with Prometheus metrics (`/metrics`) and an auto-provisioned Grafana dashboard.
4. **FastAPI Model Serving & Interactive Web UI**
   Interactive Web UI (`/ui`) with dynamic cross-service navigation links, strict Pydantic v2 request/response validation, single (`/predict`) and batch (`/predict/batch`) inference endpoints, `X-Request-ID` tracing, and structured error handling (`422`, `503`, `500`).
5. **Containerization & Cloud Sandbox**
   Docker Compose orchestration for `mlflow`, `fastapi`, `prometheus`, `grafana`, and `trainer`, plus `.devcontainer` configuration for instant cloud execution in GitHub Codespaces.

---

## Run in the Cloud (GitHub Codespaces)

The complete MLOps stack runs directly in the cloud through GitHub Codespaces without local Docker installation:

1. Click the **Open in GitHub Codespaces** badge above (or navigate to **Code → Codespaces → Create codespace on main**).
2. Wait ~2–3 minutes for automated provisioning to complete. The [`.devcontainer/setup.sh`](.devcontainer/setup.sh) script automatically:
   - Builds and starts all containers (`mlflow`, `fastapi`, `prometheus`, `grafana`).
   - Downloads the House Prices dataset, trains four candidate models, and logs all experiment runs and model versions to MLflow.
   - Hot-reloads the best model into FastAPI and sends sample warmup predictions so Prometheus and Grafana dashboards display live data immediately.
3. Open the **Ports** tab in the bottom panel of VS Code Web (or use the URLs printed in the terminal):

| Port | Service | Access Details |
|---|---|---|
| `8000` | **FastAPI Web UI & API** | `/ui` (Web UI), `/docs` (Swagger), `/health`, `/metrics` |
| `5000` | **MLflow Tracking UI** | Experiment tracking, metrics, artifacts, & Model Registry |
| `9090` | **Prometheus UI** | Live metric scraping targets and PromQL query interface |
| `3000` | **Grafana Dashboard** | Opens directly in **Viewer (read-only)** mode; `admin` / `admin` login remains available for editing |

> **Temporary public access (optional):** In the Codespaces **Ports** tab, right-click any forwarded port and select **Port Visibility → Public** to share a direct HTTPS URL.

---

## Run Locally (Docker Compose)

```bash
# 1. Build and start all services (mlflow, fastapi, prometheus, grafana)
docker compose up -d --build

# 2. Run the training pipeline & MLflow tracking (auto-downloads the dataset if data/raw/train.csv is absent)
docker compose --profile train run --rm trainer

# 3. Hot-reload the best trained model into FastAPI without restarting
curl -X POST http://localhost:8000/model/reload

# 4. Test the prediction endpoint
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"OverallQual": 7, "GrLivArea": 1710, "YearBuilt": 2003, "Neighborhood": "CollgCr"}'
```

### Local Service URLs

- **FastAPI Interactive Web UI**: http://localhost:8000/ui
- **FastAPI Swagger UI**: http://localhost:8000/docs
- **FastAPI Health Check**: http://localhost:8000/health
- **FastAPI Prometheus Metrics**: http://localhost:8000/metrics
- **MLflow Tracking UI**: http://localhost:5000
- **Prometheus UI**: http://localhost:9090
- **Grafana Dashboard** *(auto read-only Viewer mode, or admin login: `admin` / `admin`)*: http://localhost:3000

> **Port override note:** If host port `8000` is already occupied, override the FastAPI port via the `FASTAPI_PORT` environment variable:
> - Linux / macOS: `FASTAPI_PORT=8001 docker compose up -d`
> - Windows PowerShell: `$env:FASTAPI_PORT='8001'; docker compose up -d`

---

## Run Locally (Python Virtual Environment)

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1   # Windows PowerShell
# source .venv/bin/activate  # Linux / macOS

pip install -r requirements.txt
python scripts/download_data.py
pytest
python scripts/train.py --auto-download
uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

---

## Project Structure

```text
house_price_prediction/
├── .devcontainer/          # GitHub Codespaces configuration & auto-setup scripts
├── config/                 # config.yaml, prometheus.yml, Grafana provisioning
├── data/raw/               # Raw dataset directory (train.csv / test.csv)
├── notebooks/              # Exploratory data analysis & interactive experiments
├── scripts/                # CLI scripts for data download & model training
├── src/
│   ├── api/                # FastAPI application, Pydantic v2 schemas, & Web UI (/ui)
│   ├── data/               # Data loader, schema validation, & preprocessing pipeline
│   ├── models/             # Model factory & MLflow trainer
│   └── utils/              # Config loader & structured JSON logger
├── tests/                  # Unit & integration test suite (pytest)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── WORKFLOW_AND_PIPELINE.md
```

## Technical Documentation

Detailed architecture diagrams, preprocessing stages, MLflow tracking workflows, structured JSON log formats, FastAPI serving flows, Docker Compose networking, and Codespaces configuration are documented in [WORKFLOW_AND_PIPELINE.md](WORKFLOW_AND_PIPELINE.md).

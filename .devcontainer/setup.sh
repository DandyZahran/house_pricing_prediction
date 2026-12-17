#!/usr/bin/env bash
set -euo pipefail

echo "============================================================"
echo "  House Price Prediction MLOps — Codespaces Auto-Setup"
echo "============================================================"

# 1. Wait for Docker-in-Docker daemon to be ready
echo "[1/5] Waiting for Docker daemon..."
for i in $(seq 1 30); do
  if docker info >/dev/null 2>&1; then
    echo "      Docker daemon is ready."
    break
  fi
  if [ "$i" -eq 30 ]; then
    echo "ERROR: Docker daemon did not become ready in time." >&2
    exit 1
  fi
  sleep 2
done

# 2. Ensure bind-mounted directories exist and are writable by container appuser (UID 1000)
echo "[2/5] Preparing data, artifacts, and logs directories..."
mkdir -p data/raw artifacts logs
chmod -R a+rwX data artifacts logs

# 3. Build and start the full stack (mlflow, fastapi, prometheus, grafana)
echo "[3/5] Building and starting Docker Compose stack..."
docker compose up -d --build

# Wait for FastAPI health endpoint
echo "      Waiting for FastAPI to become reachable..."
for i in $(seq 1 45); do
  if curl -fsS http://localhost:8000/health >/dev/null 2>&1; then
    echo "      FastAPI is up."
    break
  fi
  sleep 2
done

# 4. Run training pipeline once if model artifact does not exist yet
if [ ! -f "artifacts/best_model.joblib" ]; then
  echo "[4/5] Running training pipeline + MLflow tracking (first-time setup)..."
  docker compose --profile train run --rm trainer
  echo "      Hot-reloading best model into FastAPI..."
  curl -fsS -X POST http://localhost:8000/model/reload >/dev/null
else
  echo "[4/5] Existing model artifact found; skipping initial training."
fi

# 5. Warm up FastAPI with sample predictions so Grafana/Prometheus show live data immediately
echo "[5/5] Sending sample warmup predictions for Prometheus & Grafana..."
curl -fsS -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"OverallQual":5,"GrLivArea":1080,"YearBuilt":1955,"Neighborhood":"OldTown","FullBath":1,"GarageCars":1}' >/dev/null || true

curl -fsS -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"OverallQual":7,"GrLivArea":1710,"YearBuilt":2003,"TotalBsmtSF":856,"1stFlrSF":856,"2ndFlrSF":854,"FullBath":2,"GarageCars":2,"Neighborhood":"CollgCr"}' >/dev/null || true

curl -fsS -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"OverallQual":9,"GrLivArea":2850,"YearBuilt":2008,"TotalBsmtSF":1650,"FullBath":3,"GarageCars":3,"Neighborhood":"NridgHt"}' >/dev/null || true

echo ""
echo "Setup complete! All MLOps services are ready for testing."

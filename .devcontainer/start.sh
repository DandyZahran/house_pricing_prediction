#!/usr/bin/env bash
set -euo pipefail

# Wait briefly for Docker daemon on Codespace start/resume
for i in $(seq 1 20); do
  if docker info >/dev/null 2>&1; then
    break
  fi
  sleep 2
done

docker compose up -d

if [ -n "${CODESPACE_NAME:-}" ]; then
  DOMAIN="${GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN:-app.github.dev}"
  BASE_8000="https://${CODESPACE_NAME}-8000.${DOMAIN}"
  BASE_5000="https://${CODESPACE_NAME}-5000.${DOMAIN}"
  BASE_9090="https://${CODESPACE_NAME}-9090.${DOMAIN}"
  BASE_3000="https://${CODESPACE_NAME}-3000.${DOMAIN}"
else
  BASE_8000="http://localhost:8000"
  BASE_5000="http://localhost:5000"
  BASE_9090="http://localhost:9090"
  BASE_3000="http://localhost:3000"
fi

echo ""
echo "=================================================================="
echo "  House Price Prediction MLOps — Active Service URLs"
echo "=================================================================="
echo "  FastAPI Interactive Web UI : ${BASE_8000}/ui"
echo "  FastAPI Swagger UI         : ${BASE_8000}/docs"
echo "  FastAPI Health Check       : ${BASE_8000}/health"
echo "  FastAPI Prometheus Metrics : ${BASE_8000}/metrics"
echo "  MLflow Tracking UI         : ${BASE_5000}"
echo "  Prometheus UI              : ${BASE_9090}"
echo "  Grafana Dashboard (Viewer) : ${BASE_3000}"
echo "=================================================================="
echo ""

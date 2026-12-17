"""Integration tests for FastAPI endpoints, Pydantic validation, error handling, and /metrics."""

from __future__ import annotations

from typing import Tuple

from fastapi.testclient import TestClient

from src.api.app import create_app
from src.models.trainer import TrainingResult
from src.utils.config import AppConfig


VALID_PAYLOAD = {
    "OverallQual": 7,
    "OverallCond": 5,
    "GrLivArea": 1710,
    "YearBuilt": 2003,
    "YearRemodAdd": 2003,
    "TotalBsmtSF": 856,
    "1stFlrSF": 856,
    "2ndFlrSF": 854,
    "FullBath": 2,
    "HalfBath": 1,
    "BedroomAbvGr": 3,
    "GarageCars": 2,
    "GarageArea": 548,
    "LotArea": 8450,
    "Neighborhood": "CollgCr",
    "YrSold": 2008,
}


def test_health_model_info_and_single_predict(
    trained_setup: Tuple[AppConfig, TrainingResult],
) -> None:
    config, result = trained_setup
    app = create_app(config=config, enable_background_metrics=False)

    with TestClient(app) as client:
        # Root
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert "/predict" in root_resp.json()["endpoints"].values()

        # Health
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "healthy"
        assert health_data["model_loaded"] is True
        assert health_data["model_name"] == result.model_name
        assert "cpu_percent" in health_data["system_metrics"]

        # Model info
        info_resp = client.get("/model/info")
        assert info_resp.status_code == 200
        info_data = info_resp.json()
        assert info_data["model_loaded"] is True
        assert info_data["mlflow_run_id"] == result.mlflow_run_id
        assert "val_rmse" in info_data["metrics"]

        # Single prediction
        pred_resp = client.post(
            "/predict",
            json=VALID_PAYLOAD,
            headers={"X-Request-ID": "test-req-123"},
        )
        assert pred_resp.status_code == 200
        assert pred_resp.headers["X-Request-ID"] == "test-req-123"
        assert "X-Process-Time-Ms" in pred_resp.headers

        pred_data = pred_resp.json()
        assert pred_data["request_id"] == "test-req-123"
        assert pred_data["predicted_price"] > 20000.0
        assert pred_data["currency"] == "USD"
        assert pred_data["model_name"] == result.model_name

        # Minimal required payload only
        minimal_resp = client.post(
            "/predict",
            json={"OverallQual": 6, "GrLivArea": 1400, "YearBuilt": 1995},
        )
        assert minimal_resp.status_code == 200
        assert minimal_resp.json()["predicted_price"] > 20000.0


def test_batch_prediction_and_limit_error(
    trained_setup: Tuple[AppConfig, TrainingResult],
) -> None:
    config, _ = trained_setup
    config.api.max_batch_size = 3
    app = create_app(config=config, enable_background_metrics=False)

    with TestClient(app) as client:
        batch_resp = client.post(
            "/predict/batch",
            json={"items": [VALID_PAYLOAD, {"OverallQual": 9, "GrLivArea": 2600, "YearBuilt": 2008}]},
        )
        assert batch_resp.status_code == 200
        body = batch_resp.json()
        assert body["count"] == 2
        assert len(body["predictions"]) == 2
        assert body["summary"]["min_price"] <= body["summary"]["mean_price"] <= body["summary"]["max_price"]

        # Exceeding max_batch_size returns HTTP 400 structured ErrorResponse
        too_large = client.post(
            "/predict/batch",
            json={"items": [VALID_PAYLOAD] * 4},
        )
        assert too_large.status_code == 400
        assert too_large.json()["error"] == "HTTPException"


def test_validation_errors_return_structured_422(
    trained_setup: Tuple[AppConfig, TrainingResult],
) -> None:
    config, _ = trained_setup
    app = create_app(config=config, enable_background_metrics=False)

    with TestClient(app) as client:
        # Invalid OverallQual (> 10) and negative GrLivArea
        resp1 = client.post(
            "/predict",
            json={"OverallQual": 15, "GrLivArea": -50, "YearBuilt": 2000},
        )
        assert resp1.status_code == 422
        err1 = resp1.json()
        assert err1["error"] == "ValidationError"
        assert len(err1["details"]) >= 2

        # Cross-field validation: YearRemodAdd < YearBuilt
        resp2 = client.post(
            "/predict",
            json={
                "OverallQual": 6,
                "GrLivArea": 1500,
                "YearBuilt": 2005,
                "YearRemodAdd": 1990,
            },
        )
        assert resp2.status_code == 422
        assert resp2.json()["error"] == "ValidationError"


def test_missing_model_returns_degraded_and_503(
    isolated_config: AppConfig,
) -> None:
    app = create_app(config=isolated_config, enable_background_metrics=False)

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "degraded"
        assert health.json()["model_loaded"] is False

        pred = client.post("/predict", json=VALID_PAYLOAD)
        assert pred.status_code == 503
        assert pred.json()["error"] == "ModelNotLoadedError"


def test_web_ui_returns_html_page(
    trained_setup: Tuple[AppConfig, TrainingResult],
) -> None:
    config, _ = trained_setup
    app = create_app(config=config, enable_background_metrics=False)

    with TestClient(app) as client:
        resp = client.get("/ui")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]
        assert "House Price Prediction" in resp.text
        assert "/predict" in resp.text


def test_prometheus_metrics_endpoint(
    trained_setup: Tuple[AppConfig, TrainingResult],
) -> None:
    config, _ = trained_setup
    app = create_app(config=config, enable_background_metrics=False)

    with TestClient(app) as client:
        client.post("/predict", json=VALID_PAYLOAD)
        metrics_resp = client.get("/metrics")

        assert metrics_resp.status_code == 200
        text = metrics_resp.text
        assert "http_requests_total" in text
        assert "prediction_requests_total" in text
        assert "prediction_latency_seconds" in text
        assert "predicted_house_price_dollars" in text
        assert "system_cpu_usage_percent" in text
        assert "model_loaded_status" in text

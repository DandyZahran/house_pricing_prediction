"""Production FastAPI serving application with structured logging and Prometheus monitoring."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from src.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    BatchSummary,
    ErrorDetail,
    ErrorResponse,
    HealthResponse,
    HouseFeaturesInput,
    ModelInfoResponse,
    PredictionResponse,
)
from src.api.ui import UI_HTML
from src.utils.config import AppConfig, load_config
from src.utils.logger import (
    collect_system_metrics,
    get_request_id,
    log_prediction_event,
    log_structured,
    log_system_metrics,
    reset_request_id,
    set_request_id,
    setup_logger,
)


class ModelNotLoadedError(RuntimeError):
    """Raised when an inference request arrives while no model is loaded."""


class MetricsManager:
    """Encapsulates Prometheus metrics with an isolated CollectorRegistry."""

    def __init__(self, registry: Optional[CollectorRegistry] = None) -> None:
        self.registry = registry or CollectorRegistry()

        self.http_requests_total = Counter(
            "http_requests_total",
            "Total number of HTTP requests served by the API",
            ["method", "endpoint", "status_code"],
            registry=self.registry,
        )
        self.http_request_duration_seconds = Histogram(
            "http_request_duration_seconds",
            "HTTP request latency in seconds",
            ["method", "endpoint"],
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
            registry=self.registry,
        )
        self.prediction_requests_total = Counter(
            "prediction_requests_total",
            "Total number of ML prediction requests",
            ["endpoint", "status"],
            registry=self.registry,
        )
        self.prediction_latency_seconds = Histogram(
            "prediction_latency_seconds",
            "ML model inference latency in seconds",
            ["endpoint"],
            buckets=(0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
            registry=self.registry,
        )
        self.predicted_price_dollars = Histogram(
            "predicted_house_price_dollars",
            "Distribution of predicted house prices in USD for drift monitoring",
            buckets=(
                75000,
                100000,
                125000,
                150000,
                175000,
                200000,
                250000,
                300000,
                400000,
                500000,
                750000,
            ),
            registry=self.registry,
        )
        self.system_cpu_percent = Gauge(
            "system_cpu_usage_percent",
            "Current host CPU utilization percentage",
            registry=self.registry,
        )
        self.system_memory_percent = Gauge(
            "system_memory_usage_percent",
            "Current host memory utilization percentage",
            registry=self.registry,
        )
        self.process_memory_rss_bytes = Gauge(
            "process_memory_rss_bytes",
            "Resident Set Size (RSS) memory of the FastAPI process in bytes",
            registry=self.registry,
        )
        self.model_loaded = Gauge(
            "model_loaded_status",
            "1 if the ML model artifact is loaded and ready, 0 otherwise",
            registry=self.registry,
        )

    def refresh_system_gauges(self) -> Dict[str, Any]:
        """Sample host & process metrics and update Prometheus gauges."""
        metrics = collect_system_metrics()
        self.system_cpu_percent.set(metrics.get("cpu_percent", 0.0))
        self.system_memory_percent.set(metrics.get("memory_percent", 0.0))
        self.process_memory_rss_bytes.set(metrics.get("process_rss_bytes", 0))
        return metrics


class ModelService:
    """Thread-safe model loader and inference engine supporting local & MLflow artifacts."""

    def __init__(
        self,
        config: AppConfig,
        logger: logging.Logger,
    ) -> None:
        self.config = config
        self.logger = logger
        self._lock = threading.RLock()
        self.pipeline: Any = None
        self.metadata: Dict[str, Any] = {}
        self.model_source: str = config.api.model_source

    @property
    def is_loaded(self) -> bool:
        return self.pipeline is not None

    def load_model(self) -> bool:
        """Load the model pipeline from local joblib artifact or MLflow Model Registry."""
        with self._lock:
            source = self.config.api.model_source.strip().lower()
            self.model_source = source

            if source == "mlflow":
                return self._load_from_mlflow()
            return self._load_from_local()

    def _load_from_local(self) -> bool:
        model_path = self.config.resolve_path(self.config.artifacts.model_path)
        metadata_path = self.config.resolve_path(self.config.artifacts.metadata_path)

        if not model_path.exists():
            log_structured(
                self.logger,
                logging.WARNING,
                event="model.load_missing",
                message=f"Model artifact not found at '{model_path}'. Run training before calling /predict.",
                context={"model_path": str(model_path)},
            )
            self.pipeline = None
            return False

        start = time.perf_counter()
        self.pipeline = joblib.load(model_path)
        if metadata_path.exists():
            with metadata_path.open("r", encoding="utf-8") as fh:
                self.metadata = json.load(fh)
        else:
            self.metadata = {
                "model_name": "unknown",
                "model_version": self.config.project.version,
            }

        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        log_structured(
            self.logger,
            logging.INFO,
            event="model.loaded",
            message=f"Loaded local model artifact from '{model_path}'",
            context={
                "model_source": "local",
                "model_path": str(model_path),
                "model_name": self.metadata.get("model_name"),
                "model_version": self.metadata.get("model_version"),
                "mlflow_run_id": self.metadata.get("mlflow_run_id"),
                "duration_ms": duration_ms,
            },
        )
        return True

    def _load_from_mlflow(self) -> bool:
        try:
            import mlflow
            import mlflow.sklearn

            mlflow.set_tracking_uri(self.config.mlflow.tracking_uri)
            model_uri = f"models:/{self.config.mlflow.registered_model_name}/latest"
            start = time.perf_counter()
            self.pipeline = mlflow.sklearn.load_model(model_uri)
            self.metadata = {
                "model_name": self.config.mlflow.registered_model_name,
                "model_version": "mlflow-latest",
                "mlflow_experiment_name": self.config.mlflow.experiment_name,
            }
            duration_ms = round((time.perf_counter() - start) * 1000, 2)
            log_structured(
                self.logger,
                logging.INFO,
                event="model.loaded",
                message=f"Loaded model from MLflow URI '{model_uri}'",
                context={
                    "model_source": "mlflow",
                    "model_uri": model_uri,
                    "duration_ms": duration_ms,
                },
            )
            return True
        except Exception as exc:
            log_structured(
                self.logger,
                logging.ERROR,
                event="model.load_failed",
                message=f"Failed to load model from MLflow: {exc}. Falling back to local artifact.",
                context={"error": str(exc)},
                exc_info=True,
            )
            return self._load_from_local()

    def predict_records(self, records: List[Dict[str, Any]]) -> List[float]:
        """Run inference on a list of feature dictionaries and return USD predictions."""
        with self._lock:
            if not self.is_loaded:
                raise ModelNotLoadedError(
                    "Model is not loaded yet. Train a model via 'python scripts/train.py' "
                    "and ensure 'artifacts/best_model.joblib' exists."
                )

            input_df = pd.DataFrame(records)
            raw_preds = self.pipeline.predict(input_df)
            preds = np.clip(np.asarray(raw_preds, dtype=float), a_min=0.0, a_max=None)
            return [round(float(p), 2) for p in preds]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_app(
    config: Optional[AppConfig] = None,
    model_service: Optional[ModelService] = None,
    enable_background_metrics: bool = True,
) -> FastAPI:
    """Application factory creating a fully wired FastAPI instance."""
    app_config = config or load_config()
    log_path = (
        app_config.resolve_path(app_config.logging.log_dir)
        / app_config.logging.app_log_file
    )
    logger = setup_logger(
        "house_price.api",
        level=app_config.logging.level,
        log_file=log_path,
        json_format=app_config.logging.json_format,
    )

    metrics = MetricsManager()
    service = model_service or ModelService(config=app_config, logger=logger)

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        if not service.is_loaded:
            service.load_model()
        metrics.model_loaded.set(1.0 if service.is_loaded else 0.0)
        metrics.refresh_system_gauges()

        stop_event = asyncio.Event()
        metrics_task: Optional[asyncio.Task] = None

        async def _periodic_system_metrics_logger() -> None:
            interval = max(5, int(app_config.logging.system_metrics_interval_sec))
            while not stop_event.is_set():
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=interval)
                except asyncio.TimeoutError:
                    snapshot = metrics.refresh_system_gauges()
                    log_system_metrics(
                        logger,
                        extra={
                            "model_loaded": service.is_loaded,
                            "service": "fastapi",
                            "cpu_percent": snapshot.get("cpu_percent"),
                        },
                    )

        if enable_background_metrics:
            metrics_task = asyncio.create_task(_periodic_system_metrics_logger())

        log_structured(
            logger,
            logging.INFO,
            event="api.startup",
            message="FastAPI House Price Prediction service started",
            context={
                "model_loaded": service.is_loaded,
                "model_source": service.model_source,
                "version": app_config.api.version,
            },
        )
        try:
            yield
        finally:
            stop_event.set()
            if metrics_task is not None:
                metrics_task.cancel()
                try:
                    await metrics_task
                except asyncio.CancelledError:
                    pass
            log_structured(
                logger,
                logging.INFO,
                event="api.shutdown",
                message="FastAPI House Price Prediction service stopped",
            )

    app = FastAPI(
        title=app_config.api.title,
        version=app_config.api.version,
        description=(
            "Production MLOps REST API for Kaggle House Prices Regression. "
            "Includes Pydantic validation, structured JSON logging, MLflow lineage, "
            "and Prometheus metrics monitoring."
        ),
        lifespan=lifespan,
    )

    # Expose internals on app.state for clean testability
    app.state.config = app_config
    app.state.logger = logger
    app.state.metrics = metrics
    app.state.model_service = service

    @app.middleware("http")
    async def request_context_and_metrics_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        token = set_request_id(req_id)
        start = time.perf_counter()
        endpoint = request.url.path
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            elapsed_sec = time.perf_counter() - start
            response.headers["X-Request-ID"] = req_id
            response.headers["X-Process-Time-Ms"] = f"{elapsed_sec * 1000:.2f}"
            return response
        finally:
            elapsed_sec = time.perf_counter() - start
            if endpoint != "/metrics":
                metrics.http_requests_total.labels(
                    method=request.method,
                    endpoint=endpoint,
                    status_code=str(status_code),
                ).inc()
                metrics.http_request_duration_seconds.labels(
                    method=request.method,
                    endpoint=endpoint,
                ).observe(elapsed_sec)
            reset_request_id(token)

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        req_id = get_request_id()
        details = [
            ErrorDetail(
                field=".".join(str(loc) for loc in err.get("loc", ())),
                message=err.get("msg", "Invalid input"),
                type=err.get("type"),
            )
            for err in exc.errors()
        ]
        log_prediction_event(
            logger,
            stage="validation_error",
            message=f"Request validation failed on {request.url.path}",
            level=logging.WARNING,
            endpoint=request.url.path,
            error_count=len(details),
            errors=[d.model_dump() for d in details],
        )
        metrics.prediction_requests_total.labels(
            endpoint=request.url.path, status="validation_error"
        ).inc()
        payload = ErrorResponse(
            error="ValidationError",
            message="Input payload validation failed.",
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            request_id=req_id,
            details=details,
            timestamp=_utc_now_iso(),
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=payload.model_dump(),
        )

    @app.exception_handler(ModelNotLoadedError)
    async def model_not_loaded_handler(
        request: Request, exc: ModelNotLoadedError
    ) -> JSONResponse:
        req_id = get_request_id()
        log_prediction_event(
            logger,
            stage="model_unavailable",
            message=str(exc),
            level=logging.ERROR,
            endpoint=request.url.path,
        )
        metrics.prediction_requests_total.labels(
            endpoint=request.url.path, status="model_unavailable"
        ).inc()
        payload = ErrorResponse(
            error="ModelNotLoadedError",
            message=str(exc),
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            request_id=req_id,
            timestamp=_utc_now_iso(),
        )
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=payload.model_dump(),
        )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(
        request: Request, exc: HTTPException
    ) -> JSONResponse:
        req_id = get_request_id()
        log_structured(
            logger,
            logging.WARNING,
            event="api.http_error",
            message=str(exc.detail),
            context={"endpoint": request.url.path, "status_code": exc.status_code},
        )
        payload = ErrorResponse(
            error="HTTPException",
            message=str(exc.detail),
            status_code=exc.status_code,
            request_id=req_id,
            timestamp=_utc_now_iso(),
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=payload.model_dump(),
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        req_id = get_request_id()
        log_structured(
            logger,
            logging.ERROR,
            event="api.unhandled_exception",
            message=f"Unhandled error on {request.url.path}: {exc}",
            context={"endpoint": request.url.path, "error_type": type(exc).__name__},
            exc_info=True,
        )
        metrics.prediction_requests_total.labels(
            endpoint=request.url.path, status="internal_error"
        ).inc()
        payload = ErrorResponse(
            error="InternalServerError",
            message="An unexpected internal server error occurred.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            request_id=req_id,
            timestamp=_utc_now_iso(),
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=payload.model_dump(),
        )

    @app.get("/", tags=["General"])
    async def root() -> Dict[str, Any]:
        return {
            "service": app_config.api.title,
            "version": app_config.api.version,
            "endpoints": {
                "ui": "/ui",
                "docs": "/docs",
                "health": "/health",
                "model_info": "/model/info",
                "predict": "/predict",
                "predict_batch": "/predict/batch",
                "metrics": "/metrics",
            },
        }

    @app.get("/ui", response_class=HTMLResponse, tags=["UI"])
    async def web_ui() -> HTMLResponse:
        return HTMLResponse(content=UI_HTML)

    @app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
    async def health_check() -> HealthResponse:
        sys_metrics = metrics.refresh_system_gauges()
        metrics.model_loaded.set(1.0 if service.is_loaded else 0.0)
        return HealthResponse(
            status="healthy" if service.is_loaded else "degraded",
            model_loaded=service.is_loaded,
            model_name=service.metadata.get("model_name"),
            model_version=service.metadata.get("model_version"),
            uptime_sec=sys_metrics["uptime_sec"],
            system_metrics=sys_metrics,
            timestamp=_utc_now_iso(),
        )

    @app.get("/model/info", response_model=ModelInfoResponse, tags=["Model"])
    async def model_info() -> ModelInfoResponse:
        return ModelInfoResponse(
            model_loaded=service.is_loaded,
            model_source=service.model_source,
            model_name=service.metadata.get("model_name"),
            model_version=service.metadata.get("model_version"),
            mlflow_run_id=service.metadata.get("mlflow_run_id"),
            mlflow_experiment_name=service.metadata.get("mlflow_experiment_name"),
            trained_at=service.metadata.get("trained_at"),
            metrics=service.metadata.get("metrics", {}),
            feature_count=len(service.metadata.get("feature_columns", [])),
            top_features=service.metadata.get("top_features", []),
        )

    @app.post("/model/reload", tags=["Model"])
    async def reload_model() -> Dict[str, Any]:
        loaded = service.load_model()
        metrics.model_loaded.set(1.0 if loaded else 0.0)
        if not loaded:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Failed to reload model artifact. Ensure model file exists.",
            )
        return {
            "status": "reloaded",
            "model_name": service.metadata.get("model_name"),
            "mlflow_run_id": service.metadata.get("mlflow_run_id"),
            "timestamp": _utc_now_iso(),
        }

    @app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
    async def predict(payload: HouseFeaturesInput) -> PredictionResponse:
        req_id = get_request_id() or uuid.uuid4().hex
        start = time.perf_counter()

        log_prediction_event(
            logger,
            stage="request_received",
            message="Received single house price prediction request",
            endpoint="/predict",
            overall_qual=payload.OverallQual,
            gr_liv_area=payload.GrLivArea,
            year_built=payload.YearBuilt,
            neighborhood=payload.Neighborhood,
        )

        predictions = service.predict_records([payload.to_feature_dict()])
        predicted_price = predictions[0]
        latency_sec = time.perf_counter() - start
        latency_ms = round(latency_sec * 1000, 2)

        metrics.prediction_requests_total.labels(
            endpoint="/predict", status="success"
        ).inc()
        metrics.prediction_latency_seconds.labels(endpoint="/predict").observe(
            latency_sec
        )
        metrics.predicted_price_dollars.observe(predicted_price)

        log_prediction_event(
            logger,
            stage="request_completed",
            message="Completed single house price prediction",
            endpoint="/predict",
            predicted_price=predicted_price,
            latency_ms=latency_ms,
            model_name=service.metadata.get("model_name", "unknown"),
            mlflow_run_id=service.metadata.get("mlflow_run_id"),
        )

        return PredictionResponse(
            request_id=req_id,
            predicted_price=predicted_price,
            model_name=service.metadata.get("model_name", "unknown"),
            model_version=service.metadata.get(
                "model_version", app_config.project.version
            ),
            mlflow_run_id=service.metadata.get("mlflow_run_id"),
            latency_ms=latency_ms,
            timestamp=_utc_now_iso(),
        )

    @app.post(
        "/predict/batch",
        response_model=BatchPredictionResponse,
        tags=["Prediction"],
    )
    async def predict_batch(
        payload: BatchPredictionRequest,
    ) -> BatchPredictionResponse:
        req_id = get_request_id() or uuid.uuid4().hex
        batch_size = len(payload.items)

        if batch_size > app_config.api.max_batch_size:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Batch size {batch_size} exceeds configured limit "
                    f"({app_config.api.max_batch_size})."
                ),
            )

        start = time.perf_counter()
        log_prediction_event(
            logger,
            stage="batch_request_received",
            message=f"Received batch prediction request for {batch_size} houses",
            endpoint="/predict/batch",
            batch_size=batch_size,
        )

        records = [item.to_feature_dict() for item in payload.items]
        predictions = service.predict_records(records)
        latency_sec = time.perf_counter() - start
        latency_ms = round(latency_sec * 1000, 2)

        summary = BatchSummary(
            min_price=round(float(min(predictions)), 2),
            max_price=round(float(max(predictions)), 2),
            mean_price=round(float(np.mean(predictions)), 2),
        )

        metrics.prediction_requests_total.labels(
            endpoint="/predict/batch", status="success"
        ).inc()
        metrics.prediction_latency_seconds.labels(endpoint="/predict/batch").observe(
            latency_sec
        )
        for price in predictions:
            metrics.predicted_price_dollars.observe(price)

        log_prediction_event(
            logger,
            stage="batch_request_completed",
            message=f"Completed batch prediction for {batch_size} houses",
            endpoint="/predict/batch",
            batch_size=batch_size,
            min_price=summary.min_price,
            max_price=summary.max_price,
            mean_price=summary.mean_price,
            latency_ms=latency_ms,
            model_name=service.metadata.get("model_name", "unknown"),
        )

        return BatchPredictionResponse(
            request_id=req_id,
            count=batch_size,
            predictions=predictions,
            summary=summary,
            model_name=service.metadata.get("model_name", "unknown"),
            model_version=service.metadata.get(
                "model_version", app_config.project.version
            ),
            mlflow_run_id=service.metadata.get("mlflow_run_id"),
            latency_ms=latency_ms,
            timestamp=_utc_now_iso(),
        )

    @app.get("/metrics", tags=["Monitoring"])
    async def prometheus_metrics() -> Response:
        metrics.refresh_system_gauges()
        metrics.model_loaded.set(1.0 if service.is_loaded else 0.0)
        return Response(
            content=generate_latest(metrics.registry),
            media_type=CONTENT_TYPE_LATEST,
        )

    return app


app = create_app()

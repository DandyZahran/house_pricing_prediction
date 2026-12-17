"""Unit tests for structured JSON logging and system performance metrics."""

from __future__ import annotations

import json
from pathlib import Path

from src.utils.logger import (
    collect_system_metrics,
    log_prediction_event,
    log_preprocessing_event,
    log_system_metrics,
    log_training_event,
    reset_request_id,
    set_request_id,
    setup_logger,
)


def test_structured_json_file_logging_events(tmp_path: Path) -> None:
    log_file = tmp_path / "structured.jsonl"
    logger = setup_logger(
        "test.structured.logger",
        level="INFO",
        log_file=log_file,
        json_format=True,
    )

    token = set_request_id("req-abc-999")
    try:
        log_preprocessing_event(
            logger,
            stage="transform",
            message="Preprocessed data",
            rows=100,
        )
        log_training_event(
            logger,
            stage="fit_complete",
            message="Trained model",
            val_rmse=24500.5,
        )
        log_prediction_event(
            logger,
            stage="completed",
            message="Predicted price",
            predicted_price=215000.0,
        )
        log_system_metrics(logger, extra={"service": "unit-test"})
    finally:
        reset_request_id(token)

    for handler in logger.handlers:
        handler.flush()

    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 4

    parsed = [json.loads(line) for line in lines]
    events = [entry["event"] for entry in parsed]
    assert events == [
        "preprocessing.transform",
        "training.fit_complete",
        "prediction.completed",
        "system.performance_metrics",
    ]
    for entry in parsed:
        assert entry["request_id"] == "req-abc-999"
        assert "timestamp" in entry
        assert "context" in entry

    assert parsed[3]["context"]["service"] == "unit-test"
    assert "cpu_percent" in parsed[3]["context"]


def test_collect_system_metrics_fields() -> None:
    metrics = collect_system_metrics()
    expected_keys = {
        "uptime_sec",
        "active_threads",
        "python_version",
        "platform",
        "cpu_percent",
        "memory_percent",
        "memory_available_mb",
        "process_rss_mb",
        "process_rss_bytes",
        "disk_usage_percent",
    }
    assert expected_keys.issubset(metrics.keys())
    assert metrics["uptime_sec"] >= 0.0
    assert metrics["active_threads"] >= 1

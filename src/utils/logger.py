"""Structured JSON logging and system performance metrics utilities."""

from __future__ import annotations

import contextvars
import json
import logging
import os
import platform
import sys
import threading
import time
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Dict, Optional

try:
    import psutil
except ImportError:  # pragma: no cover - fallback when psutil is unavailable
    psutil = None


# Context variable storing the active correlation / request ID across async calls
request_id_ctx: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "request_id", default=None
)

_PROCESS_START_TIME = time.monotonic()


def set_request_id(request_id: Optional[str]) -> contextvars.Token:
    """Bind a request correlation ID to the current execution context."""
    return request_id_ctx.set(request_id)


def reset_request_id(token: contextvars.Token) -> None:
    """Reset the request correlation ID using the token from set_request_id."""
    request_id_ctx.reset(token)


def get_request_id() -> Optional[str]:
    """Return the active request correlation ID if present."""
    return request_id_ctx.get()


class JSONFormatter(logging.Formatter):
    """Formats log records as single-line structured JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        log_payload: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": getattr(record, "event", "general"),
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
            "pid": os.getpid(),
        }

        req_id = getattr(record, "request_id", None) or get_request_id()
        if req_id:
            log_payload["request_id"] = req_id

        context = getattr(record, "context", None)
        if context is not None:
            log_payload["context"] = context

        if record.exc_info:
            log_payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(log_payload, default=str, ensure_ascii=False)


class PlainTextFormatter(logging.Formatter):
    """Human-readable fallback formatter including structured context."""

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        event = getattr(record, "event", "general")
        req_id = getattr(record, "request_id", None) or get_request_id()
        context = getattr(record, "context", None)

        parts = [f"{ts} | {record.levelname:<8} | {record.name} | event={event}"]
        if req_id:
            parts.append(f"request_id={req_id}")
        parts.append(record.getMessage())
        if context:
            parts.append(f"context={json.dumps(context, default=str)}")
        line = " | ".join(parts)
        if record.exc_info:
            line += "\n" + self.formatException(record.exc_info)
        return line


def setup_logger(
    name: str,
    level: str = "INFO",
    log_file: Optional[str | Path] = None,
    json_format: bool = True,
    max_bytes: int = 10 * 1024 * 1024,
    backup_count: int = 5,
) -> logging.Logger:
    """Create or reconfigure a structured logger with console and optional file output."""
    logger = logging.getLogger(name)
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)
    logger.propagate = False

    formatter: logging.Formatter = (
        JSONFormatter() if json_format else PlainTextFormatter()
    )

    # Clear existing handlers to avoid duplicate emissions on reconfiguration
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            filename=str(log_path),
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def log_structured(
    logger: logging.Logger,
    level: int,
    event: str,
    message: str,
    context: Optional[Dict[str, Any]] = None,
    exc_info: bool = False,
) -> None:
    """Emit a structured log record with explicit event name and context payload."""
    logger.log(
        level,
        message,
        extra={
            "event": event,
            "context": context or {},
            "request_id": get_request_id(),
        },
        exc_info=exc_info,
    )


def log_preprocessing_event(
    logger: logging.Logger,
    stage: str,
    message: str,
    **metrics: Any,
) -> None:
    """Log a structured data preprocessing lifecycle event."""
    log_structured(
        logger=logger,
        level=logging.INFO,
        event=f"preprocessing.{stage}",
        message=message,
        context=metrics,
    )


def log_training_event(
    logger: logging.Logger,
    stage: str,
    message: str,
    level: int = logging.INFO,
    **metrics: Any,
) -> None:
    """Log a structured model training lifecycle event."""
    log_structured(
        logger=logger,
        level=level,
        event=f"training.{stage}",
        message=message,
        context=metrics,
    )


def log_prediction_event(
    logger: logging.Logger,
    stage: str,
    message: str,
    level: int = logging.INFO,
    **metrics: Any,
) -> None:
    """Log a structured prediction request/response event."""
    log_structured(
        logger=logger,
        level=level,
        event=f"prediction.{stage}",
        message=message,
        context=metrics,
    )


def collect_system_metrics() -> Dict[str, Any]:
    """Collect host and process system performance metrics."""
    uptime_sec = round(time.monotonic() - _PROCESS_START_TIME, 2)
    metrics: Dict[str, Any] = {
        "uptime_sec": uptime_sec,
        "active_threads": threading.active_count(),
        "python_version": platform.python_version(),
        "platform": platform.system(),
    }

    if psutil is not None:
        process = psutil.Process(os.getpid())
        virtual_mem = psutil.virtual_memory()
        disk = psutil.disk_usage(os.getcwd())
        mem_info = process.memory_info()

        metrics.update(
            {
                "cpu_percent": round(psutil.cpu_percent(interval=None), 2),
                "memory_percent": round(virtual_mem.percent, 2),
                "memory_available_mb": round(virtual_mem.available / (1024 * 1024), 2),
                "process_rss_mb": round(mem_info.rss / (1024 * 1024), 2),
                "process_rss_bytes": int(mem_info.rss),
                "disk_usage_percent": round(disk.percent, 2),
            }
        )
    else:  # pragma: no cover
        metrics.update(
            {
                "cpu_percent": 0.0,
                "memory_percent": 0.0,
                "memory_available_mb": 0.0,
                "process_rss_mb": 0.0,
                "process_rss_bytes": 0,
                "disk_usage_percent": 0.0,
            }
        )

    return metrics


def log_system_metrics(
    logger: logging.Logger,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Collect and emit a structured system performance metrics log event."""
    metrics = collect_system_metrics()
    if extra:
        metrics.update(extra)

    log_structured(
        logger=logger,
        level=logging.INFO,
        event="system.performance_metrics",
        message="System performance metrics snapshot",
        context=metrics,
    )
    return metrics

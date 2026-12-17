"""Training orchestration, evaluation, MLflow experiment tracking, and artifact persistence."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models.signature import infer_signature
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

from src.data.data_loader import HousePriceDataLoader
from src.data.data_preprocessor import remove_training_outliers
from src.models.model import HousePriceModelFactory, extract_feature_importances
from src.utils.config import AppConfig, load_config
from src.utils.logger import log_system_metrics, log_training_event, setup_logger


@dataclass
class TrainingResult:
    """Container holding results for a single trained candidate model."""

    model_name: str
    pipeline: Pipeline
    metrics: Dict[str, float]
    params: Dict[str, Any]
    mlflow_run_id: str
    mlflow_experiment_name: str
    training_duration_sec: float
    top_features: List[Dict[str, Any]]


def evaluate_regression_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    prefix: str = "",
) -> Dict[str, float]:
    """Calculate RMSE, MAE, R2, RMSLE, and MAPE for regression predictions."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    y_p_clipped = np.clip(y_p, a_min=0.0, a_max=None)

    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
    mae = float(mean_absolute_error(y_t, y_p))
    r2 = float(r2_score(y_t, y_p))
    rmsle = float(
        np.sqrt(mean_squared_error(np.log1p(np.clip(y_t, 0.0, None)), np.log1p(y_p_clipped)))
    )
    non_zero = np.where(y_t == 0, 1e-8, y_t)
    mape = float(np.mean(np.abs((y_t - y_p) / non_zero)) * 100.0)

    p = f"{prefix}_" if prefix else ""
    return {
        f"{p}rmse": round(rmse, 4),
        f"{p}mae": round(mae, 4),
        f"{p}r2": round(r2, 6),
        f"{p}rmsle": round(rmsle, 6),
        f"{p}mape": round(mape, 4),
    }


def _normalize_tracking_uri(uri: str, config: AppConfig) -> str:
    """Convert relative local `file:./...` MLflow URIs into cross-platform file URIs."""
    if uri.startswith("file:./") or uri.startswith("file:.\\"):
        rel = uri[len("file:./") :]
        abs_path = config.resolve_path(rel).resolve()
        abs_path.mkdir(parents=True, exist_ok=True)
        return abs_path.as_uri()
    if "://" not in uri and not uri.startswith("file:"):
        abs_path = config.resolve_path(uri).resolve()
        abs_path.mkdir(parents=True, exist_ok=True)
        return abs_path.as_uri()
    return uri


class HousePriceTrainer:
    """Orchestrates multi-model training, cross-validation, MLflow tracking, and export."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.config = config or load_config()
        if logger is not None:
            self.logger = logger
        else:
            log_path = (
                self.config.resolve_path(self.config.logging.log_dir)
                / self.config.logging.training_log_file
            )
            self.logger = setup_logger(
                "house_price.training",
                level=self.config.logging.level,
                log_file=log_path,
                json_format=self.config.logging.json_format,
            )

        self.tracking_uri = _normalize_tracking_uri(
            self.config.mlflow.tracking_uri, self.config
        )
        self._configure_mlflow()

    def _configure_mlflow(self) -> None:
        mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_experiment(self.config.mlflow.experiment_name)
        log_training_event(
            self.logger,
            stage="mlflow_configured",
            message="Configured MLflow tracking URI and experiment",
            tracking_uri=self.tracking_uri,
            experiment_name=self.config.mlflow.experiment_name,
        )

    def _supports_model_registry(self) -> bool:
        return self.tracking_uri.startswith(
            ("http://", "https://", "sqlite://", "postgresql://", "mysql://", "mssql://")
        )

    def _log_model_to_mlflow(
        self,
        pipeline: Pipeline,
        X_sample: pd.DataFrame,
        y_pred_sample: np.ndarray,
    ) -> None:
        """Log fitted sklearn pipeline as an MLflow artifact with signature."""
        input_example = X_sample.head(3).copy()
        signature = infer_signature(input_example, y_pred_sample[: len(input_example)])

        registered_name = (
            self.config.mlflow.registered_model_name
            if self._supports_model_registry()
            else None
        )

        try:
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                artifact_path="model",
                signature=signature,
                input_example=input_example,
                registered_model_name=registered_name,
            )
        except Exception as exc:
            # Graceful fallback if registry isn't enabled on tracking backend
            log_training_event(
                self.logger,
                stage="mlflow_model_log_fallback",
                message=f"Retrying MLflow model logging without registry: {exc}",
                level=logging.WARNING,
                error=str(exc),
            )
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                artifact_path="model",
                signature=signature,
            )

    def train_single_model(
        self,
        model_name: str,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        model_params: Optional[Dict[str, Any]] = None,
        run_name: Optional[str] = None,
    ) -> TrainingResult:
        """Train, cross-validate, evaluate, and track a single model run in MLflow."""
        start = time.perf_counter()
        params = dict(
            model_params
            if model_params is not None
            else self.config.models.candidates.get(model_name, {})
        )

        log_training_event(
            self.logger,
            stage="model_training_start",
            message=f"Starting training for model '{model_name}'",
            model_name=model_name,
            train_rows=int(len(X_train)),
            val_rows=int(len(X_val)),
            params=params,
        )

        # Remove extreme outliers strictly on training partition (never validation)
        X_train_clean, y_train_clean = remove_training_outliers(
            X_train,
            y_train,
            self.config.preprocessing,
            logger=self.logger,
        )

        # Build pipeline (disable noisy per-fold preprocessing logs during CV)
        cv_pipeline = HousePriceModelFactory.build_pipeline(
            model_name=model_name,
            model_params=params,
            preprocessing_config=self.config.preprocessing,
            enable_logging=False,
        )

        n_splits = max(2, min(self.config.models.cv_folds, len(X_train_clean)))
        cv_scores = cross_val_score(
            cv_pipeline,
            X_train_clean,
            y_train_clean,
            cv=n_splits,
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
        )
        cv_rmse_values = -cv_scores
        cv_rmse_mean = round(float(np.mean(cv_rmse_values)), 4)
        cv_rmse_std = round(float(np.std(cv_rmse_values)), 4)

        log_training_event(
            self.logger,
            stage="cross_validation_complete",
            message=f"Completed {n_splits}-fold cross-validation for '{model_name}'",
            model_name=model_name,
            cv_folds=n_splits,
            cv_rmse_mean=cv_rmse_mean,
            cv_rmse_std=cv_rmse_std,
        )

        # Fit final model pipeline with structured preprocessing logging enabled
        pipeline = HousePriceModelFactory.build_pipeline(
            model_name=model_name,
            model_params=params,
            preprocessing_config=self.config.preprocessing,
            enable_logging=True,
        )
        pipeline.fit(X_train_clean, y_train_clean)

        train_preds = pipeline.predict(X_train_clean)
        val_preds = pipeline.predict(X_val)

        train_metrics = evaluate_regression_metrics(
            y_train_clean, train_preds, prefix="train"
        )
        val_metrics = evaluate_regression_metrics(y_val, val_preds, prefix="val")

        duration_sec = round(time.perf_counter() - start, 3)
        all_metrics: Dict[str, float] = {
            **train_metrics,
            **val_metrics,
            "cv_rmse_mean": cv_rmse_mean,
            "cv_rmse_std": cv_rmse_std,
            "training_duration_sec": duration_sec,
        }

        top_features = extract_feature_importances(pipeline, top_n=25)

        effective_run_name = (
            run_name
            or f"{model_name}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        )

        with mlflow.start_run(run_name=effective_run_name) as active_run:
            run_id = active_run.info.run_id

            mlflow.set_tags(
                {
                    "model_name": model_name,
                    "project": self.config.project.name,
                    "dataset": "kaggle_house_prices",
                    "log_transform_target": str(
                        self.config.preprocessing.log_transform_target
                    ),
                }
            )

            logged_params: Dict[str, Any] = {
                "model_name": model_name,
                "test_size": self.config.data.test_size,
                "random_state": self.config.data.random_state,
                "cv_folds": n_splits,
                "log_transform_target": self.config.preprocessing.log_transform_target,
                "create_engineered_features": self.config.preprocessing.create_engineered_features,
                "remove_training_outliers": self.config.preprocessing.remove_training_outliers,
                "train_rows": int(len(X_train_clean)),
                "val_rows": int(len(X_val)),
                "raw_feature_count": int(X_train_clean.shape[1]),
            }
            for k, v in params.items():
                logged_params[f"hp_{k}"] = v

            mlflow.log_params(logged_params)
            mlflow.log_metrics(all_metrics)

            # Log evaluation & feature importance JSON reports as MLflow artifacts
            evaluation_report = {
                "model_name": model_name,
                "mlflow_run_id": run_id,
                "metrics": all_metrics,
                "params": params,
                "top_features": top_features[:15],
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }
            mlflow.log_dict(evaluation_report, "reports/evaluation_report.json")
            if top_features:
                mlflow.log_dict(
                    {"top_features": top_features},
                    "reports/feature_importances.json",
                )

            if self.config.mlflow.log_model_artifact:
                self._log_model_to_mlflow(pipeline, X_val, val_preds)

        log_training_event(
            self.logger,
            stage="model_training_complete",
            message=f"Finished training '{model_name}' (val_rmse={val_metrics['val_rmse']:.2f}, val_r2={val_metrics['val_r2']:.4f})",
            model_name=model_name,
            mlflow_run_id=run_id,
            metrics=all_metrics,
            duration_sec=duration_sec,
        )
        log_system_metrics(self.logger, extra={"phase": "post_training", "model_name": model_name})

        return TrainingResult(
            model_name=model_name,
            pipeline=pipeline,
            metrics=all_metrics,
            params=params,
            mlflow_run_id=run_id,
            mlflow_experiment_name=self.config.mlflow.experiment_name,
            training_duration_sec=duration_sec,
            top_features=top_features,
        )

    def save_best_model(
        self,
        result: TrainingResult,
        output_dir: Optional[str | Path] = None,
    ) -> Tuple[Path, Path]:
        """Persist the winning model pipeline (.joblib) and metadata (.json) to disk."""
        artifacts_dir = Path(
            output_dir or self.config.resolve_path(self.config.artifacts.model_dir)
        )
        artifacts_dir.mkdir(parents=True, exist_ok=True)

        model_path = artifacts_dir / self.config.artifacts.model_filename
        metadata_path = artifacts_dir / self.config.artifacts.metadata_filename

        joblib.dump(result.pipeline, model_path)

        feat_eng = result.pipeline.named_steps["preprocessor"].named_steps[
            "feature_engineer"
        ]
        metadata = {
            "project_name": self.config.project.name,
            "model_name": result.model_name,
            "model_version": self.config.project.version,
            "mlflow_run_id": result.mlflow_run_id,
            "mlflow_experiment_name": result.mlflow_experiment_name,
            "mlflow_tracking_uri": self.tracking_uri,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "training_duration_sec": result.training_duration_sec,
            "metrics": result.metrics,
            "params": result.params,
            "feature_columns": getattr(feat_eng, "input_columns_", []),
            "numeric_features": getattr(feat_eng, "numeric_columns_", []),
            "categorical_features": getattr(feat_eng, "categorical_columns_", []),
            "top_features": result.top_features[:15],
        }

        with metadata_path.open("w", encoding="utf-8") as fh:
            json.dump(metadata, fh, indent=2, ensure_ascii=False)

        log_training_event(
            self.logger,
            stage="model_artifact_saved",
            message=f"Saved best model '{result.model_name}' to {model_path}",
            model_name=result.model_name,
            mlflow_run_id=result.mlflow_run_id,
            model_path=str(model_path),
            metadata_path=str(metadata_path),
            model_size_kb=round(model_path.stat().st_size / 1024, 2),
        )
        return model_path, metadata_path

    def train_and_select_best(
        self,
        df: pd.DataFrame,
        model_names: Optional[List[str]] = None,
        save_best: bool = True,
        output_dir: Optional[str | Path] = None,
    ) -> Tuple[TrainingResult, List[TrainingResult]]:
        """Run full training workflow across candidate models and persist the best model."""
        loader = HousePriceDataLoader(config=self.config, logger=self.logger)
        loader.validate_dataframe(df, require_target=True)
        X_train, X_val, y_train, y_val = loader.train_val_split(df)

        available = set(HousePriceModelFactory.available_models())
        requested = model_names or list(self.config.models.candidates.keys())
        candidates = [m for m in requested if m in available]

        if not candidates:
            raise ValueError(
                f"No valid models to train. Requested={requested}, Available={sorted(available)}"
            )

        log_training_event(
            self.logger,
            stage="experiment_batch_start",
            message=f"Running training comparison for models: {candidates}",
            candidates=candidates,
            total_rows=int(len(df)),
        )

        results: List[TrainingResult] = []
        for model_name in candidates:
            result = self.train_single_model(
                model_name=model_name,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
            )
            results.append(result)

        best_result = min(results, key=lambda r: r.metrics["val_rmse"])

        log_training_event(
            self.logger,
            stage="model_selection_complete",
            message=f"Selected best model '{best_result.model_name}' with val_rmse={best_result.metrics['val_rmse']:.2f}",
            best_model=best_result.model_name,
            best_val_rmse=best_result.metrics["val_rmse"],
            best_val_mae=best_result.metrics["val_mae"],
            best_val_r2=best_result.metrics["val_r2"],
            best_mlflow_run_id=best_result.mlflow_run_id,
            comparison={r.model_name: r.metrics["val_rmse"] for r in results},
        )

        if save_best:
            self.save_best_model(best_result, output_dir=output_dir)

        return best_result, results

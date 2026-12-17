"""Unit tests for model factory, evaluation metrics, and MLflow trainer."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import pytest

from src.models.model import (
    HousePriceModelFactory,
    UnsupportedModelError,
    extract_feature_importances,
)
from src.models.trainer import HousePriceTrainer, evaluate_regression_metrics
from src.utils.config import AppConfig


def test_model_factory_builds_supported_models() -> None:
    for name in ("ridge", "random_forest", "gradient_boosting"):
        pipe = HousePriceModelFactory.build_pipeline(name, enable_logging=False)
        assert "preprocessor" in pipe.named_steps
        assert "regressor" in pipe.named_steps

    with pytest.raises(UnsupportedModelError):
        HousePriceModelFactory.build_pipeline("non_existent_model")


def test_evaluate_regression_metrics_exact() -> None:
    y_true = np.array([100000.0, 200000.0, 300000.0])
    y_pred = np.array([110000.0, 190000.0, 300000.0])

    metrics = evaluate_regression_metrics(y_true, y_pred, prefix="val")
    assert set(metrics.keys()) == {"val_rmse", "val_mae", "val_r2", "val_rmsle", "val_mape"}
    assert metrics["val_rmse"] == pytest.approx(np.sqrt((10000**2 + 10000**2) / 3), rel=1e-3)
    assert metrics["val_mae"] == pytest.approx(20000 / 3, rel=1e-3)
    assert metrics["val_r2"] > 0.95
    assert metrics["val_rmsle"] >= 0.0


def test_trainer_logs_mlflow_and_saves_best_model(
    sample_df: pd.DataFrame,
    isolated_config: AppConfig,
) -> None:
    trainer = HousePriceTrainer(config=isolated_config)
    best_result, all_results = trainer.train_and_select_best(
        df=sample_df,
        model_names=["ridge", "random_forest"],
        save_best=True,
    )

    assert len(all_results) == 2
    assert best_result.metrics["val_rmse"] == min(r.metrics["val_rmse"] for r in all_results)
    assert best_result.metrics["val_r2"] > 0.5

    # Verify artifacts saved locally
    model_path = Path(isolated_config.artifacts.model_path)
    metadata_path = Path(isolated_config.artifacts.metadata_path)
    assert model_path.exists()
    assert metadata_path.exists()

    with metadata_path.open("r", encoding="utf-8") as fh:
        metadata = json.load(fh)
    assert metadata["model_name"] == best_result.model_name
    assert metadata["mlflow_run_id"] == best_result.mlflow_run_id
    assert "val_rmse" in metadata["metrics"]

    # Verify saved joblib model predicts realistic positive USD values directly
    loaded_pipeline = joblib.load(model_path)
    sample_features = sample_df.drop(columns=["Id", "SalePrice"]).head(5)
    preds = loaded_pipeline.predict(sample_features)
    assert preds.shape == (5,)
    assert np.all(preds > 10000.0)

    # Verify feature importances extraction
    top_features = extract_feature_importances(loaded_pipeline, top_n=10)
    assert len(top_features) > 0
    assert "feature" in top_features[0] and "importance" in top_features[0]

    # Verify MLflow recorded parameters and metrics
    mlflow.set_tracking_uri(isolated_config.mlflow.tracking_uri)
    run = mlflow.get_run(best_result.mlflow_run_id)
    assert run.data.params["model_name"] == best_result.model_name
    assert "val_rmse" in run.data.metrics
    assert "val_mae" in run.data.metrics
    assert "val_r2" in run.data.metrics

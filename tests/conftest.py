"""Shared pytest fixtures for data, training, MLflow, and FastAPI tests."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd
import pytest

from src.data.data_loader import create_sample_dataset
from src.models.trainer import HousePriceTrainer, TrainingResult
from src.utils.config import AppConfig


@pytest.fixture(scope="session")
def sample_df() -> pd.DataFrame:
    """Reusable synthetic dataset matching Kaggle House Prices schema."""
    return create_sample_dataset(n_rows=180, random_state=42)


@pytest.fixture()
def isolated_config(tmp_path: Path) -> AppConfig:
    """AppConfig isolated to a temporary directory for clean side-effect-free tests."""
    config = AppConfig()
    config.data.raw_train_path = str(tmp_path / "data" / "train.csv")
    config.data.raw_test_path = str(tmp_path / "data" / "test.csv")
    config.mlflow.tracking_uri = (tmp_path / "mlruns").resolve().as_uri()
    config.mlflow.experiment_name = "test-house-price-experiment"
    config.mlflow.log_model_artifact = True
    config.artifacts.model_dir = str(tmp_path / "artifacts")
    config.logging.log_dir = str(tmp_path / "logs")
    config.models.cv_folds = 3
    config.models.candidates = {
        "ridge": {"alpha": 10.0, "random_state": 42},
        "random_forest": {
            "n_estimators": 25,
            "max_depth": 6,
            "random_state": 42,
            "n_jobs": 1,
        },
    }
    return config


@pytest.fixture()
def trained_setup(
    sample_df: pd.DataFrame,
    isolated_config: AppConfig,
) -> Tuple[AppConfig, TrainingResult]:
    """Train a fast Ridge model and save artifacts into isolated_config paths."""
    trainer = HousePriceTrainer(config=isolated_config)
    best, _ = trainer.train_and_select_best(
        df=sample_df,
        model_names=["ridge"],
        save_best=True,
    )
    return isolated_config, best

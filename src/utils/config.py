"""Configuration management for the House Price Prediction MLOps pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


@dataclass
class ProjectConfig:
    name: str = "house-price-prediction"
    version: str = "1.0.0"
    description: str = "End-to-end MLOps pipeline for House Price Prediction"


@dataclass
class DataConfig:
    raw_train_path: str = "data/raw/train.csv"
    raw_test_path: str = "data/raw/test.csv"
    target_column: str = "SalePrice"
    id_column: str = "Id"
    test_size: float = 0.2
    random_state: int = 42
    openml_data_id: int = 42165


@dataclass
class PreprocessingConfig:
    log_transform_target: bool = True
    remove_training_outliers: bool = True
    outlier_grlivarea_threshold: float = 4000.0
    outlier_saleprice_threshold: float = 300000.0
    create_engineered_features: bool = True
    none_fill_categorical_cols: List[str] = field(
        default_factory=lambda: [
            "Alley",
            "BsmtQual",
            "BsmtCond",
            "BsmtExposure",
            "BsmtFinType1",
            "BsmtFinType2",
            "FireplaceQu",
            "GarageType",
            "GarageFinish",
            "GarageQual",
            "GarageCond",
            "PoolQC",
            "Fence",
            "MiscFeature",
            "MasVnrType",
        ]
    )
    zero_fill_numeric_cols: List[str] = field(
        default_factory=lambda: [
            "MasVnrArea",
            "BsmtFinSF1",
            "BsmtFinSF2",
            "BsmtUnfSF",
            "TotalBsmtSF",
            "BsmtFullBath",
            "BsmtHalfBath",
            "GarageYrBlt",
            "GarageCars",
            "GarageArea",
        ]
    )


@dataclass
class ModelsConfig:
    cv_folds: int = 5
    default_model: str = "gradient_boosting"
    candidates: Dict[str, Dict[str, Any]] = field(
        default_factory=lambda: {
            "ridge": {"alpha": 15.0, "random_state": 42},
            "random_forest": {
                "n_estimators": 200,
                "max_depth": 15,
                "min_samples_split": 5,
                "min_samples_leaf": 2,
                "random_state": 42,
                "n_jobs": -1,
            },
            "gradient_boosting": {
                "n_estimators": 300,
                "learning_rate": 0.05,
                "max_depth": 4,
                "subsample": 0.8,
                "min_samples_split": 5,
                "min_samples_leaf": 3,
                "random_state": 42,
            },
        }
    )


@dataclass
class MLflowConfig:
    tracking_uri: str = "file:./mlruns"
    experiment_name: str = "house-price-prediction"
    registered_model_name: str = "house-price-regressor"
    log_model_artifact: bool = True


@dataclass
class ArtifactsConfig:
    model_dir: str = "artifacts"
    model_filename: str = "best_model.joblib"
    metadata_filename: str = "model_metadata.json"

    @property
    def model_path(self) -> Path:
        return Path(self.model_dir) / self.model_filename

    @property
    def metadata_path(self) -> Path:
        return Path(self.model_dir) / self.metadata_filename


@dataclass
class LoggingConfig:
    level: str = "INFO"
    log_dir: str = "logs"
    app_log_file: str = "app.jsonl"
    training_log_file: str = "training.jsonl"
    json_format: bool = True
    system_metrics_interval_sec: int = 30


@dataclass
class APIConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    title: str = "House Price Prediction MLOps API"
    version: str = "1.0.0"
    max_batch_size: int = 500
    model_source: str = "local"


@dataclass
class AppConfig:
    project: ProjectConfig = field(default_factory=ProjectConfig)
    data: DataConfig = field(default_factory=DataConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    models: ModelsConfig = field(default_factory=ModelsConfig)
    mlflow: MLflowConfig = field(default_factory=MLflowConfig)
    artifacts: ArtifactsConfig = field(default_factory=ArtifactsConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    api: APIConfig = field(default_factory=APIConfig)

    def resolve_path(self, relative_or_absolute: str | Path) -> Path:
        """Resolve a config path relative to the project root if not absolute."""
        path = Path(relative_or_absolute)
        if path.is_absolute():
            return path
        return PROJECT_ROOT / path


def _build_section(cls: type, raw: Optional[Dict[str, Any]]) -> Any:
    if not raw:
        return cls()
    valid_keys = set(cls.__dataclass_fields__.keys())
    filtered = {k: v for k, v in raw.items() if k in valid_keys}
    return cls(**filtered)


def load_config(config_path: Optional[str | Path] = None) -> AppConfig:
    """Load YAML configuration and apply environment variable overrides.

    Supported environment variable overrides:
      - CONFIG_PATH
      - MLFLOW_TRACKING_URI
      - MLFLOW_EXPERIMENT_NAME
      - MLFLOW_REGISTERED_MODEL_NAME
      - ARTIFACTS_DIR
      - MODEL_FILENAME
      - MODEL_SOURCE
      - LOG_LEVEL
      - LOG_DIR
      - API_HOST
      - API_PORT
    """
    resolved_path = Path(
        config_path or os.getenv("CONFIG_PATH") or DEFAULT_CONFIG_PATH
    )

    raw_data: Dict[str, Any] = {}
    if resolved_path.exists():
        with resolved_path.open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh)
            if isinstance(loaded, dict):
                raw_data = loaded

    config = AppConfig(
        project=_build_section(ProjectConfig, raw_data.get("project")),
        data=_build_section(DataConfig, raw_data.get("data")),
        preprocessing=_build_section(
            PreprocessingConfig, raw_data.get("preprocessing")
        ),
        models=_build_section(ModelsConfig, raw_data.get("models")),
        mlflow=_build_section(MLflowConfig, raw_data.get("mlflow")),
        artifacts=_build_section(ArtifactsConfig, raw_data.get("artifacts")),
        logging=_build_section(LoggingConfig, raw_data.get("logging")),
        api=_build_section(APIConfig, raw_data.get("api")),
    )

    # Apply environment overrides
    if os.getenv("MLFLOW_TRACKING_URI"):
        config.mlflow.tracking_uri = os.environ["MLFLOW_TRACKING_URI"]
    if os.getenv("MLFLOW_EXPERIMENT_NAME"):
        config.mlflow.experiment_name = os.environ["MLFLOW_EXPERIMENT_NAME"]
    if os.getenv("MLFLOW_REGISTERED_MODEL_NAME"):
        config.mlflow.registered_model_name = os.environ["MLFLOW_REGISTERED_MODEL_NAME"]
    if os.getenv("ARTIFACTS_DIR"):
        config.artifacts.model_dir = os.environ["ARTIFACTS_DIR"]
    if os.getenv("MODEL_FILENAME"):
        config.artifacts.model_filename = os.environ["MODEL_FILENAME"]
    if os.getenv("MODEL_SOURCE"):
        config.api.model_source = os.environ["MODEL_SOURCE"]
    if os.getenv("LOG_LEVEL"):
        config.logging.level = os.environ["LOG_LEVEL"].upper()
    if os.getenv("LOG_DIR"):
        config.logging.log_dir = os.environ["LOG_DIR"]
    if os.getenv("API_HOST"):
        config.api.host = os.environ["API_HOST"]
    if os.getenv("API_PORT"):
        config.api.port = int(os.environ["API_PORT"])

    return config

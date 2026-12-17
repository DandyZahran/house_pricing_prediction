"""Unit tests for data loading, schema validation, and preprocessing pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.data_loader import (
    DataValidationError,
    HousePriceDataLoader,
    create_sample_dataset,
)
from src.data.data_preprocessor import (
    ENGINEERED_FEATURE_NAMES,
    HousePriceFeatureEngineer,
    build_preprocessor_pipeline,
    remove_training_outliers,
)
from src.utils.config import AppConfig, PreprocessingConfig


def test_load_csv_and_train_val_split(
    tmp_path: Path,
    sample_df: pd.DataFrame,
    isolated_config: AppConfig,
) -> None:
    csv_path = tmp_path / "train.csv"
    sample_df.to_csv(csv_path, index=False)

    loader = HousePriceDataLoader(config=isolated_config)
    loaded = loader.load_train_data(file_path=csv_path)

    assert loaded.shape == sample_df.shape

    X_train, X_val, y_train, y_val = loader.train_val_split(loaded)
    assert len(X_train) + len(X_val) == len(sample_df)
    assert "SalePrice" not in X_train.columns
    assert "Id" not in X_train.columns
    assert (y_train > 0).all()
    assert (y_val > 0).all()


def test_load_missing_file_raises(isolated_config: AppConfig) -> None:
    loader = HousePriceDataLoader(config=isolated_config)
    with pytest.raises(FileNotFoundError):
        loader.load_csv("non_existent_dataset.csv")


def test_validation_rejects_empty_and_bad_target(
    sample_df: pd.DataFrame,
    isolated_config: AppConfig,
) -> None:
    loader = HousePriceDataLoader(config=isolated_config)

    with pytest.raises(DataValidationError, match="empty"):
        loader.validate_dataframe(pd.DataFrame())

    bad_missing_col = sample_df.drop(columns=["GrLivArea"])
    with pytest.raises(DataValidationError, match="missing required core"):
        loader.validate_dataframe(bad_missing_col)

    bad_target = sample_df.copy()
    bad_target.loc[0, "SalePrice"] = -5000.0
    with pytest.raises(DataValidationError, match="non-positive"):
        loader.validate_dataframe(bad_target, require_target=True)


def test_remove_training_outliers() -> None:
    df = create_sample_dataset(n_rows=30, random_state=7)
    X = df.drop(columns=["Id", "SalePrice"]).copy()
    y = df["SalePrice"].copy()

    # Inject 2 classic Ames extreme outliers
    X.loc[0, "GrLivArea"] = 4800
    y.loc[0] = 180000.0
    X.loc[1, "GrLivArea"] = 5200
    y.loc[1] = 200000.0

    # High GrLivArea with high SalePrice must NOT be removed
    X.loc[2, "GrLivArea"] = 4500
    y.loc[2] = 650000.0

    X_clean, y_clean = remove_training_outliers(X, y, PreprocessingConfig())
    assert len(X_clean) == len(X) - 2
    assert len(y_clean) == len(y) - 2
    assert 2 in X_clean.index


def test_feature_engineer_creates_features_and_handles_partial_inference(
    sample_df: pd.DataFrame,
) -> None:
    X = sample_df.drop(columns=["Id", "SalePrice"])
    prep_cfg = PreprocessingConfig()
    fe = HousePriceFeatureEngineer(
        none_fill_categorical_cols=prep_cfg.none_fill_categorical_cols,
        zero_fill_numeric_cols=prep_cfg.zero_fill_numeric_cols,
        create_engineered_features=True,
        enable_logging=False,
    )

    transformed = fe.fit_transform(X)
    for col in ENGINEERED_FEATURE_NAMES:
        assert col in transformed.columns

    # Domain categorical NA must become "None"
    assert transformed["Alley"].isna().sum() == 0
    assert "None" in set(transformed["Alley"].unique())

    # Inference with partial columns + extra unknown column must align cleanly
    partial_input = pd.DataFrame(
        [
            {
                "OverallQual": 8,
                "GrLivArea": 2100,
                "YearBuilt": 2005,
                "1stFlrSF": 1200,
                "2ndFlrSF": 900,
                "TotalBsmtSF": 1000,
                "UnknownExtraFeature": 999,
            }
        ]
    )
    partial_transformed = fe.transform(partial_input)
    assert partial_transformed.shape[0] == 1
    assert "UnknownExtraFeature" not in partial_transformed.columns
    assert partial_transformed.loc[0, "TotalSF"] == pytest.approx(3100.0)


def test_full_preprocessor_outputs_clean_numeric_matrix(
    sample_df: pd.DataFrame,
) -> None:
    X = sample_df.drop(columns=["Id", "SalePrice"])
    pipeline = build_preprocessor_pipeline(PreprocessingConfig(), enable_logging=False)

    X_fit = pipeline.fit_transform(X)
    assert isinstance(X_fit, np.ndarray)
    assert X_fit.shape[0] == len(X)
    assert not np.isnan(X_fit).any()
    assert np.isfinite(X_fit).all()

    # Unseen category during inference should be safely ignored
    unseen = X.iloc[[0]].copy()
    unseen["Neighborhood"] = "BrandNewUnseenDistrict"
    X_unseen = pipeline.transform(unseen)
    assert X_unseen.shape == (1, X_fit.shape[1])
    assert not np.isnan(X_unseen).any()

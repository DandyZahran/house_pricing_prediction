"""Scikit-learn compatible preprocessing and feature engineering pipeline."""

from __future__ import annotations

import logging
import time
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from src.utils.config import PreprocessingConfig
from src.utils.logger import log_preprocessing_event, setup_logger


ENGINEERED_FEATURE_NAMES = (
    "TotalSF",
    "TotalBath",
    "TotalPorchSF",
    "HouseAge",
    "RemodAge",
    "IsRemodeled",
    "HasPool",
    "HasGarage",
    "HasBasement",
    "HasFireplace",
)


def remove_training_outliers(
    X: pd.DataFrame,
    y: pd.Series,
    config: PreprocessingConfig,
    logger: Optional[logging.Logger] = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Remove classic Ames/Kaggle extreme outliers from training data only.

    Specifically removes homes with extraordinarily large above-grade living area
    (`GrLivArea > 4000`) yet unusually low sale price (`SalePrice < 300000`).
    """
    if not config.remove_training_outliers or "GrLivArea" not in X.columns:
        return X, y

    gr_liv = pd.to_numeric(X["GrLivArea"], errors="coerce")
    outlier_mask = (gr_liv > config.outlier_grlivarea_threshold) & (
        y < config.outlier_saleprice_threshold
    )
    removed_count = int(outlier_mask.sum())

    if removed_count > 0:
        X_clean = X.loc[~outlier_mask].copy()
        y_clean = y.loc[~outlier_mask].copy()
    else:
        X_clean = X.copy()
        y_clean = y.copy()

    if logger is not None:
        log_preprocessing_event(
            logger,
            stage="outlier_filtering",
            message=f"Filtered {removed_count} extreme training outliers",
            removed_rows=removed_count,
            remaining_rows=int(len(X_clean)),
            grlivarea_threshold=config.outlier_grlivarea_threshold,
            saleprice_threshold=config.outlier_saleprice_threshold,
        )
    return X_clean, y_clean


class HousePriceFeatureEngineer(BaseEstimator, TransformerMixin):
    """Domain-aware cleaner, schema aligner, and feature engineer for House Prices.

    Guaranteed to enforce identical feature schema and dtypes across training and
    production inference, preventing training-serving skew even when optional
    fields are omitted in API requests.
    """

    def __init__(
        self,
        none_fill_categorical_cols: Optional[List[str]] = None,
        zero_fill_numeric_cols: Optional[List[str]] = None,
        create_engineered_features: bool = True,
        enable_logging: bool = True,
    ) -> None:
        self.none_fill_categorical_cols = none_fill_categorical_cols
        self.zero_fill_numeric_cols = zero_fill_numeric_cols
        self.create_engineered_features = create_engineered_features
        self.enable_logging = enable_logging

    def _get_logger(self) -> logging.Logger:
        logger = logging.getLogger("house_price.preprocessing")
        if not logger.handlers:
            logger = setup_logger("house_price.preprocessing")
        return logger

    def fit(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
    ) -> "HousePriceFeatureEngineer":
        """Learn input feature schema and numeric/categorical column partitions."""
        start = time.perf_counter()
        df = pd.DataFrame(X).copy()

        self.input_columns_: List[str] = list(df.columns)
        self.numeric_columns_: List[str] = list(
            df.select_dtypes(include=[np.number]).columns
        )
        self.categorical_columns_: List[str] = [
            col for col in self.input_columns_ if col not in self.numeric_columns_
        ]

        none_cols = self.none_fill_categorical_cols or []
        zero_cols = self.zero_fill_numeric_cols or []
        self.active_none_cols_: List[str] = [
            col for col in none_cols if col in self.categorical_columns_
        ]
        self.active_zero_cols_: List[str] = [
            col for col in zero_cols if col in self.numeric_columns_
        ]

        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        if self.enable_logging:
            log_preprocessing_event(
                self._get_logger(),
                stage="feature_engineer_fit",
                message="Fitted HousePriceFeatureEngineer schema",
                input_rows=int(df.shape[0]),
                input_columns=int(len(self.input_columns_)),
                numeric_columns=int(len(self.numeric_columns_)),
                categorical_columns=int(len(self.categorical_columns_)),
                duration_ms=duration_ms,
            )
        return self

    def _safe_numeric_series(
        self,
        df: pd.DataFrame,
        column: str,
        default: float = 0.0,
    ) -> pd.Series:
        if column not in df.columns:
            return pd.Series(default, index=df.index, dtype=float)
        return pd.to_numeric(df[column], errors="coerce").fillna(default)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Align schema, handle domain-specific NAs, and generate engineered features."""
        start = time.perf_counter()
        raw_df = pd.DataFrame(X).copy()
        missing_before = int(raw_df.isna().sum().sum())

        # Align incoming columns strictly to the schema observed during fit()
        # Build via dictionary first to avoid pandas DataFrame fragmentation warnings
        aligned_data = {}
        for col in self.input_columns_:
            if col in raw_df.columns:
                aligned_data[col] = raw_df[col]
            else:
                aligned_data[col] = pd.Series(np.nan, index=raw_df.index)

        # Coerce numeric columns and apply domain zero-fill
        for col in self.numeric_columns_:
            num_series = pd.to_numeric(aligned_data[col], errors="coerce").astype(float)
            if col in self.active_zero_cols_:
                num_series = num_series.fillna(0.0)
            aligned_data[col] = num_series

        # Coerce categorical columns cleanly to object/str without turning NaN into "nan"
        for col in self.categorical_columns_:
            series = aligned_data[col]
            non_null_mask = series.notna()
            cleaned = pd.Series(np.nan, index=raw_df.index, dtype=object)
            if non_null_mask.any():
                cleaned.loc[non_null_mask] = series.loc[non_null_mask].astype(str)
            if col in self.active_none_cols_:
                cleaned = cleaned.fillna("None")
            aligned_data[col] = cleaned

        aligned = pd.DataFrame(aligned_data, index=raw_df.index)

        engineered_added: List[str] = []
        if self.create_engineered_features:
            total_bsmt = self._safe_numeric_series(aligned, "TotalBsmtSF", 0.0)
            first_flr = self._safe_numeric_series(aligned, "1stFlrSF", 0.0)
            second_flr = self._safe_numeric_series(aligned, "2ndFlrSF", 0.0)

            full_bath = self._safe_numeric_series(aligned, "FullBath", 0.0)
            half_bath = self._safe_numeric_series(aligned, "HalfBath", 0.0)
            bsmt_full = self._safe_numeric_series(aligned, "BsmtFullBath", 0.0)
            bsmt_half = self._safe_numeric_series(aligned, "BsmtHalfBath", 0.0)

            open_porch = self._safe_numeric_series(aligned, "OpenPorchSF", 0.0)
            three_ssn = self._safe_numeric_series(aligned, "3SsnPorch", 0.0)
            enclosed = self._safe_numeric_series(aligned, "EnclosedPorch", 0.0)
            screen_porch = self._safe_numeric_series(aligned, "ScreenPorch", 0.0)
            wood_deck = self._safe_numeric_series(aligned, "WoodDeckSF", 0.0)

            yr_sold = self._safe_numeric_series(aligned, "YrSold", 2008.0)
            yr_built = self._safe_numeric_series(aligned, "YearBuilt", 1980.0)
            yr_remod = self._safe_numeric_series(aligned, "YearRemodAdd", 1980.0)

            pool_area = self._safe_numeric_series(aligned, "PoolArea", 0.0)
            garage_area = self._safe_numeric_series(aligned, "GarageArea", 0.0)
            fireplaces = self._safe_numeric_series(aligned, "Fireplaces", 0.0)

            engineered_df = pd.DataFrame(
                {
                    "TotalSF": total_bsmt + first_flr + second_flr,
                    "TotalBath": (
                        full_bath + 0.5 * half_bath + bsmt_full + 0.5 * bsmt_half
                    ),
                    "TotalPorchSF": (
                        open_porch + three_ssn + enclosed + screen_porch + wood_deck
                    ),
                    "HouseAge": (yr_sold - yr_built).clip(lower=0.0),
                    "RemodAge": (yr_sold - yr_remod).clip(lower=0.0),
                    "IsRemodeled": (yr_remod > yr_built).astype(float),
                    "HasPool": (pool_area > 0).astype(float),
                    "HasGarage": (garage_area > 0).astype(float),
                    "HasBasement": (total_bsmt > 0).astype(float),
                    "HasFireplace": (fireplaces > 0).astype(float),
                },
                index=aligned.index,
            )
            aligned = pd.concat([aligned, engineered_df], axis=1)
            engineered_added = list(ENGINEERED_FEATURE_NAMES)

        missing_after = int(aligned.isna().sum().sum())
        duration_ms = round((time.perf_counter() - start) * 1000, 2)

        if self.enable_logging:
            log_preprocessing_event(
                self._get_logger(),
                stage="feature_engineer_transform",
                message="Transformed dataset with domain cleaning and feature engineering",
                input_rows=int(raw_df.shape[0]),
                input_columns=int(raw_df.shape[1]),
                output_columns=int(aligned.shape[1]),
                engineered_features_count=len(engineered_added),
                missing_before=missing_before,
                missing_after=missing_after,
                duration_ms=duration_ms,
            )

        return aligned


def build_preprocessor_pipeline(
    config: Optional[PreprocessingConfig] = None,
    enable_logging: bool = True,
) -> Pipeline:
    """Construct the complete scikit-learn preprocessing Pipeline.

    Stages:
      1. HousePriceFeatureEngineer: schema alignment, domain-NA filling, feature engineering
      2. ColumnTransformer:
         - Numeric features: Median imputation -> RobustScaler
         - Categorical features: Most-frequent imputation -> OneHotEncoder (ignore unknowns)
    """
    prep_cfg = config or PreprocessingConfig()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_transformer,
                make_column_selector(dtype_include=np.number),
            ),
            (
                "categorical",
                categorical_transformer,
                make_column_selector(dtype_exclude=np.number),
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    preprocessor = Pipeline(
        steps=[
            (
                "feature_engineer",
                HousePriceFeatureEngineer(
                    none_fill_categorical_cols=list(
                        prep_cfg.none_fill_categorical_cols
                    ),
                    zero_fill_numeric_cols=list(prep_cfg.zero_fill_numeric_cols),
                    create_engineered_features=prep_cfg.create_engineered_features,
                    enable_logging=enable_logging,
                ),
            ),
            ("column_transformer", column_transformer),
        ]
    )
    return preprocessor

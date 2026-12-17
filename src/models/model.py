"""Model architectures and end-to-end scikit-learn pipeline factory."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.base import RegressorMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.data.data_preprocessor import build_preprocessor_pipeline
from src.utils.config import PreprocessingConfig

try:
    from xgboost import XGBRegressor

    XGBOOST_AVAILABLE = True
except ImportError:  # pragma: no cover
    XGBRegressor = None
    XGBOOST_AVAILABLE = False


class UnsupportedModelError(ValueError):
    """Raised when an unsupported or unavailable model architecture is requested."""


class HousePriceModelFactory:
    """Factory creating regression estimators and full preprocessing+model pipelines."""

    @staticmethod
    def available_models() -> List[str]:
        models = ["ridge", "random_forest", "gradient_boosting"]
        if XGBOOST_AVAILABLE:
            models.append("xgboost")
        return models

    @staticmethod
    def create_base_estimator(
        model_name: str,
        model_params: Optional[Dict[str, Any]] = None,
    ) -> RegressorMixin:
        """Instantiate an unfitted regression estimator by name."""
        name = model_name.strip().lower()
        params = dict(model_params or {})

        if name == "ridge":
            return Ridge(**params)
        if name == "random_forest":
            return RandomForestRegressor(**params)
        if name == "gradient_boosting":
            return GradientBoostingRegressor(**params)
        if name == "xgboost":
            if not XGBOOST_AVAILABLE or XGBRegressor is None:
                raise UnsupportedModelError(
                    "Model 'xgboost' requested, but package 'xgboost' is not installed."
                )
            return XGBRegressor(**params)

        raise UnsupportedModelError(
            f"Unsupported model '{model_name}'. "
            f"Available models: {HousePriceModelFactory.available_models()}"
        )

    @classmethod
    def build_pipeline(
        cls,
        model_name: str,
        model_params: Optional[Dict[str, Any]] = None,
        preprocessing_config: Optional[PreprocessingConfig] = None,
        log_transform_target: Optional[bool] = None,
        enable_logging: bool = True,
    ) -> Pipeline:
        """Build a unified preprocessing + regression Pipeline.

        When `log_transform_target` is True, the regressor is wrapped in
        `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)` so
        training optimizes log-prices while `.predict()` automatically returns
        dollar amounts without risking training-serving skew.
        """
        prep_cfg = preprocessing_config or PreprocessingConfig()
        use_log_target = (
            prep_cfg.log_transform_target
            if log_transform_target is None
            else log_transform_target
        )

        preprocessor = build_preprocessor_pipeline(
            config=prep_cfg,
            enable_logging=enable_logging,
        )
        base_estimator = cls.create_base_estimator(
            model_name=model_name,
            model_params=model_params,
        )

        if use_log_target:
            regressor: RegressorMixin = TransformedTargetRegressor(
                regressor=base_estimator,
                func=np.log1p,
                inverse_func=np.expm1,
                check_inverse=False,
            )
        else:
            regressor = base_estimator

        return Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("regressor", regressor),
            ]
        )


def extract_feature_importances(
    pipeline: Pipeline,
    top_n: int = 25,
) -> List[Dict[str, Any]]:
    """Extract top feature importances or absolute linear coefficients from a fitted pipeline."""
    try:
        preprocessor = pipeline.named_steps["preprocessor"]
        col_transformer = preprocessor.named_steps["column_transformer"]
        feature_names = list(col_transformer.get_feature_names_out())

        reg_step = pipeline.named_steps["regressor"]
        underlying = getattr(reg_step, "regressor_", reg_step)

        if hasattr(underlying, "feature_importances_"):
            scores = np.asarray(underlying.feature_importances_, dtype=float)
        elif hasattr(underlying, "coef_"):
            scores = np.abs(np.asarray(underlying.coef_, dtype=float)).ravel()
        else:
            return []

        if len(scores) != len(feature_names):
            return []

        ranked_indices = np.argsort(scores)[::-1][:top_n]
        return [
            {
                "feature": str(feature_names[idx]),
                "importance": round(float(scores[idx]), 6),
            }
            for idx in ranked_indices
        ]
    except Exception:
        return []

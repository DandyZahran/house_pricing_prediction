"""Data loading, validation, splitting, and acquisition utilities for House Prices."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.config import AppConfig, load_config
from src.utils.logger import log_preprocessing_event, setup_logger


REQUIRED_CORE_FEATURES = ("OverallQual", "GrLivArea", "YearBuilt")


class DataValidationError(ValueError):
    """Raised when loaded dataset fails schema or data integrity checks."""


class HousePriceDataLoader:
    """Handles dataset acquisition, CSV loading, validation, and train/val splitting."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.config = config or load_config()
        self.logger = logger or setup_logger(
            "house_price.data_loader",
            level=self.config.logging.level,
            json_format=self.config.logging.json_format,
        )

    def load_csv(self, file_path: str | Path) -> pd.DataFrame:
        """Load a CSV dataset from disk with timing and structured logging."""
        path = Path(file_path)
        start = time.perf_counter()

        if not path.exists():
            raise FileNotFoundError(
                f"Dataset file not found at '{path}'. "
                "Place Kaggle 'train.csv' in 'data/raw/train.csv' or run "
                "'python scripts/download_data.py' to download from OpenML."
            )

        df = pd.read_csv(path)
        duration_ms = round((time.perf_counter() - start) * 1000, 2)

        log_preprocessing_event(
            self.logger,
            stage="data_loaded",
            message=f"Loaded dataset from {path}",
            path=str(path),
            rows=int(df.shape[0]),
            columns=int(df.shape[1]),
            missing_cells=int(df.isna().sum().sum()),
            duration_ms=duration_ms,
        )
        return df

    def download_openml_dataset(
        self,
        save_path: Optional[str | Path] = None,
    ) -> pd.DataFrame:
        """Fetch the Kaggle/Ames House Prices dataset from OpenML and cache as CSV.

        OpenML dataset ID 42165 corresponds to the exact 1,460-row x 81-column
        Kaggle 'House Prices - Advanced Regression Techniques' training dataset.
        """
        from sklearn.datasets import fetch_openml

        start = time.perf_counter()
        data_id = self.config.data.openml_data_id
        log_preprocessing_event(
            self.logger,
            stage="data_download_start",
            message=f"Fetching House Prices dataset from OpenML (data_id={data_id})",
            openml_data_id=data_id,
        )

        dataset = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
        df = dataset.frame.copy()

        # Normalize Categorical dtypes from OpenML to plain strings/objects
        for col in df.select_dtypes(include=["category"]).columns:
            df[col] = df[col].astype(object)

        target_col = self.config.data.target_column
        if target_col in df.columns:
            df[target_col] = pd.to_numeric(df[target_col], errors="coerce")

        output_path = Path(
            save_path or self.config.resolve_path(self.config.data.raw_train_path)
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)

        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        log_preprocessing_event(
            self.logger,
            stage="data_download_complete",
            message=f"Saved OpenML dataset to {output_path}",
            path=str(output_path),
            rows=int(df.shape[0]),
            columns=int(df.shape[1]),
            duration_ms=duration_ms,
        )
        return df

    def load_train_data(
        self,
        file_path: Optional[str | Path] = None,
        auto_download: bool = False,
    ) -> pd.DataFrame:
        """Load and validate the training dataset."""
        path = Path(
            file_path or self.config.resolve_path(self.config.data.raw_train_path)
        )
        if not path.exists() and auto_download:
            df = self.download_openml_dataset(save_path=path)
        else:
            df = self.load_csv(path)

        self.validate_dataframe(df, require_target=True)
        return df

    def load_test_data(self, file_path: Optional[str | Path] = None) -> pd.DataFrame:
        """Load and validate the Kaggle test dataset (without SalePrice)."""
        path = Path(
            file_path or self.config.resolve_path(self.config.data.raw_test_path)
        )
        df = self.load_csv(path)
        self.validate_dataframe(df, require_target=False)
        return df

    def validate_dataframe(
        self,
        df: pd.DataFrame,
        require_target: bool = True,
    ) -> None:
        """Verify structural and target integrity of the input DataFrame."""
        if df.empty:
            raise DataValidationError("Input dataset is empty (0 rows).")

        missing_core = [c for c in REQUIRED_CORE_FEATURES if c not in df.columns]
        if missing_core:
            raise DataValidationError(
                f"Dataset is missing required core feature columns: {missing_core}"
            )

        target_col = self.config.data.target_column
        if require_target:
            if target_col not in df.columns:
                raise DataValidationError(
                    f"Target column '{target_col}' not found in training dataset."
                )
            if df[target_col].isna().any():
                null_count = int(df[target_col].isna().sum())
                raise DataValidationError(
                    f"Target column '{target_col}' contains {null_count} missing values."
                )
            if (df[target_col] <= 0).any():
                raise DataValidationError(
                    f"Target column '{target_col}' contains non-positive values."
                )

        duplicate_rows = int(df.duplicated().sum())
        log_preprocessing_event(
            self.logger,
            stage="data_validated",
            message="Dataset schema and integrity checks passed",
            rows=int(df.shape[0]),
            columns=int(df.shape[1]),
            duplicate_rows=duplicate_rows,
            require_target=require_target,
        )

    def split_features_target(
        self,
        df: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Separate feature matrix X and target Series y, removing the ID column."""
        target_col = self.config.data.target_column
        id_col = self.config.data.id_column

        if target_col not in df.columns:
            raise DataValidationError(
                f"Cannot split features/target: '{target_col}' not present."
            )

        drop_cols = [target_col]
        if id_col in df.columns:
            drop_cols.append(id_col)

        X = df.drop(columns=drop_cols).copy()
        y = df[target_col].astype(float).copy()
        return X, y

    def train_val_split(
        self,
        df: pd.DataFrame,
        test_size: Optional[float] = None,
        random_state: Optional[int] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Split training DataFrame into train and validation partitions."""
        X, y = self.split_features_target(df)
        split_ratio = test_size if test_size is not None else self.config.data.test_size
        seed = (
            random_state
            if random_state is not None
            else self.config.data.random_state
        )

        X_train, X_val, y_train, y_val = train_test_split(
            X,
            y,
            test_size=split_ratio,
            random_state=seed,
        )

        log_preprocessing_event(
            self.logger,
            stage="train_val_split",
            message="Split dataset into train and validation partitions",
            train_rows=int(len(X_train)),
            val_rows=int(len(X_val)),
            feature_count=int(X_train.shape[1]),
            test_size=split_ratio,
            random_state=seed,
        )
        return X_train, X_val, y_train, y_val


def create_sample_dataset(
    n_rows: int = 240,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate a realistic Kaggle House Prices schema DataFrame for testing/demos."""
    rng = np.random.default_rng(random_state)

    neighborhoods = np.array(
        ["NAmes", "CollgCr", "OldTown", "Edwards", "Somerst", "NridgHt", "Timber"]
    )
    neighborhood_bonus = {
        "NAmes": 0,
        "CollgCr": 20000,
        "OldTown": -18000,
        "Edwards": -15000,
        "Somerst": 30000,
        "NridgHt": 65000,
        "Timber": 35000,
    }

    overall_qual = rng.integers(3, 10, size=n_rows)
    overall_cond = rng.integers(4, 9, size=n_rows)
    year_built = rng.integers(1940, 2011, size=n_rows)
    year_remod = np.minimum(2010, year_built + rng.integers(0, 30, size=n_rows))
    yr_sold = rng.integers(2006, 2011, size=n_rows)
    yr_sold = np.maximum(yr_sold, year_remod)

    first_flr_sf = rng.integers(650, 2200, size=n_rows)
    has_second = rng.random(n_rows) > 0.45
    second_flr_sf = np.where(has_second, rng.integers(300, 1200, size=n_rows), 0)
    gr_liv_area = first_flr_sf + second_flr_sf
    total_bsmt_sf = np.where(
        rng.random(n_rows) > 0.08, rng.integers(500, 1800, size=n_rows), 0
    )
    lot_area = rng.integers(3500, 18000, size=n_rows)
    lot_frontage = np.where(
        rng.random(n_rows) > 0.15, rng.normal(70, 18, size=n_rows).clip(25, 160), np.nan
    )
    full_bath = rng.integers(1, 4, size=n_rows)
    half_bath = rng.integers(0, 2, size=n_rows)
    bsmt_full_bath = rng.integers(0, 2, size=n_rows)
    bsmt_half_bath = np.zeros(n_rows, dtype=int)
    bedroom_abv_gr = rng.integers(2, 5, size=n_rows)
    tot_rms_abv_grd = bedroom_abv_gr + rng.integers(2, 5, size=n_rows)
    fireplaces = rng.integers(0, 3, size=n_rows)
    garage_cars = rng.integers(0, 4, size=n_rows)
    garage_area = np.where(
        garage_cars > 0, garage_cars * rng.integers(210, 290, size=n_rows), 0
    )
    garage_yr_blt = np.where(garage_cars > 0, year_built.astype(float), np.nan)
    wood_deck_sf = np.where(
        rng.random(n_rows) > 0.4, rng.integers(50, 350, size=n_rows), 0
    )
    open_porch_sf = np.where(
        rng.random(n_rows) > 0.4, rng.integers(20, 180, size=n_rows), 0
    )
    pool_area = np.where(rng.random(n_rows) > 0.95, rng.integers(250, 600, size=n_rows), 0)

    chosen_nbhd = rng.choice(neighborhoods, size=n_rows)
    nbhd_effect = np.array([neighborhood_bonus[n] for n in chosen_nbhd], dtype=float)

    base_price = (
        35000
        + overall_qual * 18500
        + gr_liv_area * 58
        + total_bsmt_sf * 28
        + garage_cars * 11500
        + full_bath * 9000
        + (year_built - 1940) * 420
        + fireplaces * 4500
        + nbhd_effect
        + rng.normal(0, 12000, size=n_rows)
    )
    sale_price = np.clip(base_price, 45000, 750000).round(2)

    def _obj_choice(options: list, p: Optional[list] = None) -> np.ndarray:
        arr = np.empty(len(options), dtype=object)
        for idx, val in enumerate(options):
            arr[idx] = val
        return rng.choice(arr, p=p, size=n_rows)

    df = pd.DataFrame(
        {
            "Id": np.arange(1, n_rows + 1),
            "MSSubClass": rng.choice([20, 30, 50, 60, 80, 120, 160], size=n_rows),
            "MSZoning": rng.choice(["RL", "RM", "FV", "RH"], p=[0.75, 0.15, 0.06, 0.04], size=n_rows),
            "LotFrontage": lot_frontage,
            "LotArea": lot_area,
            "Alley": _obj_choice([None, "Grvl", "Pave"], p=[0.90, 0.06, 0.04]),
            "Neighborhood": chosen_nbhd,
            "BldgType": rng.choice(["1Fam", "TwnhsE", "Duplex", "Twnhs"], p=[0.8, 0.1, 0.05, 0.05], size=n_rows),
            "HouseStyle": rng.choice(["1Story", "2Story", "1.5Fin", "SLvl"], size=n_rows),
            "OverallQual": overall_qual,
            "OverallCond": overall_cond,
            "YearBuilt": year_built,
            "YearRemodAdd": year_remod,
            "MasVnrType": _obj_choice([None, "BrkFace", "Stone"], p=[0.55, 0.30, 0.15]),
            "MasVnrArea": np.where(rng.random(n_rows) > 0.55, rng.integers(50, 400, size=n_rows).astype(float), np.nan),
            "ExterQual": rng.choice(["Ex", "Gd", "TA", "Fa"], p=[0.08, 0.35, 0.52, 0.05], size=n_rows),
            "Foundation": rng.choice(["PConc", "CBlock", "BrkTil"], p=[0.45, 0.43, 0.12], size=n_rows),
            "BsmtQual": np.where(total_bsmt_sf > 0, _obj_choice(["Ex", "Gd", "TA"]), None),
            "TotalBsmtSF": total_bsmt_sf.astype(float),
            "CentralAir": rng.choice(["Y", "N"], p=[0.93, 0.07], size=n_rows),
            "1stFlrSF": first_flr_sf,
            "2ndFlrSF": second_flr_sf,
            "GrLivArea": gr_liv_area,
            "BsmtFullBath": bsmt_full_bath,
            "BsmtHalfBath": bsmt_half_bath,
            "FullBath": full_bath,
            "HalfBath": half_bath,
            "BedroomAbvGr": bedroom_abv_gr,
            "KitchenQual": rng.choice(["Ex", "Gd", "TA", "Fa"], p=[0.08, 0.40, 0.48, 0.04], size=n_rows),
            "TotRmsAbvGrd": tot_rms_abv_grd,
            "Fireplaces": fireplaces,
            "FireplaceQu": np.where(fireplaces > 0, _obj_choice(["Ex", "Gd", "TA"]), None),
            "GarageType": np.where(garage_cars > 0, _obj_choice(["Attchd", "Detchd", "BuiltIn"]), None),
            "GarageYrBlt": garage_yr_blt,
            "GarageFinish": np.where(garage_cars > 0, _obj_choice(["Fin", "RFn", "Unf"]), None),
            "GarageCars": garage_cars,
            "GarageArea": garage_area.astype(float),
            "WoodDeckSF": wood_deck_sf,
            "OpenPorchSF": open_porch_sf,
            "EnclosedPorch": np.zeros(n_rows, dtype=int),
            "3SsnPorch": np.zeros(n_rows, dtype=int),
            "ScreenPorch": np.zeros(n_rows, dtype=int),
            "PoolArea": pool_area,
            "PoolQC": np.where(pool_area > 0, np.array(["Gd"] * n_rows, dtype=object), None),
            "Fence": _obj_choice([None, "MnPrv", "GdPrv"], p=[0.80, 0.14, 0.06]),
            "MiscFeature": _obj_choice([None, "Shed"], p=[0.95, 0.05]),
            "MoSold": rng.integers(1, 13, size=n_rows),
            "YrSold": yr_sold,
            "SaleCondition": rng.choice(["Normal", "Partial", "Abnorml"], p=[0.82, 0.10, 0.08], size=n_rows),
            "SalePrice": sale_price,
        }
    )
    return df

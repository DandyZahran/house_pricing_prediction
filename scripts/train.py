"""CLI entrypoint to run the end-to-end House Price training and MLflow tracking pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.data_loader import HousePriceDataLoader, create_sample_dataset
from src.models.trainer import HousePriceTrainer
from src.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and compare House Price regression models with MLflow tracking."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional path to a YAML configuration file.",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Optional override path to train.csv.",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Comma-separated model names to train (e.g., ridge,random_forest,gradient_boosting,xgboost).",
    )
    parser.add_argument(
        "--auto-download",
        action="store_true",
        help="Automatically download the Ames/Kaggle dataset from OpenML if train.csv is absent.",
    )
    parser.add_argument(
        "--use-sample",
        action="store_true",
        help="Train on a fast generated sample dataset (useful for offline smoke testing).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    loader = HousePriceDataLoader(config=config)

    if args.use_sample:
        df = create_sample_dataset(n_rows=400, random_state=config.data.random_state)
    else:
        df = loader.load_train_data(
            file_path=args.data_path,
            auto_download=args.auto_download,
        )

    model_names: Optional[List[str]] = None
    if args.models:
        model_names = [m.strip() for m in args.models.split(",") if m.strip()]

    trainer = HousePriceTrainer(config=config)
    best_result, all_results = trainer.train_and_select_best(
        df=df,
        model_names=model_names,
        save_best=True,
    )

    print("\n" + "=" * 92)
    print("HOUSE PRICE PREDICTION - MODEL COMPARISON SUMMARY")
    print("=" * 92)
    print(
        f"{'Model':<20} {'Val RMSE':>12} {'Val MAE':>12} {'Val R2':>10} {'Val RMSLE':>11} {'CV RMSE':>12}"
    )
    print("-" * 92)
    for res in sorted(all_results, key=lambda r: r.metrics["val_rmse"]):
        marker = " *" if res.model_name == best_result.model_name else ""
        print(
            f"{res.model_name + marker:<20} "
            f"{res.metrics['val_rmse']:>12.2f} "
            f"{res.metrics['val_mae']:>12.2f} "
            f"{res.metrics['val_r2']:>10.4f} "
            f"{res.metrics['val_rmsle']:>11.5f} "
            f"{res.metrics['cv_rmse_mean']:>12.2f}"
        )
    print("=" * 92)
    print(f"Best Model    : {best_result.model_name}")
    print(f"MLflow Run ID : {best_result.mlflow_run_id}")
    print(f"Tracking URI  : {trainer.tracking_uri}")
    print(f"Saved Artifact: {config.resolve_path(config.artifacts.model_path)}")
    print("=" * 92 + "\n")


if __name__ == "__main__":
    main()

"""CLI script to download the House Prices dataset from OpenML into data/raw/train.csv."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.data_loader import HousePriceDataLoader, create_sample_dataset
from src.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download or generate the House Prices dataset into data/raw/train.csv"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Destination CSV path (defaults to data.raw_train_path in config/config.yaml).",
    )
    parser.add_argument(
        "--sample-only",
        action="store_true",
        help="Generate an offline synthetic dataset matching Kaggle schema instead of fetching OpenML.",
    )
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=500,
        help="Number of rows when --sample-only is specified.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config()
    loader = HousePriceDataLoader(config=config)
    output_path = Path(args.output or config.resolve_path(config.data.raw_train_path))

    if args.sample_only:
        df = create_sample_dataset(n_rows=args.sample_rows, random_state=config.data.random_state)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"Generated offline sample dataset ({df.shape[0]} rows, {df.shape[1]} cols) -> {output_path}")
        return

    df = loader.download_openml_dataset(save_path=output_path)
    print(f"Downloaded OpenML House Prices dataset ({df.shape[0]} rows, {df.shape[1]} cols) -> {output_path}")


if __name__ == "__main__":
    main()

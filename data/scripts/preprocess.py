"""
Data preprocessing pipeline for demand forecasting.

This module handles:
- Data cleaning and validation
- Missing value handling
- Outlier detection and treatment
- Train/validation/test splitting
"""

import logging
from pathlib import Path
from typing import Tuple, Optional

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Project paths
DATA_DIR = Path(__file__).parent.parent
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"


class DataPreprocessor:
    """Preprocess raw demand data for model training."""

    def __init__(
        self,
        outlier_threshold: float = 3.0,
        min_history_days: int = 28,
    ):
        """
        Initialize preprocessor.

        Args:
            outlier_threshold: Z-score threshold for outlier detection
            min_history_days: Minimum days of history required per store-item
        """
        self.outlier_threshold = outlier_threshold
        self.min_history_days = min_history_days
        self.stats: dict = {}

    def load_raw_data(self) -> pd.DataFrame:
        """Load raw training data."""
        train_path = RAW_DIR / "demand-forecasting" / "train.csv"

        if not train_path.exists():
            raise FileNotFoundError(
                f"Training data not found at {train_path}. "
                "Run download_data.py first."
            )

        df = pd.read_csv(train_path)
        df["date"] = pd.to_datetime(df["date"])
        logger.info(f"Loaded {len(df)} records from {train_path}")
        return df

    def validate_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Validate data quality and log issues.

        Args:
            df: Raw dataframe

        Returns:
            Validated dataframe with issues logged
        """
        logger.info("Validating data...")

        # Check required columns
        required_cols = ["date", "store", "item", "sales"]
        missing_cols = set(required_cols) - set(df.columns)
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

        # Check for nulls
        null_counts = df.isnull().sum()
        if null_counts.sum() > 0:
            logger.warning(f"Found null values:\n{null_counts[null_counts > 0]}")

        # Check for negative sales
        neg_sales = (df["sales"] < 0).sum()
        if neg_sales > 0:
            logger.warning(f"Found {neg_sales} negative sales values")
            df.loc[df["sales"] < 0, "sales"] = 0

        # Check date range
        date_range = df["date"].max() - df["date"].min()
        logger.info(f"Data spans {date_range.days} days")

        # Store statistics
        self.stats["n_records"] = len(df)
        self.stats["n_stores"] = df["store"].nunique()
        self.stats["n_items"] = df["item"].nunique()
        self.stats["date_range"] = (df["date"].min(), df["date"].max())

        return df

    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values in the dataset.

        Strategy:
        - Fill missing sales with forward fill within store-item groups
        - Then backward fill for any remaining
        - Finally fill with 0 if still missing

        Args:
            df: Input dataframe

        Returns:
            Dataframe with missing values handled
        """
        logger.info("Handling missing values...")

        initial_nulls = df["sales"].isnull().sum()

        # Sort by store, item, date
        df = df.sort_values(["store", "item", "date"]).reset_index(drop=True)

        # Forward fill within groups
        df["sales"] = df.groupby(["store", "item"])["sales"].ffill()

        # Backward fill any remaining
        df["sales"] = df.groupby(["store", "item"])["sales"].bfill()

        # Fill any still-missing with 0
        df["sales"] = df["sales"].fillna(0)

        final_nulls = df["sales"].isnull().sum()
        logger.info(f"Filled {initial_nulls - final_nulls} missing values")

        return df

    def detect_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Detect and flag outliers using Z-score method.

        Args:
            df: Input dataframe

        Returns:
            Dataframe with outlier flag column
        """
        logger.info("Detecting outliers...")

        # Calculate z-scores within store-item groups
        df["sales_zscore"] = df.groupby(["store", "item"])["sales"].transform(
            lambda x: (x - x.mean()) / (x.std() + 1e-8)
        )

        df["is_outlier"] = np.abs(df["sales_zscore"]) > self.outlier_threshold

        n_outliers = df["is_outlier"].sum()
        pct_outliers = 100 * n_outliers / len(df)
        logger.info(f"Found {n_outliers} outliers ({pct_outliers:.2f}%)")

        self.stats["n_outliers"] = n_outliers

        return df

    def treat_outliers(
        self, df: pd.DataFrame, method: str = "clip"
    ) -> pd.DataFrame:
        """
        Treat outliers based on specified method.

        Args:
            df: Input dataframe with outlier flags
            method: Treatment method ('clip', 'remove', 'keep')

        Returns:
            Dataframe with outliers treated
        """
        if method == "clip":
            # Clip outliers to threshold
            def clip_outliers(group):
                mean = group["sales"].mean()
                std = group["sales"].std()
                lower = mean - self.outlier_threshold * std
                upper = mean + self.outlier_threshold * std
                group["sales"] = group["sales"].clip(lower, upper)
                return group

            df = df.groupby(["store", "item"], group_keys=False).apply(clip_outliers)
            logger.info("Clipped outliers to threshold")

        elif method == "remove":
            original_len = len(df)
            df = df[~df["is_outlier"]]
            logger.info(f"Removed {original_len - len(df)} outlier records")

        elif method == "keep":
            logger.info("Keeping outliers as-is")

        return df

    def filter_insufficient_history(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove store-item combinations with insufficient history.

        Args:
            df: Input dataframe

        Returns:
            Filtered dataframe
        """
        logger.info(f"Filtering store-items with < {self.min_history_days} days...")

        # Count days per store-item
        day_counts = df.groupby(["store", "item"])["date"].count()

        # Filter
        valid_pairs = day_counts[day_counts >= self.min_history_days].index
        original_len = len(df)

        df = df.set_index(["store", "item"])
        df = df.loc[df.index.isin(valid_pairs)].reset_index()

        removed = original_len - len(df)
        logger.info(f"Removed {removed} records from insufficient history")

        return df

    def create_train_val_test_split(
        self,
        df: pd.DataFrame,
        val_days: int = 14,
        test_days: int = 7,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Create temporal train/validation/test split.

        Args:
            df: Input dataframe
            val_days: Number of days for validation
            test_days: Number of days for test

        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        logger.info("Creating train/val/test split...")

        max_date = df["date"].max()
        test_start = max_date - pd.Timedelta(days=test_days - 1)
        val_start = test_start - pd.Timedelta(days=val_days)

        train_df = df[df["date"] < val_start]
        val_df = df[(df["date"] >= val_start) & (df["date"] < test_start)]
        test_df = df[df["date"] >= test_start]

        logger.info(f"Train: {len(train_df)} records ({train_df['date'].min()} to {train_df['date'].max()})")
        logger.info(f"Val: {len(val_df)} records ({val_df['date'].min()} to {val_df['date'].max()})")
        logger.info(f"Test: {len(test_df)} records ({test_df['date'].min()} to {test_df['date'].max()})")

        return train_df, val_df, test_df

    def process(
        self,
        outlier_method: str = "clip",
        val_days: int = 14,
        test_days: int = 7,
        save: bool = True,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Run full preprocessing pipeline.

        Args:
            outlier_method: Method for outlier treatment
            val_days: Days for validation set
            test_days: Days for test set
            save: Whether to save processed files

        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        logger.info("Starting preprocessing pipeline...")

        # Load and process
        df = self.load_raw_data()
        df = self.validate_data(df)
        df = self.handle_missing_values(df)
        df = self.detect_outliers(df)
        df = self.treat_outliers(df, method=outlier_method)
        df = self.filter_insufficient_history(df)

        # Split
        train_df, val_df, test_df = self.create_train_val_test_split(
            df, val_days=val_days, test_days=test_days
        )

        # Save if requested
        if save:
            PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

            train_df.to_parquet(PROCESSED_DIR / "train.parquet", index=False)
            val_df.to_parquet(PROCESSED_DIR / "val.parquet", index=False)
            test_df.to_parquet(PROCESSED_DIR / "test.parquet", index=False)

            logger.info(f"Saved processed data to {PROCESSED_DIR}")

        logger.info("Preprocessing complete!")
        return train_df, val_df, test_df


def main():
    """Run preprocessing pipeline."""
    preprocessor = DataPreprocessor()
    train_df, val_df, test_df = preprocessor.process()

    print(f"\nPreprocessing Statistics:")
    print(f"  Records: {preprocessor.stats.get('n_records', 'N/A')}")
    print(f"  Stores: {preprocessor.stats.get('n_stores', 'N/A')}")
    print(f"  Items: {preprocessor.stats.get('n_items', 'N/A')}")
    print(f"  Outliers: {preprocessor.stats.get('n_outliers', 'N/A')}")


if __name__ == "__main__":
    main()

"""
Feature engineering pipeline for demand forecasting.

Create features that showcase LFM's time-series capabilities:

Temporal Features:
- day_of_week, month, quarter, year
- is_weekend, is_holiday
- days_since_last_holiday
- days_until_next_holiday

Lag Features:
- sales_lag_1, sales_lag_7, sales_lag_14, sales_lag_28
- rolling_mean_7, rolling_mean_28
- rolling_std_7, rolling_std_28

Exogenous Features:
- temperature, precipitation, humidity
- promotional_flag, promotional_discount
- competitor_promotion (if available)

Store/Item Features:
- store_id_encoded, item_id_encoded
- store_avg_sales, item_avg_sales
- store_item_interaction
"""

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Project paths
DATA_DIR = Path(__file__).parent.parent
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"


class FeatureEngineer:
    """Create features for demand forecasting models."""

    def __init__(
        self,
        lag_days: List[int] = None,
        rolling_windows: List[int] = None,
        target_col: str = "sales",
    ):
        """
        Initialize feature engineer.

        Args:
            lag_days: List of lag periods to create
            rolling_windows: List of rolling window sizes
            target_col: Name of target column
        """
        self.lag_days = lag_days or [1, 7, 14, 28]
        self.rolling_windows = rolling_windows or [7, 28]
        self.target_col = target_col
        self.feature_names: List[str] = []

    def create_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add time-based features.

        Args:
            df: Input dataframe with 'date' column

        Returns:
            Dataframe with temporal features
        """
        logger.info("Creating temporal features...")

        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])

        # Basic temporal features
        df["day_of_week"] = df["date"].dt.dayofweek
        df["day_of_month"] = df["date"].dt.day
        df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
        df["month"] = df["date"].dt.month
        df["quarter"] = df["date"].dt.quarter
        df["year"] = df["date"].dt.year
        df["day_of_year"] = df["date"].dt.dayofyear

        # Binary flags
        df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
        df["is_month_start"] = df["date"].dt.is_month_start.astype(int)
        df["is_month_end"] = df["date"].dt.is_month_end.astype(int)

        # Cyclical encoding for periodic features
        df["day_of_week_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
        df["day_of_week_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
        df["day_of_year_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365)
        df["day_of_year_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365)

        temporal_features = [
            "day_of_week", "day_of_month", "week_of_year", "month",
            "quarter", "year", "day_of_year", "is_weekend",
            "is_month_start", "is_month_end",
            "day_of_week_sin", "day_of_week_cos",
            "month_sin", "month_cos",
            "day_of_year_sin", "day_of_year_cos",
        ]
        self.feature_names.extend(temporal_features)

        return df

    def create_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add lag and rolling features per store-item combination.

        Args:
            df: Input dataframe

        Returns:
            Dataframe with lag features
        """
        logger.info("Creating lag features...")

        df = df.copy()
        df = df.sort_values(["store", "item", "date"]).reset_index(drop=True)

        # Lag features
        for lag in self.lag_days:
            df[f"sales_lag_{lag}"] = df.groupby(["store", "item"])[self.target_col].shift(lag)
            self.feature_names.append(f"sales_lag_{lag}")

        # Rolling mean features
        for window in self.rolling_windows:
            df[f"rolling_mean_{window}"] = df.groupby(["store", "item"])[self.target_col].transform(
                lambda x: x.shift(1).rolling(window, min_periods=1).mean()
            )
            self.feature_names.append(f"rolling_mean_{window}")

        # Rolling std features
        for window in self.rolling_windows:
            df[f"rolling_std_{window}"] = df.groupby(["store", "item"])[self.target_col].transform(
                lambda x: x.shift(1).rolling(window, min_periods=1).std()
            )
            self.feature_names.append(f"rolling_std_{window}")

        # Rolling min/max
        for window in self.rolling_windows:
            df[f"rolling_min_{window}"] = df.groupby(["store", "item"])[self.target_col].transform(
                lambda x: x.shift(1).rolling(window, min_periods=1).min()
            )
            df[f"rolling_max_{window}"] = df.groupby(["store", "item"])[self.target_col].transform(
                lambda x: x.shift(1).rolling(window, min_periods=1).max()
            )
            self.feature_names.extend([f"rolling_min_{window}", f"rolling_max_{window}"])

        # Difference features (momentum)
        df["sales_diff_1"] = df.groupby(["store", "item"])[self.target_col].diff(1)
        df["sales_diff_7"] = df.groupby(["store", "item"])[self.target_col].diff(7)
        self.feature_names.extend(["sales_diff_1", "sales_diff_7"])

        # Percent change
        df["sales_pct_change_1"] = df.groupby(["store", "item"])[self.target_col].pct_change(1)
        df["sales_pct_change_7"] = df.groupby(["store", "item"])[self.target_col].pct_change(7)
        self.feature_names.extend(["sales_pct_change_1", "sales_pct_change_7"])

        return df

    def merge_holiday_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Merge holiday data and create holiday features.

        Args:
            df: Input dataframe

        Returns:
            Dataframe with holiday features
        """
        logger.info("Merging holiday data...")

        df = df.copy()
        holiday_path = RAW_DIR / "holidays.csv"

        if holiday_path.exists():
            holidays_df = pd.read_csv(holiday_path)
            holidays_df["date"] = pd.to_datetime(holidays_df["date"])

            df = df.merge(
                holidays_df[["date", "is_holiday"]],
                on="date",
                how="left"
            )
            df["is_holiday"] = df["is_holiday"].fillna(0).astype(int)
        else:
            logger.warning("Holiday data not found, creating placeholder")
            df["is_holiday"] = 0

        # Days since last holiday
        df = df.sort_values(["store", "item", "date"]).reset_index(drop=True)

        # Create holiday dates index
        holiday_dates = set(df[df["is_holiday"] == 1]["date"].unique())

        def days_since_holiday(date, holiday_dates):
            past_holidays = [h for h in holiday_dates if h < date]
            if not past_holidays:
                return 30  # Default if no prior holiday
            return (date - max(past_holidays)).days

        def days_until_holiday(date, holiday_dates):
            future_holidays = [h for h in holiday_dates if h > date]
            if not future_holidays:
                return 30  # Default if no upcoming holiday
            return (min(future_holidays) - date).days

        if holiday_dates:
            df["days_since_holiday"] = df["date"].apply(
                lambda x: days_since_holiday(x, holiday_dates)
            )
            df["days_until_holiday"] = df["date"].apply(
                lambda x: days_until_holiday(x, holiday_dates)
            )
        else:
            df["days_since_holiday"] = 30
            df["days_until_holiday"] = 30

        self.feature_names.extend(["is_holiday", "days_since_holiday", "days_until_holiday"])

        return df

    def merge_weather_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Merge weather data.

        Args:
            df: Input dataframe

        Returns:
            Dataframe with weather features
        """
        logger.info("Merging weather data...")

        df = df.copy()
        weather_path = RAW_DIR / "weather.csv"

        if weather_path.exists():
            weather_df = pd.read_csv(weather_path)
            weather_df["date"] = pd.to_datetime(weather_df["date"])

            df = df.merge(
                weather_df,
                on=["date", "store"],
                how="left"
            )

            # Fill missing weather with defaults
            df["temperature"] = df["temperature"].fillna(60)
            df["precipitation"] = df["precipitation"].fillna(0)
            df["humidity"] = df["humidity"].fillna(50)

            self.feature_names.extend(["temperature", "precipitation", "humidity"])
        else:
            logger.warning("Weather data not found, skipping weather features")

        return df

    def create_store_item_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create store and item level aggregated features.

        Args:
            df: Input dataframe

        Returns:
            Dataframe with store/item features
        """
        logger.info("Creating store/item features...")

        df = df.copy()

        # Store-level aggregates
        store_stats = df.groupby("store")[self.target_col].agg(["mean", "std"]).reset_index()
        store_stats.columns = ["store", "store_avg_sales", "store_std_sales"]
        df = df.merge(store_stats, on="store", how="left")

        # Item-level aggregates
        item_stats = df.groupby("item")[self.target_col].agg(["mean", "std"]).reset_index()
        item_stats.columns = ["item", "item_avg_sales", "item_std_sales"]
        df = df.merge(item_stats, on="item", how="left")

        # Store-item interaction
        store_item_stats = df.groupby(["store", "item"])[self.target_col].mean().reset_index()
        store_item_stats.columns = ["store", "item", "store_item_avg_sales"]
        df = df.merge(store_item_stats, on=["store", "item"], how="left")

        # Encode store and item IDs
        df["store_encoded"] = df["store"] / df["store"].max()
        df["item_encoded"] = df["item"] / df["item"].max()

        self.feature_names.extend([
            "store_avg_sales", "store_std_sales",
            "item_avg_sales", "item_std_sales",
            "store_item_avg_sales",
            "store_encoded", "item_encoded"
        ])

        return df

    def create_promotional_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create synthetic promotional features for demo.

        In production, this would use actual promotional data.

        Args:
            df: Input dataframe

        Returns:
            Dataframe with promotional features
        """
        logger.info("Creating promotional features...")

        df = df.copy()
        np.random.seed(42)

        # Synthetic promotions (10% of days have promotions)
        n_records = len(df)
        df["is_promotion"] = np.random.choice([0, 1], size=n_records, p=[0.9, 0.1])

        # Promotion discount (when promoted)
        df["promotion_discount"] = np.where(
            df["is_promotion"] == 1,
            np.random.choice([0.1, 0.15, 0.2, 0.25, 0.3], size=n_records),
            0
        )

        self.feature_names.extend(["is_promotion", "promotion_discount"])

        return df

    def prepare_sequences(
        self,
        df: pd.DataFrame,
        sequence_length: int = 28,
        horizon: int = 7,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Prepare sequences for time-series models.

        Creates sliding window sequences suitable for LSTM/Transformer models.

        Args:
            df: Feature-engineered dataframe
            sequence_length: Length of input sequences
            horizon: Forecast horizon

        Returns:
            Tuple of (X, y, metadata)
        """
        logger.info(f"Preparing sequences (seq_len={sequence_length}, horizon={horizon})...")

        feature_cols = [c for c in self.feature_names if c in df.columns]

        X_list = []
        y_list = []
        meta_list = []

        for (store, item), group in df.groupby(["store", "item"]):
            group = group.sort_values("date").reset_index(drop=True)

            if len(group) < sequence_length + horizon:
                continue

            features = group[feature_cols].values
            target = group[self.target_col].values

            for i in range(len(group) - sequence_length - horizon + 1):
                X_list.append(features[i:i + sequence_length])
                y_list.append(target[i + sequence_length:i + sequence_length + horizon])
                meta_list.append({
                    "store": store,
                    "item": item,
                    "start_date": group.iloc[i]["date"],
                    "end_date": group.iloc[i + sequence_length - 1]["date"],
                })

        X = np.array(X_list)
        y = np.array(y_list)

        logger.info(f"Created {len(X)} sequences with shape X={X.shape}, y={y.shape}")

        return X, y, meta_list

    def engineer_features(
        self,
        df: pd.DataFrame,
        include_weather: bool = True,
        include_holidays: bool = True,
        include_promotions: bool = True,
    ) -> pd.DataFrame:
        """
        Run full feature engineering pipeline.

        Args:
            df: Raw dataframe
            include_weather: Whether to include weather features
            include_holidays: Whether to include holiday features
            include_promotions: Whether to include promotional features

        Returns:
            Feature-engineered dataframe
        """
        logger.info("Starting feature engineering pipeline...")

        # Reset feature names
        self.feature_names = []

        # Apply feature engineering steps
        df = self.create_temporal_features(df)
        df = self.create_lag_features(df)

        if include_holidays:
            df = self.merge_holiday_data(df)

        if include_weather:
            df = self.merge_weather_data(df)

        df = self.create_store_item_features(df)

        if include_promotions:
            df = self.create_promotional_features(df)

        # Handle any remaining NaN values from lag features
        df = df.fillna(0)

        logger.info(f"Feature engineering complete. {len(self.feature_names)} features created.")

        return df


def main():
    """Run feature engineering on processed data."""
    # Load processed data
    train_path = PROCESSED_DIR / "train.parquet"

    if not train_path.exists():
        logger.error("Processed data not found. Run preprocess.py first.")
        return

    train_df = pd.read_parquet(train_path)

    # Engineer features
    engineer = FeatureEngineer()
    train_featured = engineer.engineer_features(train_df)

    # Save featured data
    train_featured.to_parquet(PROCESSED_DIR / "train_featured.parquet", index=False)

    # Prepare sequences
    X, y, meta = engineer.prepare_sequences(train_featured)

    # Save sequences
    np.save(PROCESSED_DIR / "X_sequences.npy", X)
    np.save(PROCESSED_DIR / "y_sequences.npy", y)

    print(f"\nFeature Engineering Complete:")
    print(f"  Features created: {len(engineer.feature_names)}")
    print(f"  Sequences: {len(X)}")
    print(f"  Sequence shape: {X.shape}")
    print(f"  Target shape: {y.shape}")


if __name__ == "__main__":
    main()

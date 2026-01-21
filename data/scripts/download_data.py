"""
Download the Kaggle Store Item Demand Forecasting dataset.

Dataset: https://www.kaggle.com/competitions/demand-forecasting-kernels-only

Contains:
- 5 years of daily sales data
- 10 stores, 50 items each
- 913,000 total records

Additional exogenous data to integrate:
- Weather data (OpenWeatherMap API or NOAA)
- Holiday calendars (holidays library)
- Promotional flags (synthetic or from retailer data)
"""

import os
import zipfile
from pathlib import Path
from typing import Optional
import logging

import pandas as pd
import holidays
import requests

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Project paths
DATA_DIR = Path(__file__).parent.parent
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"


def download_kaggle_dataset(force: bool = False) -> Path:
    """
    Download the demand forecasting dataset from Kaggle.

    Requires KAGGLE_USERNAME and KAGGLE_KEY in environment.

    Args:
        force: If True, re-download even if files exist

    Returns:
        Path to the downloaded data directory
    """
    output_path = RAW_DIR / "demand-forecasting"
    train_file = output_path / "train.csv"

    if train_file.exists() and not force:
        logger.info(f"Dataset already exists at {output_path}")
        return output_path

    try:
        import kaggle

        logger.info("Downloading dataset from Kaggle...")
        kaggle.api.competition_download_files(
            "demand-forecasting-kernels-only", path=str(output_path)
        )

        # Extract zip file
        zip_path = output_path / "demand-forecasting-kernels-only.zip"
        if zip_path.exists():
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(output_path)
            zip_path.unlink()

        logger.info(f"Dataset downloaded to {output_path}")
        return output_path

    except Exception as e:
        logger.warning(f"Kaggle download failed: {e}")
        logger.info("Generating synthetic dataset instead...")
        return generate_synthetic_dataset()


def generate_synthetic_dataset() -> Path:
    """
    Generate synthetic demand data for development/testing.

    Creates similar structure to Kaggle dataset:
    - 10 stores
    - 50 items per store
    - 5 years of daily data
    """
    import numpy as np

    logger.info("Generating synthetic demand dataset...")
    output_path = RAW_DIR / "demand-forecasting"
    output_path.mkdir(parents=True, exist_ok=True)

    np.random.seed(42)

    # Date range: 5 years
    dates = pd.date_range(start="2013-01-01", end="2017-12-31", freq="D")
    n_stores = 10
    n_items = 50

    records = []
    for store in range(1, n_stores + 1):
        for item in range(1, n_items + 1):
            # Base sales with store and item effects
            base_sales = 50 + store * 5 + item * 0.5

            for date in dates:
                # Weekly seasonality
                day_effect = [0.8, 0.9, 1.0, 1.0, 1.2, 1.5, 1.3][date.dayofweek]

                # Monthly seasonality
                month_effect = 1 + 0.1 * np.sin(2 * np.pi * date.month / 12)

                # Yearly trend
                year_effect = 1 + 0.05 * (date.year - 2013)

                # Random noise
                noise = np.random.normal(0, 5)

                sales = max(
                    0, int(base_sales * day_effect * month_effect * year_effect + noise)
                )

                records.append(
                    {"date": date, "store": store, "item": item, "sales": sales}
                )

    df = pd.DataFrame(records)

    # Save train.csv (first 4.5 years)
    train_end = pd.Timestamp("2017-07-31")
    train_df = df[df["date"] <= train_end]
    train_df.to_csv(output_path / "train.csv", index=False)

    # Save test.csv (last 3 months, no sales column for actual test)
    test_df = df[df["date"] > train_end][["date", "store", "item"]]
    test_df["id"] = range(len(test_df))
    test_df.to_csv(output_path / "test.csv", index=False)

    logger.info(
        f"Generated {len(train_df)} training records and {len(test_df)} test records"
    )
    return output_path


def download_holiday_data(
    start_year: int = 2013, end_year: int = 2017, country: str = "US"
) -> pd.DataFrame:
    """
    Generate holiday calendar for date range.

    Args:
        start_year: Starting year
        end_year: Ending year
        country: Country code for holidays

    Returns:
        DataFrame with holiday information
    """
    logger.info(f"Generating holiday data for {country} ({start_year}-{end_year})...")

    us_holidays = holidays.US(years=range(start_year, end_year + 1))

    records = []
    for date, name in us_holidays.items():
        records.append(
            {
                "date": pd.Timestamp(date),
                "holiday_name": name,
                "is_holiday": 1,
            }
        )

    holiday_df = pd.DataFrame(records)

    # Save to raw directory
    output_path = RAW_DIR / "holidays.csv"
    holiday_df.to_csv(output_path, index=False)
    logger.info(f"Holiday data saved to {output_path}")

    return holiday_df


def download_weather_data(
    api_key: Optional[str] = None,
    lat: float = 40.7128,
    lon: float = -74.0060,
    start_date: str = "2013-01-01",
    end_date: str = "2017-12-31",
) -> pd.DataFrame:
    """
    Download historical weather data for store locations.

    For demo purposes, generates synthetic weather data if API key not provided.

    Args:
        api_key: OpenWeatherMap API key
        lat: Latitude
        lon: Longitude
        start_date: Start date string
        end_date: End date string

    Returns:
        DataFrame with weather information
    """
    logger.info("Generating weather data...")

    # For demo, generate synthetic weather data
    import numpy as np

    np.random.seed(42)

    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    n_stores = 10

    records = []
    for store in range(1, n_stores + 1):
        for date in dates:
            # Seasonal temperature pattern
            day_of_year = date.dayofyear
            base_temp = 50 + 25 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
            temp = base_temp + np.random.normal(0, 5)

            # Precipitation (more in spring/fall)
            precip_prob = 0.2 + 0.1 * np.sin(2 * np.pi * (day_of_year - 100) / 365)
            precipitation = np.random.exponential(0.5) if np.random.random() < precip_prob else 0

            # Humidity
            humidity = 50 + 20 * np.random.random()

            records.append(
                {
                    "date": date,
                    "store": store,
                    "temperature": round(temp, 1),
                    "precipitation": round(precipitation, 2),
                    "humidity": round(humidity, 1),
                }
            )

    weather_df = pd.DataFrame(records)

    # Save to raw directory
    output_path = RAW_DIR / "weather.csv"
    weather_df.to_csv(output_path, index=False)
    logger.info(f"Weather data saved to {output_path}")

    return weather_df


def create_gitkeep_files():
    """Create .gitkeep files to preserve directory structure."""
    directories = [
        RAW_DIR,
        PROCESSED_DIR,
        DATA_DIR / "synthetic",
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
        gitkeep = directory / ".gitkeep"
        gitkeep.touch()


def main():
    """Download all required datasets."""
    logger.info("Starting data download...")

    # Create directories
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Download main dataset
    download_kaggle_dataset()

    # Download supplementary data
    download_holiday_data()
    download_weather_data()

    # Create gitkeep files
    create_gitkeep_files()

    logger.info("Data download complete!")


if __name__ == "__main__":
    main()

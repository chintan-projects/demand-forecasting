"""Tests for data pipeline."""

import numpy as np
import pandas as pd
import pytest
from pathlib import Path
import tempfile


class TestFeatureEngineer:
    """Tests for FeatureEngineer."""

    def test_temporal_features_created(self):
        """Test that temporal features are created correctly."""
        from data.scripts.feature_engineering import FeatureEngineer

        engineer = FeatureEngineer()

        df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=30, freq="D"),
            "store": [1] * 30,
            "item": [1] * 30,
            "sales": np.random.rand(30) * 100,
        })

        result = engineer.create_temporal_features(df)

        assert "day_of_week" in result.columns
        assert "month" in result.columns
        assert "is_weekend" in result.columns
        assert "day_of_week_sin" in result.columns
        assert "day_of_week_cos" in result.columns

    def test_lag_features_created(self):
        """Test that lag features are created correctly."""
        from data.scripts.feature_engineering import FeatureEngineer

        engineer = FeatureEngineer(lag_days=[1, 7])

        df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=30, freq="D"),
            "store": [1] * 30,
            "item": [1] * 30,
            "sales": list(range(30)),
        })

        result = engineer.create_lag_features(df)

        assert "sales_lag_1" in result.columns
        assert "sales_lag_7" in result.columns

        # Check lag values are correct
        assert result["sales_lag_1"].iloc[10] == result["sales"].iloc[9]
        assert result["sales_lag_7"].iloc[10] == result["sales"].iloc[3]

    def test_rolling_features_created(self):
        """Test that rolling features are created."""
        from data.scripts.feature_engineering import FeatureEngineer

        engineer = FeatureEngineer(rolling_windows=[7])

        df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=30, freq="D"),
            "store": [1] * 30,
            "item": [1] * 30,
            "sales": np.ones(30) * 100,
        })

        result = engineer.create_lag_features(df)

        assert "rolling_mean_7" in result.columns
        assert "rolling_std_7" in result.columns


class TestDataPreprocessor:
    """Tests for DataPreprocessor."""

    def test_missing_values_handled(self):
        """Test that missing values are handled."""
        from data.scripts.preprocess import DataPreprocessor

        preprocessor = DataPreprocessor()

        df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=30, freq="D"),
            "store": [1] * 30,
            "item": [1] * 30,
            "sales": [100] * 10 + [np.nan] * 10 + [100] * 10,
        })

        result = preprocessor.handle_missing_values(df)

        assert not result["sales"].isna().any()

    def test_outliers_detected(self):
        """Test that outliers are detected."""
        from data.scripts.preprocess import DataPreprocessor

        preprocessor = DataPreprocessor(outlier_threshold=2.0)

        # Create data with clear outliers
        sales = [100] * 28 + [1000]  # Last value is outlier

        df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=29, freq="D"),
            "store": [1] * 29,
            "item": [1] * 29,
            "sales": sales,
        })

        result = preprocessor.detect_outliers(df)

        assert "is_outlier" in result.columns
        assert result["is_outlier"].sum() > 0


class TestNoiseInjection:
    """Integration tests for noise injection in pipeline."""

    def test_noise_injection_integration(self):
        """Test that noise injection integrates with feature engineering."""
        from evaluation.noise_injection import NoiseConfig, NoiseInjector
        from data.scripts.feature_engineering import FeatureEngineer

        # Create base data
        df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=100, freq="D"),
            "store": [1] * 100,
            "item": [1] * 100,
            "sales": np.random.rand(100) * 100 + 50,
        })

        # Engineer features
        engineer = FeatureEngineer()
        featured_df = engineer.engineer_features(df, include_weather=False, include_holidays=False)

        # Apply noise to sales
        config = NoiseConfig(noise_type="dropout", intensity=0.2, seed=42)
        injector = NoiseInjector(config)

        noisy_sales = injector.apply(featured_df["sales"].values)

        # Should have some NaN values
        assert np.isnan(noisy_sales).sum() > 0

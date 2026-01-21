"""Tests for evaluation metrics."""

import numpy as np
import pytest


class TestMAPE:
    """Tests for MAPE calculation."""

    def test_mape_perfect_prediction(self):
        """Test MAPE is 0 for perfect predictions."""
        from evaluation.metrics import calculate_mape

        actual = np.array([100, 200, 150, 175])
        predicted = np.array([100, 200, 150, 175])

        mape = calculate_mape(actual, predicted)

        assert mape == 0.0

    def test_mape_known_error(self):
        """Test MAPE with known error rate."""
        from evaluation.metrics import calculate_mape

        actual = np.array([100.0, 100.0, 100.0, 100.0])
        predicted = np.array([90.0, 110.0, 90.0, 110.0])  # 10% off each

        mape = calculate_mape(actual, predicted)

        assert abs(mape - 10.0) < 0.01

    def test_mape_handles_zeros(self):
        """Test MAPE handles zero values in actual."""
        from evaluation.metrics import calculate_mape

        actual = np.array([100, 0, 100, 0])
        predicted = np.array([110, 10, 90, 5])

        # Should not raise and should only compute on non-zero actuals
        mape = calculate_mape(actual, predicted)

        assert np.isfinite(mape)


class TestRMSE:
    """Tests for RMSE calculation."""

    def test_rmse_perfect_prediction(self):
        """Test RMSE is 0 for perfect predictions."""
        from evaluation.metrics import calculate_rmse

        actual = np.array([100, 200, 150, 175])
        predicted = np.array([100, 200, 150, 175])

        rmse = calculate_rmse(actual, predicted)

        assert rmse == 0.0

    def test_rmse_known_error(self):
        """Test RMSE with known error."""
        from evaluation.metrics import calculate_rmse

        actual = np.array([100.0, 100.0])
        predicted = np.array([110.0, 90.0])  # +10 and -10

        rmse = calculate_rmse(actual, predicted)

        assert rmse == 10.0


class TestMAE:
    """Tests for MAE calculation."""

    def test_mae_perfect_prediction(self):
        """Test MAE is 0 for perfect predictions."""
        from evaluation.metrics import calculate_mae

        actual = np.array([100, 200, 150, 175])
        predicted = np.array([100, 200, 150, 175])

        mae = calculate_mae(actual, predicted)

        assert mae == 0.0

    def test_mae_known_error(self):
        """Test MAE with known error."""
        from evaluation.metrics import calculate_mae

        actual = np.array([100.0, 100.0])
        predicted = np.array([110.0, 90.0])  # +10 and -10

        mae = calculate_mae(actual, predicted)

        assert mae == 10.0


class TestNoiseResilience:
    """Tests for noise resilience score."""

    def test_resilience_no_degradation(self):
        """Test resilience is 1.0 when no degradation."""
        from evaluation.metrics import calculate_noise_resilience

        clean_mape = 10.0
        noisy_mape = 10.0  # Same as clean

        resilience = calculate_noise_resilience(clean_mape, noisy_mape)

        assert resilience == 1.0

    def test_resilience_improved_performance(self):
        """Test resilience is 1.0 when performance improved."""
        from evaluation.metrics import calculate_noise_resilience

        clean_mape = 10.0
        noisy_mape = 8.0  # Better than clean

        resilience = calculate_noise_resilience(clean_mape, noisy_mape)

        assert resilience == 1.0

    def test_resilience_degraded_performance(self):
        """Test resilience decreases with degradation."""
        from evaluation.metrics import calculate_noise_resilience

        clean_mape = 10.0
        noisy_mape = 20.0  # Doubled

        resilience = calculate_noise_resilience(clean_mape, noisy_mape)

        assert resilience < 1.0
        assert resilience > 0.0

    def test_resilience_complete_failure(self):
        """Test resilience approaches 0 for severe degradation."""
        from evaluation.metrics import calculate_noise_resilience

        clean_mape = 10.0
        noisy_mape = 100.0  # 10x degradation

        resilience = calculate_noise_resilience(clean_mape, noisy_mape)

        assert resilience == 0.0


class TestEvaluateForecast:
    """Tests for the evaluate_forecast function."""

    def test_evaluate_forecast_returns_all_metrics(self):
        """Test that evaluate_forecast returns all metrics."""
        from evaluation.metrics import evaluate_forecast

        actual = np.array([100, 110, 105, 115, 120, 108, 112])
        predicted = np.array([102, 108, 107, 113, 118, 110, 114])

        metrics = evaluate_forecast(actual, predicted)

        assert hasattr(metrics, "mape")
        assert hasattr(metrics, "rmse")
        assert hasattr(metrics, "mae")
        assert hasattr(metrics, "noise_resilience")

    def test_evaluate_forecast_with_clean_mape(self):
        """Test noise resilience calculation with clean MAPE."""
        from evaluation.metrics import evaluate_forecast

        actual = np.array([100, 110, 105, 115, 120, 108, 112])
        predicted = np.array([110, 120, 115, 125, 130, 118, 122])  # All +10

        metrics = evaluate_forecast(actual, predicted, clean_mape=5.0)

        # Should have lower resilience since we degraded from 5%
        assert metrics.noise_resilience < 1.0

"""
Standardized metrics for fair comparison.

Key metrics:
- MAPE: Mean Absolute Percentage Error (primary)
- RMSE: Root Mean Square Error
- MAE: Mean Absolute Error
- Noise Resilience Score: Custom metric for demo

The Noise Resilience Score is what makes this demo unique.
It measures how much accuracy degrades under noise.
"""

import numpy as np
from typing import Optional
from dataclasses import dataclass


@dataclass
class ForecastMetrics:
    """Container for forecast evaluation metrics."""
    mape: float
    rmse: float
    mae: float
    noise_resilience: float  # 0 = complete failure, 1 = no degradation
    smape: Optional[float] = None
    mase: Optional[float] = None


def calculate_mape(
    actual: np.ndarray,
    predicted: np.ndarray,
    epsilon: float = 1e-8,
) -> float:
    """
    Mean Absolute Percentage Error.

    MAPE = (1/n) * sum(|actual - predicted| / |actual|) * 100

    Args:
        actual: Actual values
        predicted: Predicted values
        epsilon: Small value to avoid division by zero

    Returns:
        MAPE as percentage
    """
    actual = np.asarray(actual).flatten()
    predicted = np.asarray(predicted).flatten()

    # Avoid division by zero
    mask = np.abs(actual) > epsilon
    if not mask.any():
        return 100.0  # Return high error if all actuals are zero

    return np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100


def calculate_smape(
    actual: np.ndarray,
    predicted: np.ndarray,
    epsilon: float = 1e-8,
) -> float:
    """
    Symmetric Mean Absolute Percentage Error.

    SMAPE = (1/n) * sum(|actual - predicted| / ((|actual| + |predicted|) / 2)) * 100

    More balanced than MAPE when dealing with values close to zero.

    Args:
        actual: Actual values
        predicted: Predicted values
        epsilon: Small value to avoid division by zero

    Returns:
        SMAPE as percentage
    """
    actual = np.asarray(actual).flatten()
    predicted = np.asarray(predicted).flatten()

    denominator = (np.abs(actual) + np.abs(predicted)) / 2 + epsilon
    return np.mean(np.abs(actual - predicted) / denominator) * 100


def calculate_rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """
    Root Mean Square Error.

    RMSE = sqrt((1/n) * sum((actual - predicted)^2))

    Args:
        actual: Actual values
        predicted: Predicted values

    Returns:
        RMSE value
    """
    actual = np.asarray(actual).flatten()
    predicted = np.asarray(predicted).flatten()
    return np.sqrt(np.mean((actual - predicted) ** 2))


def calculate_mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    """
    Mean Absolute Error.

    MAE = (1/n) * sum(|actual - predicted|)

    Args:
        actual: Actual values
        predicted: Predicted values

    Returns:
        MAE value
    """
    actual = np.asarray(actual).flatten()
    predicted = np.asarray(predicted).flatten()
    return np.mean(np.abs(actual - predicted))


def calculate_mase(
    actual: np.ndarray,
    predicted: np.ndarray,
    historical: np.ndarray,
    seasonality: int = 1,
) -> float:
    """
    Mean Absolute Scaled Error.

    Scales MAE by the in-sample MAE of a naive forecast.
    MASE < 1 means better than naive, MASE > 1 means worse.

    Args:
        actual: Actual values
        predicted: Predicted values
        historical: Historical values used for naive baseline
        seasonality: Seasonal period for naive forecast

    Returns:
        MASE value
    """
    actual = np.asarray(actual).flatten()
    predicted = np.asarray(predicted).flatten()
    historical = np.asarray(historical).flatten()

    # Calculate MAE of forecast
    forecast_mae = calculate_mae(actual, predicted)

    # Calculate MAE of naive seasonal forecast on historical data
    if len(historical) > seasonality:
        naive_errors = np.abs(historical[seasonality:] - historical[:-seasonality])
        naive_mae = np.mean(naive_errors)
    else:
        naive_mae = np.std(historical)

    if naive_mae == 0:
        return float('inf') if forecast_mae > 0 else 0.0

    return forecast_mae / naive_mae


def calculate_noise_resilience(
    clean_mape: float,
    noisy_mape: float,
    max_degradation: float = 5.0,
) -> float:
    """
    Noise Resilience Score.

    Score of 1.0 = no degradation under noise
    Score of 0.5 = accuracy halved under noise
    Score of 0.0 = complete failure under noise

    This is the KEY METRIC for the demo.

    Args:
        clean_mape: MAPE on clean data
        noisy_mape: MAPE on noisy data
        max_degradation: Maximum expected degradation factor

    Returns:
        Resilience score between 0 and 1
    """
    if noisy_mape <= clean_mape:
        return 1.0  # Actually improved (rare but possible)

    if clean_mape == 0:
        clean_mape = 0.01  # Avoid division by zero

    # Calculate relative degradation
    degradation_ratio = noisy_mape / clean_mape

    # Convert to resilience score
    # degradation_ratio = 1 -> resilience = 1
    # degradation_ratio = max_degradation -> resilience = 0
    resilience = max(0, 1 - (degradation_ratio - 1) / (max_degradation - 1))

    return min(1.0, resilience)


def evaluate_forecast(
    actual: np.ndarray,
    predicted: np.ndarray,
    clean_mape: Optional[float] = None,
    historical: Optional[np.ndarray] = None,
) -> ForecastMetrics:
    """
    Calculate all metrics for a forecast.

    Args:
        actual: Actual values
        predicted: Predicted values
        clean_mape: MAPE on clean data (for resilience calculation)
        historical: Historical data (for MASE calculation)

    Returns:
        ForecastMetrics with all calculated metrics
    """
    mape = calculate_mape(actual, predicted)
    rmse = calculate_rmse(actual, predicted)
    mae = calculate_mae(actual, predicted)
    smape = calculate_smape(actual, predicted)

    noise_resilience = 1.0
    if clean_mape is not None:
        noise_resilience = calculate_noise_resilience(clean_mape, mape)

    mase = None
    if historical is not None:
        mase = calculate_mase(actual, predicted, historical)

    return ForecastMetrics(
        mape=mape,
        rmse=rmse,
        mae=mae,
        noise_resilience=noise_resilience,
        smape=smape,
        mase=mase,
    )


def compare_forecasts(
    actual: np.ndarray,
    forecasts: dict,
    clean_forecasts: Optional[dict] = None,
) -> dict:
    """
    Compare multiple forecasts.

    Args:
        actual: Actual values
        forecasts: Dict of {model_name: predictions}
        clean_forecasts: Dict of {model_name: clean_data_metrics}

    Returns:
        Dict of {model_name: ForecastMetrics}
    """
    results = {}

    for model_name, predictions in forecasts.items():
        clean_mape = None
        if clean_forecasts and model_name in clean_forecasts:
            clean_mape = clean_forecasts[model_name].mape

        results[model_name] = evaluate_forecast(
            actual, predictions, clean_mape=clean_mape
        )

    return results


def rank_models(metrics_dict: dict, primary_metric: str = "mape") -> list:
    """
    Rank models by a metric.

    Args:
        metrics_dict: Dict of {model_name: ForecastMetrics}
        primary_metric: Metric to rank by

    Returns:
        List of (model_name, metric_value) sorted best to worst
    """
    rankings = []
    for model_name, metrics in metrics_dict.items():
        value = getattr(metrics, primary_metric)
        rankings.append((model_name, value))

    # Lower is better for error metrics, higher for resilience
    reverse = primary_metric == "noise_resilience"
    rankings.sort(key=lambda x: x[1], reverse=reverse)

    return rankings

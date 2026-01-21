"""
Standardized benchmark harness for model comparison.

This runs all models through identical test scenarios
and produces comparable results for the demo.
"""

import json
import logging
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from evaluation.metrics import (
    evaluate_forecast,
    calculate_noise_resilience,
    ForecastMetrics,
)
from evaluation.noise_injection import NoiseInjector, NoiseConfig, NOISE_SCENARIOS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class BenchmarkResult:
    """Result of a single benchmark run."""
    model_name: str
    scenario: str
    metrics: ForecastMetrics
    inference_time_ms: float
    memory_mb: float
    predictions: np.ndarray
    store_id: Optional[int] = None
    item_id: Optional[int] = None

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "model_name": self.model_name,
            "scenario": self.scenario,
            "mape": self.metrics.mape,
            "rmse": self.metrics.rmse,
            "mae": self.metrics.mae,
            "noise_resilience": self.metrics.noise_resilience,
            "inference_time_ms": self.inference_time_ms,
            "memory_mb": self.memory_mb,
            "store_id": self.store_id,
            "item_id": self.item_id,
        }


class BenchmarkRunner:
    """
    Run standardized benchmarks across all models.

    Output is a comprehensive comparison table for the demo.
    """

    def __init__(
        self,
        models: Optional[Dict[str, Any]] = None,
        load_models: bool = True,
    ):
        """
        Initialize benchmark runner.

        Args:
            models: Optional dict of {name: model_instance}
            load_models: Whether to load default models
        """
        self.models = models or {}
        self.results: List[BenchmarkResult] = []

        if load_models and not self.models:
            self._load_default_models()

    def _load_default_models(self):
        """Load all models for comparison."""
        logger.info("Loading default models for benchmark...")

        try:
            from models.lfm.forecaster import LFMForecaster
            self.models["LFM2-1.2B"] = LFMForecaster(
                model_name="LiquidAI/LFM2-1.2B-Instruct",
                load_model=False,  # Use mock for demo
            )
        except Exception as e:
            logger.warning(f"Could not load LFM: {e}")

        try:
            from models.baselines.transformer import TransformerForecaster
            self.models["Transformer"] = TransformerForecaster(load_model=False)
        except Exception as e:
            logger.warning(f"Could not load Transformer: {e}")

        try:
            from models.baselines.lstm import LSTMForecaster
            self.models["LSTM"] = LSTMForecaster(load_model=False)
        except Exception as e:
            logger.warning(f"Could not load LSTM: {e}")

        try:
            from models.baselines.chronos import ChronosForecaster
            self.models["Chronos"] = ChronosForecaster(load_model=False)
        except Exception as e:
            logger.warning(f"Could not load Chronos: {e}")

        logger.info(f"Loaded {len(self.models)} models")

    def add_model(self, name: str, model: Any):
        """Add a model to the benchmark."""
        self.models[name] = model

    def run_scenario(
        self,
        model_name: str,
        model: Any,
        historical_data: np.ndarray,
        actual_future: np.ndarray,
        scenario_name: str,
        noise_config: Optional[NoiseConfig] = None,
        clean_mape: Optional[float] = None,
        store_id: Optional[int] = None,
        item_id: Optional[int] = None,
    ) -> BenchmarkResult:
        """
        Run a single model on a single scenario.

        Args:
            model_name: Name of the model
            model: Model instance
            historical_data: Historical data
            actual_future: Actual future values
            scenario_name: Name of the noise scenario
            noise_config: Noise configuration
            clean_mape: MAPE on clean data (for resilience)
            store_id: Optional store ID
            item_id: Optional item ID

        Returns:
            BenchmarkResult
        """
        # Apply noise if specified
        if noise_config and noise_config.intensity > 0:
            injector = NoiseInjector(noise_config)
            test_data = injector.apply(historical_data.copy())
        else:
            test_data = historical_data.copy()

        # Run inference with timing
        start_time = time.perf_counter()
        try:
            result = model.forecast(test_data, horizon=len(actual_future))
            predictions = result.get("predictions", np.zeros(len(actual_future)))
            memory_mb = result.get("memory_mb", 0)
        except Exception as e:
            logger.error(f"Model {model_name} failed: {e}")
            predictions = np.full(len(actual_future), np.mean(historical_data))
            memory_mb = 0

        inference_time = (time.perf_counter() - start_time) * 1000

        # Calculate metrics
        metrics = evaluate_forecast(
            actual_future,
            predictions,
            clean_mape=clean_mape,
        )

        return BenchmarkResult(
            model_name=model_name,
            scenario=scenario_name,
            metrics=metrics,
            inference_time_ms=inference_time,
            memory_mb=memory_mb,
            predictions=predictions,
            store_id=store_id,
            item_id=item_id,
        )

    def run_single_series(
        self,
        historical_data: np.ndarray,
        actual_future: np.ndarray,
        scenarios: Optional[List[str]] = None,
        store_id: Optional[int] = None,
        item_id: Optional[int] = None,
    ) -> List[BenchmarkResult]:
        """
        Run all models on a single time series.

        Args:
            historical_data: Historical data
            actual_future: Actual future values
            scenarios: List of scenario names to run
            store_id: Optional store ID
            item_id: Optional item ID

        Returns:
            List of BenchmarkResults
        """
        scenarios = scenarios or list(NOISE_SCENARIOS.keys())
        results = []

        # First run clean scenario to get baseline MAPE
        clean_results = {}
        for model_name, model in self.models.items():
            result = self.run_scenario(
                model_name=model_name,
                model=model,
                historical_data=historical_data,
                actual_future=actual_future,
                scenario_name="clean",
                noise_config=None,
                store_id=store_id,
                item_id=item_id,
            )
            clean_results[model_name] = result.metrics.mape
            results.append(result)

        # Run noisy scenarios
        for scenario_name in scenarios:
            if scenario_name == "clean":
                continue

            noise_config = NOISE_SCENARIOS.get(scenario_name)
            if noise_config is None:
                continue

            for model_name, model in self.models.items():
                result = self.run_scenario(
                    model_name=model_name,
                    model=model,
                    historical_data=historical_data,
                    actual_future=actual_future,
                    scenario_name=scenario_name,
                    noise_config=noise_config,
                    clean_mape=clean_results[model_name],
                    store_id=store_id,
                    item_id=item_id,
                )
                results.append(result)

        return results

    def run_full_benchmark(
        self,
        test_data: pd.DataFrame,
        target_col: str = "sales",
        history_days: int = 90,
        horizon: int = 7,
        scenarios: Optional[List[str]] = None,
        max_series: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Run all models through all scenarios on test data.

        Args:
            test_data: DataFrame with columns [date, store, item, sales]
            target_col: Target column name
            history_days: Days of history to use
            horizon: Forecast horizon
            scenarios: List of scenarios to run
            max_series: Maximum number of series to test

        Returns:
            DataFrame suitable for demo visualization
        """
        logger.info("Starting full benchmark...")
        scenarios = scenarios or ["clean", "light_dropout", "moderate_dropout", "sensor_malfunction", "realistic_mix"]

        self.results = []
        series_count = 0

        # Group by store-item
        for (store, item), group in test_data.groupby(["store", "item"]):
            if max_series and series_count >= max_series:
                break

            group = group.sort_values("date").reset_index(drop=True)

            if len(group) < history_days + horizon:
                continue

            # Extract historical and actual
            historical = group[target_col].values[-(history_days + horizon):-horizon]
            actual = group[target_col].values[-horizon:]

            # Run benchmark
            series_results = self.run_single_series(
                historical_data=historical,
                actual_future=actual,
                scenarios=scenarios,
                store_id=store,
                item_id=item,
            )
            self.results.extend(series_results)
            series_count += 1

            if series_count % 10 == 0:
                logger.info(f"Processed {series_count} series...")

        logger.info(f"Benchmark complete. Tested {series_count} series.")
        return self._results_to_dataframe()

    def _results_to_dataframe(self) -> pd.DataFrame:
        """Convert results to DataFrame for analysis."""
        records = [r.to_dict() for r in self.results]
        return pd.DataFrame(records)

    def generate_report(
        self,
        output_path: str = "evaluation/reports/",
    ) -> pd.DataFrame:
        """
        Generate comprehensive benchmark report.

        Args:
            output_path: Path to save reports

        Returns:
            Summary DataFrame
        """
        if not self.results:
            logger.warning("No results to report")
            return pd.DataFrame()

        output_dir = Path(output_path)
        output_dir.mkdir(parents=True, exist_ok=True)

        df = self._results_to_dataframe()

        # Summary statistics
        summary = df.groupby(["model_name", "scenario"]).agg({
            "mape": "mean",
            "rmse": "mean",
            "mae": "mean",
            "noise_resilience": "mean",
            "inference_time_ms": "mean",
            "memory_mb": "mean",
        }).round(3)

        # Save results
        summary.to_csv(output_dir / "benchmark_summary.csv")
        df.to_csv(output_dir / "benchmark_detailed.csv", index=False)

        # Generate comparison chart data for demo
        pivot_mape = df.pivot_table(
            values="mape",
            index="model_name",
            columns="scenario",
            aggfunc="mean"
        )

        pivot_resilience = df.pivot_table(
            values="noise_resilience",
            index="model_name",
            columns="scenario",
            aggfunc="mean"
        )

        chart_data = {
            "models": list(self.models.keys()),
            "scenarios": list(df["scenario"].unique()),
            "mape_by_model_scenario": pivot_mape.to_dict(),
            "resilience_by_model_scenario": pivot_resilience.to_dict(),
        }

        with open(output_dir / "chart_data.json", "w") as f:
            json.dump(chart_data, f, indent=2, default=str)

        logger.info(f"Report saved to {output_dir}")
        return summary

    def get_comparison_table(self) -> pd.DataFrame:
        """
        Get a comparison table for the demo.

        Returns:
            DataFrame with model comparisons
        """
        if not self.results:
            return pd.DataFrame()

        df = self._results_to_dataframe()

        # Pivot for clean comparison
        comparison = df.pivot_table(
            values=["mape", "noise_resilience", "inference_time_ms"],
            index="model_name",
            columns="scenario",
            aggfunc="mean",
        ).round(2)

        return comparison


def run_quick_benchmark(
    n_series: int = 5,
    history_length: int = 90,
    horizon: int = 7,
) -> pd.DataFrame:
    """
    Run a quick benchmark with synthetic data.

    Useful for demos and testing.

    Args:
        n_series: Number of synthetic series to generate
        history_length: Length of history
        horizon: Forecast horizon

    Returns:
        Benchmark results DataFrame
    """
    logger.info(f"Running quick benchmark with {n_series} series...")

    # Generate synthetic data
    np.random.seed(42)

    runner = BenchmarkRunner()
    all_results = []

    for i in range(n_series):
        # Generate synthetic time series
        base = 100 + i * 10
        trend = np.linspace(0, 10, history_length + horizon)
        seasonality = 20 * np.sin(np.arange(history_length + horizon) * 2 * np.pi / 7)
        noise = np.random.normal(0, 5, history_length + horizon)

        series = base + trend + seasonality + noise
        series = np.maximum(0, series)

        historical = series[:history_length]
        actual = series[history_length:history_length + horizon]

        # Run benchmark
        results = runner.run_single_series(
            historical_data=historical,
            actual_future=actual,
            scenarios=["clean", "light_dropout", "moderate_dropout", "sensor_malfunction"],
            store_id=1,
            item_id=i + 1,
        )
        all_results.extend(results)

    runner.results = all_results
    summary = runner.generate_report()

    return summary


if __name__ == "__main__":
    # Run quick benchmark
    results = run_quick_benchmark(n_series=10)
    print("\nBenchmark Summary:")
    print(results)

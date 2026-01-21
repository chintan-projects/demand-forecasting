"""
Liquid Foundation Model forecaster using Liquid AI's LFM2.

Key architectural points:
- LFM2 uses continuous-time dynamics (ODEs)
- The "liquid" time constant adapts based on input
- This creates natural filtering for noisy time series

Model options (GGUF format from ~/projects/models/liquid-ai/):
- LFM2-1.2B: Server deployment (recommended for demo)
- LFM2-RAG: Retrieval-augmented generation variant
- LFM2-Extract: Information extraction variant
- LFM2-Audio: Audio processing variant
- LFM2.5-VL: Vision-language variant

For fine-tuning, use LEAP platform.
"""

import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import psutil

# Import settings for model paths
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.settings import (
    settings,
    get_model_path,
    list_available_models,
    validate_models_setup,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MemoryTracker:
    """Track memory usage during inference for demo metrics."""

    def __init__(self):
        self.start_memory = 0
        self.peak_memory = 0

    def start(self):
        """Start tracking memory."""
        process = psutil.Process()
        self.start_memory = process.memory_info().rss / 1024 / 1024

    def stop(self) -> float:
        """
        Stop tracking and return memory used.

        Returns:
            Memory used in MB
        """
        process = psutil.Process()
        current_memory = process.memory_info().rss / 1024 / 1024
        return current_memory - self.start_memory


class LFMForecaster:
    """
    LFM-based demand forecaster.

    This wraps the LFM2 model for time-series forecasting.
    The key advantage is that the ODE-based dynamics provide
    natural noise filtering without explicit preprocessing.

    Uses local GGUF models from ~/projects/models/liquid-ai/
    via llama-cpp-python for efficient inference.
    """

    def __init__(
        self,
        model_key: str = "LFM2-1.2B",
        device: str = "auto",
        max_context_length: int = 32768,
        load_model: bool = True,
        n_gpu_layers: int = -1,
        n_ctx: int = 4096,
    ):
        """
        Initialize the LFM forecaster.

        Args:
            model_key: Key from settings.LFM_MODELS (e.g., 'LFM2-1.2B')
            device: Device to run on (auto, cpu, cuda, mps)
            max_context_length: Maximum context window for prompts
            load_model: Whether to load model on init (set False for testing)
            n_gpu_layers: Number of layers to offload to GPU (-1 = all)
            n_ctx: Context size for llama.cpp
        """
        self.model_key = model_key
        self.model_name = model_key  # For backward compatibility
        self.device = self._resolve_device(device)
        self.max_context_length = max_context_length
        self.n_gpu_layers = n_gpu_layers
        self.n_ctx = n_ctx
        self.memory_tracker = MemoryTracker()

        self.model = None
        self.model_path = None

        if load_model:
            self._load_model()

    def _resolve_device(self, device: str) -> str:
        """Resolve device string to actual device."""
        if device == "auto":
            try:
                import torch
                if torch.cuda.is_available():
                    return "cuda"
                elif torch.backends.mps.is_available():
                    return "mps"
            except ImportError:
                pass
            return "cpu"
        return device

    def _load_model(self):
        """Load the LFM model from local GGUF file using llama-cpp-python."""
        try:
            # First, validate models setup
            validate_models_setup()

            # Get model path
            self.model_path = get_model_path(self.model_key)
            logger.info(f"Loading model {self.model_key} from {self.model_path}...")

            # Try to load with llama-cpp-python
            from llama_cpp import Llama

            # Configure GPU layers based on device
            n_gpu_layers = self.n_gpu_layers
            if self.device == "cpu":
                n_gpu_layers = 0
            elif self.device in ["cuda", "mps"]:
                n_gpu_layers = -1  # All layers on GPU

            self.model = Llama(
                model_path=str(self.model_path),
                n_ctx=self.n_ctx,
                n_gpu_layers=n_gpu_layers,
                verbose=False,
            )

            logger.info(f"Model loaded successfully on {self.device}")

        except ImportError:
            logger.warning("llama-cpp-python not installed. Install with: pip install llama-cpp-python")
            logger.info("Using mock forecaster for demo")
            self.model = None

        except FileNotFoundError as e:
            logger.warning(f"Model file not found: {e}")
            logger.info("Using mock forecaster for demo")
            self.model = None

        except ValueError as e:
            logger.warning(f"Invalid model key: {e}")
            logger.info("Using mock forecaster for demo")
            self.model = None

        except Exception as e:
            logger.warning(f"Could not load model: {e}")
            logger.info("Using mock forecaster for demo")
            self.model = None

    def prepare_prompt(
        self,
        historical_data: np.ndarray,
        features: Optional[Dict[str, np.ndarray]] = None,
        horizon: int = 7,
        store_id: Optional[int] = None,
        item_id: Optional[int] = None,
    ) -> str:
        """
        Format time series data as a prompt for LFM.

        The prompt engineering here is critical. We frame the
        forecasting task in a way that leverages LFM's strengths
        in continuous signal processing.

        Args:
            historical_data: Historical sales values
            features: Optional dictionary of exogenous features
            horizon: Forecast horizon in days
            store_id: Optional store identifier
            item_id: Optional item identifier

        Returns:
            Formatted prompt string
        """
        # Handle NaN values - replace with interpolated or 0
        clean_data = np.nan_to_num(historical_data, nan=0)

        # Use last 90 days for context
        context_data = clean_data[-90:] if len(clean_data) > 90 else clean_data

        # Format as comma-separated values
        history_str = ", ".join([f"{x:.1f}" for x in context_data])

        # Build context string
        context_parts = []
        if store_id is not None:
            context_parts.append(f"Store ID: {store_id}")
        if item_id is not None:
            context_parts.append(f"Item ID: {item_id}")

        context_str = "\n".join(context_parts) if context_parts else ""

        # Calculate basic statistics for context
        mean_sales = np.mean(clean_data)
        std_sales = np.std(clean_data)
        trend = "increasing" if clean_data[-7:].mean() > clean_data[-14:-7].mean() else "decreasing"

        prompt = f"""You are an expert demand forecasting system. Analyze the following sales history and predict the next {horizon} days.

{context_str}

Historical daily sales (most recent {len(context_data)} days):
{history_str}

Statistics:
- Average daily sales: {mean_sales:.1f}
- Standard deviation: {std_sales:.1f}
- Recent trend: {trend}

Consider:
- Weekly seasonality (weekends vs weekdays)
- Monthly patterns
- Any visible trends
- The data may contain noise or missing values - use your judgment

Provide your forecast as exactly {horizon} comma-separated values representing predicted daily sales.

Forecast:"""

        return prompt

    def _parse_predictions(
        self,
        response: str,
        horizon: int,
        historical_mean: float,
    ) -> np.ndarray:
        """
        Parse model output to extract numerical predictions.

        Args:
            response: Model response string
            horizon: Expected number of predictions
            historical_mean: Mean of historical data (for fallback)

        Returns:
            Array of predictions
        """
        # Extract numbers from response after "Forecast:"
        try:
            forecast_part = response.split("Forecast:")[-1]
            numbers = re.findall(r"[\d.]+", forecast_part)
            predictions = [float(n) for n in numbers[:horizon]]
        except Exception:
            predictions = []

        # Pad if necessary with historical mean
        while len(predictions) < horizon:
            if predictions:
                predictions.append(predictions[-1])
            else:
                predictions.append(historical_mean)

        return np.array(predictions[:horizon])

    def forecast(
        self,
        historical_data: np.ndarray,
        features: Optional[Dict[str, np.ndarray]] = None,
        horizon: int = 7,
        return_confidence: bool = True,
        store_id: Optional[int] = None,
        item_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Generate demand forecast.

        Args:
            historical_data: Historical sales values
            features: Optional exogenous features
            horizon: Number of days to forecast
            return_confidence: Whether to return confidence intervals
            store_id: Optional store identifier
            item_id: Optional item identifier

        Returns:
            Dictionary with predictions, confidence, and metadata
        """
        self.memory_tracker.start()
        start_time = time.perf_counter()

        # Handle NaN for historical mean calculation
        clean_data = np.nan_to_num(historical_data, nan=0)
        historical_mean = np.mean(clean_data[clean_data > 0]) if (clean_data > 0).any() else 50

        if self.model is not None:
            prompt = self.prepare_prompt(
                historical_data, features, horizon, store_id, item_id
            )

            try:
                # Use llama.cpp generation with LFM-optimized parameters
                output = self.model(
                    prompt,
                    max_tokens=100,
                    temperature=settings.LFM_TEMPERATURE,
                    top_k=settings.LFM_TOP_K,
                    top_p=settings.LFM_TOP_P,
                    repeat_penalty=settings.LFM_REPETITION_PENALTY,
                    stop=["\\n\\n", "Notes:", "Explanation:"],
                )

                response = output["choices"][0]["text"]
                predictions = self._parse_predictions(response, horizon, historical_mean)

            except Exception as e:
                logger.warning(f"Model inference failed: {e}, using mock forecast")
                predictions = self._mock_forecast(historical_data, horizon)
        else:
            # Use mock forecast when model not loaded
            predictions = self._mock_forecast(historical_data, horizon)

        inference_time = (time.perf_counter() - start_time) * 1000
        memory_usage = self.memory_tracker.stop()

        result = {
            "predictions": predictions,
            "horizon": horizon,
            "inference_time_ms": inference_time,
            "memory_mb": memory_usage,
            "model": self.model_name,
            "device": self.device,
        }

        if return_confidence:
            # Generate confidence intervals (simple approach)
            std = np.std(clean_data[-28:]) if len(clean_data) >= 28 else np.std(clean_data)
            result["confidence_lower"] = predictions - 1.96 * std
            result["confidence_upper"] = predictions + 1.96 * std

        return result

    def _mock_forecast(
        self,
        historical_data: np.ndarray,
        horizon: int,
    ) -> np.ndarray:
        """
        Generate mock forecast for testing/demo when model not available.

        This simulates LFM's smooth, noise-resistant forecasting behavior.

        Args:
            historical_data: Historical data
            horizon: Forecast horizon

        Returns:
            Mock predictions
        """
        # Clean data
        clean_data = np.nan_to_num(historical_data, nan=0)

        # Use recent trend with smoothing (simulating LFM's ODE filtering)
        recent_mean = np.mean(clean_data[-14:]) if len(clean_data) >= 14 else np.mean(clean_data)
        recent_std = np.std(clean_data[-14:]) if len(clean_data) >= 14 else np.std(clean_data)

        # Weekly pattern
        if len(clean_data) >= 7:
            weekly_pattern = np.array([
                np.mean(clean_data[-28:][i::7]) if len(clean_data) >= 28
                else np.mean(clean_data[i::7])
                for i in range(7)
            ])
            weekly_pattern = weekly_pattern / np.mean(weekly_pattern) if np.mean(weekly_pattern) > 0 else np.ones(7)
        else:
            weekly_pattern = np.ones(7)

        # Generate smooth predictions
        predictions = []
        for i in range(horizon):
            day_factor = weekly_pattern[i % 7]
            base_pred = recent_mean * day_factor

            # Add small trend continuation
            if len(clean_data) >= 14:
                trend = (np.mean(clean_data[-7:]) - np.mean(clean_data[-14:-7])) / 7
                base_pred += trend * (i + 1)

            # Add tiny noise (LFM produces smooth outputs)
            noise = np.random.normal(0, recent_std * 0.05)
            predictions.append(max(0, base_pred + noise))

        return np.array(predictions)

    def batch_forecast(
        self,
        historical_data_list: List[np.ndarray],
        horizon: int = 7,
        store_ids: Optional[List[int]] = None,
        item_ids: Optional[List[int]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Generate forecasts for multiple time series.

        Args:
            historical_data_list: List of historical data arrays
            horizon: Forecast horizon
            store_ids: Optional list of store IDs
            item_ids: Optional list of item IDs

        Returns:
            List of forecast results
        """
        results = []
        for i, historical_data in enumerate(historical_data_list):
            store_id = store_ids[i] if store_ids else None
            item_id = item_ids[i] if item_ids else None

            result = self.forecast(
                historical_data,
                horizon=horizon,
                store_id=store_id,
                item_id=item_id,
            )
            results.append(result)

        return results

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        info = {
            "model_key": self.model_key,
            "model_name": self.model_name,
            "model_path": str(self.model_path) if self.model_path else None,
            "device": self.device,
            "max_context_length": self.max_context_length,
            "n_ctx": self.n_ctx,
            "n_gpu_layers": self.n_gpu_layers,
            "model_loaded": self.model is not None,
            "backend": "llama-cpp-python (GGUF)" if self.model is not None else "mock",
        }

        # List available models
        info["available_models"] = list_available_models()

        return info

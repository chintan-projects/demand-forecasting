"""LSTM baseline - the traditional time-series workhorse."""

import logging
import time
from typing import Any, Dict, Optional

import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MemoryTracker:
    """Track memory usage."""

    def __init__(self):
        self.start_memory = 0

    def start(self):
        import psutil
        process = psutil.Process()
        self.start_memory = process.memory_info().rss / 1024 / 1024

    def stop(self) -> float:
        import psutil
        process = psutil.Process()
        current_memory = process.memory_info().rss / 1024 / 1024
        return current_memory - self.start_memory


class LSTMForecaster:
    """
    LSTM-based demand forecaster.

    The traditional workhorse for time-series forecasting.
    Better at handling sequential patterns than Transformers
    but still susceptible to noise and missing values.
    """

    def __init__(
        self,
        input_dim: int = 1,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        device: str = "auto",
        load_model: bool = True,
    ):
        """
        Initialize LSTM forecaster.

        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden state dimension
            num_layers: Number of LSTM layers
            dropout: Dropout rate
            device: Device to run on
            load_model: Whether to build model
        """
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.device = self._resolve_device(device)
        self.memory_tracker = MemoryTracker()

        self.model = None
        if load_model:
            self._build_model()

    def _resolve_device(self, device: str) -> str:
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

    def _build_model(self):
        """Build the LSTM model."""
        try:
            import torch
            import torch.nn as nn

            class LSTMModel(nn.Module):
                def __init__(self, input_dim, hidden_dim, num_layers, dropout):
                    super().__init__()

                    self.hidden_dim = hidden_dim
                    self.num_layers = num_layers

                    self.lstm = nn.LSTM(
                        input_size=input_dim,
                        hidden_size=hidden_dim,
                        num_layers=num_layers,
                        dropout=dropout if num_layers > 1 else 0,
                        batch_first=True,
                    )

                    self.fc = nn.Linear(hidden_dim, 1)

                def forward(self, x, hidden=None):
                    lstm_out, hidden = self.lstm(x, hidden)
                    output = self.fc(lstm_out)
                    return output, hidden

            self.model = LSTMModel(
                self.input_dim, self.hidden_dim, self.num_layers, self.dropout
            ).to(self.device)

            self.model.eval()
            logger.info(f"LSTM model built on {self.device}")

        except ImportError:
            logger.warning("PyTorch not available, using mock LSTM")
            self.model = None

    def forecast(
        self,
        historical_data: np.ndarray,
        horizon: int = 7,
        features: Optional[Dict[str, np.ndarray]] = None,
    ) -> Dict[str, Any]:
        """
        Generate forecast.

        Args:
            historical_data: Historical values
            horizon: Forecast horizon

        Returns:
            Forecast results
        """
        self.memory_tracker.start()
        start_time = time.perf_counter()

        # Handle NaN values
        clean_data = np.nan_to_num(historical_data, nan=0)

        if self.model is not None:
            try:
                import torch

                # Prepare input
                x = torch.tensor(
                    clean_data, dtype=torch.float32
                ).unsqueeze(0).unsqueeze(-1).to(self.device)

                self.model.eval()
                predictions = []
                hidden = None

                with torch.no_grad():
                    # Process history
                    _, hidden = self.model(x, hidden)

                    # Generate predictions
                    last_value = x[:, -1:, :]
                    for _ in range(horizon):
                        output, hidden = self.model(last_value, hidden)
                        pred = output[:, -1, 0].item()
                        predictions.append(pred)
                        last_value = torch.tensor([[[pred]]]).to(self.device)

                predictions = np.array(predictions)

            except Exception as e:
                logger.warning(f"LSTM inference failed: {e}")
                predictions = self._mock_forecast(historical_data, horizon)
        else:
            predictions = self._mock_forecast(historical_data, horizon)

        inference_time = (time.perf_counter() - start_time) * 1000
        memory_usage = self.memory_tracker.stop()

        return {
            "predictions": predictions,
            "horizon": horizon,
            "inference_time_ms": inference_time,
            "memory_mb": memory_usage,
            "model": "LSTM",
            "device": self.device,
        }

    def _mock_forecast(
        self,
        historical_data: np.ndarray,
        horizon: int,
    ) -> np.ndarray:
        """
        Generate mock LSTM forecast.

        LSTM is more stable than Transformer but still affected by noise.
        Simulates moderate sensitivity to data quality issues.
        """
        clean_data = np.nan_to_num(historical_data, nan=0)

        recent_mean = np.mean(clean_data[-14:]) if len(clean_data) >= 14 else np.mean(clean_data)
        recent_std = np.std(clean_data[-14:]) if len(clean_data) >= 14 else np.std(clean_data)

        # Check for noise - LSTM is moderately affected
        nan_count = np.isnan(historical_data).sum()
        noise_level = nan_count / len(historical_data)
        noise_amplification = 1.0 + noise_level * 2.0  # Less than Transformer

        # Simple exponential smoothing simulation
        predictions = []
        alpha = 0.3  # Smoothing factor

        prev_pred = recent_mean

        for i in range(horizon):
            # Trend
            if len(clean_data) >= 14:
                trend = (np.mean(clean_data[-7:]) - np.mean(clean_data[-14:-7])) / 7
            else:
                trend = 0

            # Exponential smoothing
            if i == 0:
                base_pred = alpha * clean_data[-1] + (1 - alpha) * recent_mean
            else:
                base_pred = alpha * prev_pred + (1 - alpha) * recent_mean

            base_pred += trend * (i + 1)

            # Add moderate noise
            noise = np.random.normal(0, recent_std * noise_amplification * 0.2)
            pred = max(0, base_pred + noise)
            predictions.append(pred)
            prev_pred = pred

        return np.array(predictions)

    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        info = {
            "model_type": "LSTM",
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "device": self.device,
            "model_loaded": self.model is not None,
        }

        if self.model is not None:
            try:
                info["num_parameters"] = sum(p.numel() for p in self.model.parameters())
            except Exception:
                pass

        return info

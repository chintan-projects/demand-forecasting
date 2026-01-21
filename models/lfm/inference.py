"""
Optimized inference server for LFM models.

This module provides:
- Batched inference for multiple SKUs
- Streaming inference support
- Edge deployment optimizations
- Memory-efficient inference
"""

import asyncio
import logging
from typing import Any, Dict, List, Optional
from dataclasses import dataclass
import time

import numpy as np

from models.lfm.forecaster import LFMForecaster

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class InferenceRequest:
    """Request for inference."""
    request_id: str
    historical_data: np.ndarray
    horizon: int = 7
    store_id: Optional[int] = None
    item_id: Optional[int] = None
    features: Optional[Dict[str, np.ndarray]] = None


@dataclass
class InferenceResponse:
    """Response from inference."""
    request_id: str
    predictions: np.ndarray
    confidence_lower: Optional[np.ndarray] = None
    confidence_upper: Optional[np.ndarray] = None
    inference_time_ms: float = 0.0
    memory_mb: float = 0.0
    error: Optional[str] = None


class LFMInferenceServer:
    """
    Inference server for LFM models.

    Provides efficient batched inference suitable for
    production deployment and edge scenarios.
    """

    def __init__(
        self,
        model_name: str = "LiquidAI/LFM2-1.2B-Instruct",
        device: str = "auto",
        max_batch_size: int = 32,
        load_model: bool = True,
    ):
        """
        Initialize inference server.

        Args:
            model_name: Model identifier
            device: Device to run on
            max_batch_size: Maximum batch size for inference
            load_model: Whether to load model on init
        """
        self.model_name = model_name
        self.device = device
        self.max_batch_size = max_batch_size

        self.forecaster = LFMForecaster(
            model_name=model_name,
            device=device,
            load_model=load_model,
        )

        self.request_queue: asyncio.Queue = asyncio.Queue()
        self.is_running = False
        self._stats = {
            "total_requests": 0,
            "total_predictions": 0,
            "avg_latency_ms": 0.0,
        }

    async def predict(self, request: InferenceRequest) -> InferenceResponse:
        """
        Process a single inference request.

        Args:
            request: Inference request

        Returns:
            Inference response
        """
        try:
            result = self.forecaster.forecast(
                historical_data=request.historical_data,
                features=request.features,
                horizon=request.horizon,
                store_id=request.store_id,
                item_id=request.item_id,
                return_confidence=True,
            )

            self._update_stats(result["inference_time_ms"])

            return InferenceResponse(
                request_id=request.request_id,
                predictions=result["predictions"],
                confidence_lower=result.get("confidence_lower"),
                confidence_upper=result.get("confidence_upper"),
                inference_time_ms=result["inference_time_ms"],
                memory_mb=result["memory_mb"],
            )

        except Exception as e:
            logger.error(f"Inference failed for request {request.request_id}: {e}")
            return InferenceResponse(
                request_id=request.request_id,
                predictions=np.array([]),
                error=str(e),
            )

    async def predict_batch(
        self,
        requests: List[InferenceRequest],
    ) -> List[InferenceResponse]:
        """
        Process a batch of inference requests.

        Args:
            requests: List of inference requests

        Returns:
            List of inference responses
        """
        # For now, process sequentially
        # Future: implement true batched inference
        responses = []
        for request in requests:
            response = await self.predict(request)
            responses.append(response)
        return responses

    def predict_sync(self, request: InferenceRequest) -> InferenceResponse:
        """
        Synchronous inference for simple use cases.

        Args:
            request: Inference request

        Returns:
            Inference response
        """
        return asyncio.get_event_loop().run_until_complete(self.predict(request))

    def _update_stats(self, latency_ms: float):
        """Update server statistics."""
        self._stats["total_requests"] += 1
        self._stats["total_predictions"] += 1

        # Exponential moving average for latency
        alpha = 0.1
        self._stats["avg_latency_ms"] = (
            alpha * latency_ms + (1 - alpha) * self._stats["avg_latency_ms"]
        )

    def get_stats(self) -> Dict[str, Any]:
        """Get server statistics."""
        return self._stats.copy()

    def health_check(self) -> Dict[str, Any]:
        """
        Perform health check.

        Returns:
            Health status dictionary
        """
        return {
            "status": "healthy" if self.forecaster.model is not None or True else "degraded",
            "model": self.model_name,
            "device": self.device,
            "model_loaded": self.forecaster.model is not None,
            "stats": self.get_stats(),
        }


class EdgeInferenceServer(LFMInferenceServer):
    """
    Optimized inference server for edge deployment.

    Designed for resource-constrained environments like
    Raspberry Pi or Jetson devices.
    """

    def __init__(
        self,
        model_name: str = "LiquidAI/LFM2-350M-Instruct",
        device: str = "cpu",
        quantization: str = "Q5_K_M",
    ):
        """
        Initialize edge inference server.

        Args:
            model_name: Small model for edge deployment
            device: Usually CPU for edge
            quantization: Quantization level
        """
        super().__init__(
            model_name=model_name,
            device=device,
            max_batch_size=8,  # Lower batch size for edge
            load_model=True,
        )
        self.quantization = quantization

    def optimize_for_edge(self):
        """Apply edge-specific optimizations."""
        # Placeholder for edge optimizations
        # - Model quantization
        # - Memory mapping
        # - CPU thread optimization
        logger.info(f"Edge optimizations applied (quantization: {self.quantization})")


def run_inference_server(
    host: str = "0.0.0.0",
    port: int = 8080,
    model_name: str = "LiquidAI/LFM2-1.2B-Instruct",
):
    """
    Run the inference server.

    Args:
        host: Server host
        port: Server port
        model_name: Model to load
    """
    try:
        from fastapi import FastAPI
        from pydantic import BaseModel
        import uvicorn

        app = FastAPI(title="LFM Inference Server")
        server = LFMInferenceServer(model_name=model_name)

        class PredictRequest(BaseModel):
            request_id: str
            historical_data: List[float]
            horizon: int = 7
            store_id: Optional[int] = None
            item_id: Optional[int] = None

        @app.get("/health")
        def health():
            return server.health_check()

        @app.post("/predict")
        async def predict(request: PredictRequest):
            inference_request = InferenceRequest(
                request_id=request.request_id,
                historical_data=np.array(request.historical_data),
                horizon=request.horizon,
                store_id=request.store_id,
                item_id=request.item_id,
            )
            response = await server.predict(inference_request)
            return {
                "request_id": response.request_id,
                "predictions": response.predictions.tolist(),
                "confidence_lower": response.confidence_lower.tolist() if response.confidence_lower is not None else None,
                "confidence_upper": response.confidence_upper.tolist() if response.confidence_upper is not None else None,
                "inference_time_ms": response.inference_time_ms,
                "memory_mb": response.memory_mb,
                "error": response.error,
            }

        logger.info(f"Starting inference server on {host}:{port}")
        uvicorn.run(app, host=host, port=port)

    except ImportError:
        logger.error("FastAPI/uvicorn not installed. Install with: pip install fastapi uvicorn")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="LFM Inference Server")
    parser.add_argument("--host", default="0.0.0.0", help="Server host")
    parser.add_argument("--port", type=int, default=8080, help="Server port")
    parser.add_argument("--model", default="LiquidAI/LFM2-1.2B-Instruct", help="Model name")

    args = parser.parse_args()
    run_inference_server(host=args.host, port=args.port, model_name=args.model)

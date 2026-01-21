"""
Model registration and loading utilities.

Provides a unified interface for loading and managing
different forecasting models.
"""

import logging
from typing import Any, Dict, Optional, Type

from config.model_configs import get_model_config, ModelConfig

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Model registry
_MODEL_REGISTRY: Dict[str, Type] = {}


def register_model(name: str, model_class: Type):
    """
    Register a model class.

    Args:
        name: Model name
        model_class: Model class
    """
    _MODEL_REGISTRY[name] = model_class
    logger.debug(f"Registered model: {name}")


def get_model(name: str, **kwargs) -> Any:
    """
    Get a model instance by name.

    Args:
        name: Model name
        **kwargs: Additional arguments for model initialization

    Returns:
        Model instance
    """
    # Try registry first
    if name in _MODEL_REGISTRY:
        return _MODEL_REGISTRY[name](**kwargs)

    # Try loading by type
    model_config = get_model_config(name)

    if model_config is None:
        raise ValueError(f"Unknown model: {name}. Available: {list_models()}")

    # Load appropriate model class
    if model_config.is_lfm or name.startswith("LFM"):
        from models.lfm.forecaster import LFMForecaster
        from config.settings import settings
        # Use model_key for local GGUF models (model_id maps to settings.LFM_MODELS keys)
        model_key = model_config.model_id if model_config.model_id in settings.LFM_MODELS else settings.DEFAULT_LFM_MODEL
        return LFMForecaster(model_key=model_key, **kwargs)

    elif name == "Transformer":
        from models.baselines.transformer import TransformerForecaster
        return TransformerForecaster(**{**model_config.parameters, **kwargs})

    elif name == "LSTM":
        from models.baselines.lstm import LSTMForecaster
        return LSTMForecaster(**{**model_config.parameters, **kwargs})

    elif name == "Chronos":
        from models.baselines.chronos import ChronosForecaster
        return ChronosForecaster(
            model_size=model_config.parameters.get("model_size", "base"),
            **kwargs
        )

    elif name == "Prophet":
        from models.baselines.prophet import ProphetForecaster
        return ProphetForecaster(**{**model_config.parameters, **kwargs})

    else:
        raise ValueError(f"No loader for model: {name}")


def list_models() -> list:
    """List all available models."""
    from config.model_configs import get_all_configs
    configs = get_all_configs()
    return list(configs.keys()) + list(_MODEL_REGISTRY.keys())


def get_model_info(name: str) -> Optional[Dict[str, Any]]:
    """Get information about a model."""
    from config.model_configs import get_model_config
    config = get_model_config(name)
    if config:
        return config.to_dict()
    return None


class ModelRegistry:
    """
    Centralized model registry for managing forecasting models.

    Provides lazy loading and caching of models.
    """

    def __init__(self):
        self._loaded_models: Dict[str, Any] = {}

    def get(self, name: str, **kwargs) -> Any:
        """
        Get a model, loading if necessary.

        Args:
            name: Model name
            **kwargs: Model initialization arguments

        Returns:
            Model instance
        """
        cache_key = f"{name}_{hash(frozenset(kwargs.items()))}"

        if cache_key not in self._loaded_models:
            logger.info(f"Loading model: {name}")
            self._loaded_models[cache_key] = get_model(name, **kwargs)

        return self._loaded_models[cache_key]

    def unload(self, name: str):
        """Unload a model to free memory."""
        keys_to_remove = [k for k in self._loaded_models if k.startswith(name)]
        for key in keys_to_remove:
            del self._loaded_models[key]
            logger.info(f"Unloaded model: {key}")

    def unload_all(self):
        """Unload all models."""
        self._loaded_models.clear()
        logger.info("Unloaded all models")

    def list_loaded(self) -> list:
        """List currently loaded models."""
        return list(self._loaded_models.keys())

    def list_available(self) -> list:
        """List all available models."""
        return list_models()


# Global registry instance
model_registry = ModelRegistry()

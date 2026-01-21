"""Model hyperparameters and configurations."""

from dataclasses import dataclass
from typing import Dict, Any, Optional


@dataclass
class ModelConfig:
    """Configuration for a forecasting model."""

    name: str
    model_id: str
    description: str
    parameters: Dict[str, Any]
    device_requirements: Dict[str, Any]
    is_lfm: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            "name": self.name,
            "model_id": self.model_id,
            "description": self.description,
            "parameters": self.parameters,
            "device_requirements": self.device_requirements,
            "is_lfm": self.is_lfm,
        }


# LFM Model Configurations
# These use local GGUF models from ~/projects/models/liquid-ai/
# Model IDs correspond to keys in settings.LFM_MODELS
LFM_CONFIGS: Dict[str, ModelConfig] = {
    "LFM2-1.2B": ModelConfig(
        name="LFM2-1.2B",
        model_id="LFM2-1.2B",  # Key into settings.LFM_MODELS
        description="Server deployment model - recommended for demo (Q4_K_M quantized)",
        parameters={
            "temperature": 0.1,
            "top_k": 50,
            "top_p": 0.1,
            "repetition_penalty": 1.05,
            "max_new_tokens": 100,
        },
        device_requirements={
            "min_ram_gb": 4,
            "recommended_ram_gb": 8,
            "supports_cpu": True,
            "supports_gpu": True,
            "supports_mps": True,
        },
        is_lfm=True,
    ),
    "LFM2-RAG": ModelConfig(
        name="LFM2-RAG",
        model_id="LFM2-RAG",  # Key into settings.LFM_MODELS
        description="Retrieval-augmented generation variant (Q4_K_M quantized)",
        parameters={
            "temperature": 0.1,
            "top_k": 50,
            "top_p": 0.1,
            "repetition_penalty": 1.05,
            "max_new_tokens": 100,
        },
        device_requirements={
            "min_ram_gb": 4,
            "recommended_ram_gb": 8,
            "supports_cpu": True,
            "supports_gpu": True,
            "supports_mps": True,
        },
        is_lfm=True,
    ),
    "LFM2-Extract": ModelConfig(
        name="LFM2-Extract",
        model_id="LFM2-Extract",  # Key into settings.LFM_MODELS
        description="Information extraction variant (Q4_K_M quantized)",
        parameters={
            "temperature": 0.1,
            "top_k": 50,
            "top_p": 0.1,
            "repetition_penalty": 1.05,
            "max_new_tokens": 100,
        },
        device_requirements={
            "min_ram_gb": 4,
            "recommended_ram_gb": 8,
            "supports_cpu": True,
            "supports_gpu": True,
            "supports_mps": True,
        },
        is_lfm=True,
    ),
    "LFM2-Audio": ModelConfig(
        name="LFM2-Audio",
        model_id="LFM2-Audio",  # Key into settings.LFM_MODELS
        description="Audio processing variant (Q8_0 quantized)",
        parameters={
            "temperature": 0.1,
            "top_k": 50,
            "top_p": 0.1,
            "repetition_penalty": 1.05,
            "max_new_tokens": 100,
        },
        device_requirements={
            "min_ram_gb": 6,
            "recommended_ram_gb": 12,
            "supports_cpu": True,
            "supports_gpu": True,
            "supports_mps": True,
        },
        is_lfm=True,
    ),
    "LFM2.5-VL": ModelConfig(
        name="LFM2.5-VL",
        model_id="LFM2.5-VL",  # Key into settings.LFM_MODELS
        description="Vision-language model (Q8_0 quantized)",
        parameters={
            "temperature": 0.1,
            "top_k": 50,
            "top_p": 0.1,
            "repetition_penalty": 1.05,
            "max_new_tokens": 100,
        },
        device_requirements={
            "min_ram_gb": 6,
            "recommended_ram_gb": 12,
            "supports_cpu": True,
            "supports_gpu": True,
            "supports_mps": True,
        },
        is_lfm=True,
    ),
}

# Baseline Model Configurations
# Organized by comparison category for time-series forecasting
#
# COMPARISON FRAMEWORK:
# 1. Foundation Models (LFM's direct competitors)
#    - Chronos-T5: Amazon's purpose-built forecaster
#    - Lag-Llama: Open-source probabilistic forecaster
#    - TimeGPT: Commercial API (Nixtla)
#
# 2. Specialized Deep Learning
#    - N-BEATS: Pure DL, no hand-crafted features
#    - DeepAR: Amazon's probabilistic RNN
#    - TFT: Google's interpretable model
#
# 3. Classical/Statistical
#    - Prophet: Facebook's decomposable model
#    - ARIMA: Traditional statistical baseline
#
BASELINE_CONFIGS: Dict[str, ModelConfig] = {
    # === FOUNDATION MODELS (Primary Comparison) ===
    "Chronos-T5": ModelConfig(
        name="Chronos-T5",
        model_id="amazon/chronos-t5-base",
        description="Amazon Chronos - LFM's primary competitor, purpose-built for forecasting",
        parameters={
            "model_size": "base",  # tiny, mini, small, base, large
            "num_samples": 20,
            "prediction_length": 7,
            "context_length": 512,
        },
        device_requirements={
            "min_ram_gb": 4,
            "recommended_ram_gb": 8,
            "supports_cpu": True,
            "supports_gpu": True,
            "supports_mps": False,  # T5 has MPS issues
        },
        is_lfm=False,
    ),
    "Lag-Llama": ModelConfig(
        name="Lag-Llama",
        model_id="time-series-foundation-models/Lag-Llama",
        description="Open-source foundation model for probabilistic forecasting",
        parameters={
            "prediction_length": 7,
            "context_length": 32,
            "num_samples": 100,
        },
        device_requirements={
            "min_ram_gb": 4,
            "recommended_ram_gb": 8,
            "supports_cpu": True,
            "supports_gpu": True,
            "supports_mps": True,
        },
        is_lfm=False,
    ),

    # === SPECIALIZED DEEP LEARNING ===
    "N-BEATS": ModelConfig(
        name="N-BEATS",
        model_id="pytorch-forecasting/nbeats",
        description="Pure deep learning baseline - no hand-crafted features",
        parameters={
            "stack_types": ["trend", "seasonality"],
            "num_blocks": [3, 3],
            "num_layers": 4,
            "layer_size": 512,
        },
        device_requirements={
            "min_ram_gb": 4,
            "recommended_ram_gb": 8,
            "supports_cpu": True,
            "supports_gpu": True,
            "supports_mps": True,
        },
        is_lfm=False,
    ),
    "DeepAR": ModelConfig(
        name="DeepAR",
        model_id="gluonts/deepar",
        description="Amazon's probabilistic RNN for forecasting",
        parameters={
            "prediction_length": 7,
            "context_length": 28,
            "num_layers": 2,
            "hidden_size": 40,
            "dropout_rate": 0.1,
        },
        device_requirements={
            "min_ram_gb": 4,
            "recommended_ram_gb": 8,
            "supports_cpu": True,
            "supports_gpu": True,
            "supports_mps": False,
        },
        is_lfm=False,
    ),
    "Transformer": ModelConfig(
        name="Transformer",
        model_id="custom/transformer-forecaster",
        description="Generic transformer baseline - demonstrates attention limitations",
        parameters={
            "d_model": 256,
            "nhead": 8,
            "num_layers": 6,
            "dim_feedforward": 1024,
            "dropout": 0.1,
            "max_seq_length": 512,
        },
        device_requirements={
            "min_ram_gb": 4,
            "recommended_ram_gb": 8,
            "supports_cpu": True,
            "supports_gpu": True,
            "supports_mps": True,
        },
        is_lfm=False,
    ),

    # === CLASSICAL/STATISTICAL ===
    "Prophet": ModelConfig(
        name="Prophet",
        model_id="facebook/prophet",
        description="Facebook Prophet - industry standard interpretable forecasting",
        parameters={
            "yearly_seasonality": True,
            "weekly_seasonality": True,
            "daily_seasonality": False,
            "changepoint_prior_scale": 0.05,
            "seasonality_mode": "multiplicative",
        },
        device_requirements={
            "min_ram_gb": 2,
            "recommended_ram_gb": 4,
            "supports_cpu": True,
            "supports_gpu": False,
            "supports_mps": False,
        },
        is_lfm=False,
    ),

    # === LEGACY (for backward compatibility) ===
    "LSTM": ModelConfig(
        name="LSTM",
        model_id="custom/lstm-forecaster",
        description="Traditional LSTM baseline",
        parameters={
            "hidden_dim": 128,
            "num_layers": 2,
            "dropout": 0.2,
            "bidirectional": False,
        },
        device_requirements={
            "min_ram_gb": 2,
            "recommended_ram_gb": 4,
            "supports_cpu": True,
            "supports_gpu": True,
            "supports_mps": True,
        },
        is_lfm=False,
    ),
}


def get_model_config(model_name: str) -> Optional[ModelConfig]:
    """Get configuration for a model by name."""
    if model_name in LFM_CONFIGS:
        return LFM_CONFIGS[model_name]
    if model_name in BASELINE_CONFIGS:
        return BASELINE_CONFIGS[model_name]
    return None


def get_all_configs() -> Dict[str, ModelConfig]:
    """Get all model configurations."""
    return {**LFM_CONFIGS, **BASELINE_CONFIGS}

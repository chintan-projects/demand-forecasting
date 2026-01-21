"""Global configuration settings."""

import os
from pydantic_settings import BaseSettings
from typing import Optional
from pathlib import Path


def _get_local_models_dir() -> Path:
    """
    Auto-detect models directory following ~/projects/CLAUDE.md conventions.

    Priority:
    1. LOCAL_MODELS_DIR environment variable
    2. Container path: ~/mnt/projects/models
    3. Standard path: ~/projects/models
    """
    _home = Path.home()
    _standard = _home / "projects" / "models"
    _container = _home / "mnt" / "projects" / "models"

    return Path(os.environ.get(
        "LOCAL_MODELS_DIR",
        _container if _container.exists() else _standard
    ))


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Project paths
    PROJECT_ROOT: Path = Path(__file__).parent.parent
    DATA_PATH: Path = PROJECT_ROOT / "data"
    LOGS_PATH: Path = PROJECT_ROOT / "compliance" / "logs"

    # Local models directory (centralized, not duplicated)
    # Following ~/projects/CLAUDE.md conventions
    LOCAL_MODELS_DIR: Path = _get_local_models_dir()

    # Available local LFM models (GGUF format)
    # These reference ~/projects/models/liquid-ai/
    LFM_MODELS: dict = {
        "LFM2-1.2B": "liquid-ai/LFM2-1.2B-Q4_K_M.gguf",
        "LFM2-RAG": "liquid-ai/LFM2-1.2B-RAG-Q4_K_M.gguf",
        "LFM2-Extract": "liquid-ai/LFM2-1.2B-Extract-Q4_K_M.gguf",
        "LFM2-Audio": "liquid-ai/LFM2-Audio-1.5B-Q8_0.gguf",
        "LFM2.5-VL": "liquid-ai/lfm2.5-vl/LFM2.5-VL-1.6B-Q8_0.gguf",
    }

    # Model settings
    DEFAULT_LFM_MODEL: str = "LFM2-1.2B"  # Key into LFM_MODELS
    DEFAULT_DEVICE: str = "auto"
    MAX_CONTEXT_LENGTH: int = 32768

    # Forecasting settings
    FORECAST_HORIZON: int = 7
    HISTORY_LENGTH: int = 90
    SEQUENCE_LENGTH: int = 28

    # Demo settings
    DEMO_PORT: int = 8501
    API_PORT: int = 8000

    # Compliance
    AUDIT_LOG_PATH: str = "compliance/logs/"
    ENABLE_AUDIT_LOGGING: bool = True

    # API Keys (load from environment)
    KAGGLE_USERNAME: Optional[str] = None
    KAGGLE_KEY: Optional[str] = None
    OPENWEATHER_API_KEY: Optional[str] = None

    # LFM Generation parameters
    LFM_TEMPERATURE: float = 0.1
    LFM_TOP_K: int = 50
    LFM_TOP_P: float = 0.1
    LFM_REPETITION_PENALTY: float = 1.05

    # Retry settings
    MAX_RETRIES: int = 3
    RETRY_DELAY: float = 1.0

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()


def get_model_path(model_key: str) -> Path:
    """
    Get the full path to a local model.

    Args:
        model_key: Key from LFM_MODELS (e.g., 'LFM2-1.2B')

    Returns:
        Full path to the model file

    Raises:
        ValueError: If model key not found
        FileNotFoundError: If model file doesn't exist
    """
    if model_key not in settings.LFM_MODELS:
        available = list(settings.LFM_MODELS.keys())
        raise ValueError(
            f"Unknown model: {model_key}. Available: {available}"
        )

    relative_path = settings.LFM_MODELS[model_key]
    full_path = settings.LOCAL_MODELS_DIR / relative_path

    if not full_path.exists():
        raise FileNotFoundError(
            f"Model not found at {full_path}. "
            f"Please ensure the model is downloaded to ~/projects/models/"
        )

    return full_path


def list_available_models() -> dict:
    """
    List all configured models and their availability.

    Returns:
        Dict of {model_key: {'path': str, 'exists': bool}}
    """
    result = {}
    for key, relative_path in settings.LFM_MODELS.items():
        full_path = settings.LOCAL_MODELS_DIR / relative_path
        result[key] = {
            'path': str(full_path),
            'exists': full_path.exists(),
        }
    return result


def validate_models_setup():
    """Validate that models directory and at least one model exists."""
    if not settings.LOCAL_MODELS_DIR.exists():
        print(f"WARNING: Models directory not found at {settings.LOCAL_MODELS_DIR}")
        print("Models will use mock implementations for demo.")
        return False

    available = list_available_models()
    existing = [k for k, v in available.items() if v['exists']]

    if not existing:
        print(f"WARNING: No models found in {settings.LOCAL_MODELS_DIR}")
        print("Available model slots:")
        for key, info in available.items():
            print(f"  - {key}: {info['path']}")
        print("\nModels will use mock implementations for demo.")
        return False

    print(f"Found {len(existing)} models: {existing}")
    return True

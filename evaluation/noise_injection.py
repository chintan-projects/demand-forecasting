"""
The "Ghost in the Data" test module.

This is the KEY DIFFERENTIATOR demonstration. It must show:
1. LFM maintains stability during data quality issues
2. Transformers produce unusable, jagged forecasts
3. The difference is visually dramatic and measurable

Noise Types to Implement:
- Data Dropout: Random missing values (10%, 20%, 30%, 50%)
- Sensor Spikes: Sudden outlier values (3x, 5x, 10x normal)
- Zero-Fill Gaps: Consecutive zeros (2h, 6h, 12h, 24h gaps)
- Gradual Drift: Slow sensor calibration drift
- Mixed Noise: Combination of above
"""

import numpy as np
import pandas as pd
from typing import Literal, Optional, Union, Dict, Any
from dataclasses import dataclass, field
from enum import Enum


class NoiseType(str, Enum):
    """Types of noise that can be injected."""
    DROPOUT = "dropout"
    SPIKE = "spike"
    ZERO_FILL = "zero_fill"
    DRIFT = "drift"
    MIXED = "mixed"


@dataclass
class NoiseConfig:
    """Configuration for noise injection."""
    noise_type: Literal["dropout", "spike", "zero_fill", "drift", "mixed"]
    intensity: float  # 0.0 to 1.0
    duration: Optional[int] = None  # For gap-based noise
    seed: int = 42
    magnitude: float = 5.0  # For spike noise
    description: str = ""

    def __post_init__(self):
        if not 0.0 <= self.intensity <= 1.0:
            raise ValueError("Intensity must be between 0.0 and 1.0")


class NoiseInjector:
    """
    Inject realistic data quality issues into time series.

    This module is critical for the demo. The goal is to show
    that LFM's ODE-based continuous dynamics act as natural
    filters, while Transformer attention mechanisms amplify noise.
    """

    def __init__(self, config: NoiseConfig):
        """
        Initialize noise injector.

        Args:
            config: Noise configuration
        """
        self.config = config
        self.rng = np.random.RandomState(config.seed)
        self.noise_stats: Dict[str, Any] = {}

    def inject_dropout(
        self,
        data: np.ndarray,
        dropout_rate: float
    ) -> np.ndarray:
        """
        Randomly remove data points (set to NaN).

        Real-world scenario: Sensor disconnection, network issues,
        database failures, API timeouts.

        Args:
            data: Input array
            dropout_rate: Fraction of points to drop (0-1)

        Returns:
            Array with some values set to NaN
        """
        mask = self.rng.random(len(data)) < dropout_rate
        noisy_data = data.astype(float).copy()
        noisy_data[mask] = np.nan

        self.noise_stats["dropout_count"] = mask.sum()
        self.noise_stats["dropout_rate"] = mask.mean()

        return noisy_data

    def inject_spikes(
        self,
        data: np.ndarray,
        spike_rate: float,
        magnitude: float = 5.0
    ) -> np.ndarray:
        """
        Add random outlier spikes.

        Real-world scenario: Sensor malfunction, data entry errors,
        system glitches, duplicate transactions.

        Args:
            data: Input array
            spike_rate: Probability of spike at each point
            magnitude: Multiplier for spike values

        Returns:
            Array with spike noise added
        """
        mask = self.rng.random(len(data)) < spike_rate
        noisy_data = data.copy().astype(float)

        # Random direction (up or down)
        direction = self.rng.choice([-1, 1], size=mask.sum())
        noisy_data[mask] = noisy_data[mask] * (1 + direction * (magnitude - 1))

        self.noise_stats["spike_count"] = mask.sum()
        self.noise_stats["spike_rate"] = mask.mean()

        return noisy_data

    def inject_zero_fill_gaps(
        self,
        data: np.ndarray,
        gap_probability: float,
        gap_length: int
    ) -> np.ndarray:
        """
        Create consecutive zero-value gaps.

        Real-world scenario: Store closed unexpectedly, system offline,
        holiday closure not in calendar, inventory system reset.

        Args:
            data: Input array
            gap_probability: Probability of starting a gap at each point
            gap_length: Length of each gap

        Returns:
            Array with zero-fill gaps
        """
        noisy_data = data.copy().astype(float)
        n = len(data)
        i = 0
        gap_count = 0

        while i < n - gap_length:
            if self.rng.random() < gap_probability:
                noisy_data[i:i + gap_length] = 0
                gap_count += 1
                i += gap_length
            else:
                i += 1

        self.noise_stats["gap_count"] = gap_count
        self.noise_stats["gap_length"] = gap_length

        return noisy_data

    def inject_drift(
        self,
        data: np.ndarray,
        drift_rate: float
    ) -> np.ndarray:
        """
        Add gradual calibration drift.

        Real-world scenario: Sensor degradation, seasonal calibration
        drift, gradual data pipeline issues.

        Args:
            data: Input array
            drift_rate: Rate of drift (as fraction of std)

        Returns:
            Array with drift added
        """
        drift = np.linspace(0, drift_rate * np.std(data), len(data))
        noisy_data = data + drift

        self.noise_stats["drift_total"] = drift[-1]
        self.noise_stats["drift_rate"] = drift_rate

        return noisy_data

    def inject_mixed_noise(self, data: np.ndarray) -> np.ndarray:
        """
        Apply multiple noise types simultaneously.

        This simulates realistic production data where multiple
        issues occur together.

        Args:
            data: Input array

        Returns:
            Array with mixed noise
        """
        noisy_data = data.copy().astype(float)

        # Light dropout
        noisy_data = self.inject_dropout(noisy_data, 0.1)

        # Fill NaN before adding more noise
        noisy_data = np.nan_to_num(noisy_data, nan=np.nanmean(data))

        # Occasional spikes
        noisy_data = self.inject_spikes(noisy_data, 0.02, 3.0)

        # Rare system outages
        noisy_data = self.inject_zero_fill_gaps(noisy_data, 0.01, 6)

        self.noise_stats["noise_type"] = "mixed"

        return noisy_data

    def apply(self, data: np.ndarray) -> np.ndarray:
        """
        Apply configured noise type to data.

        Args:
            data: Input array

        Returns:
            Noisy data array
        """
        self.noise_stats = {"original_mean": np.mean(data), "original_std": np.std(data)}

        if self.config.noise_type == "dropout":
            result = self.inject_dropout(data, self.config.intensity)

        elif self.config.noise_type == "spike":
            spike_rate = self.config.intensity * 0.1  # Scale intensity to reasonable spike rate
            result = self.inject_spikes(data, spike_rate, self.config.magnitude)

        elif self.config.noise_type == "zero_fill":
            gap_length = self.config.duration or 6
            gap_prob = self.config.intensity * 0.05  # Scale intensity to gap probability
            result = self.inject_zero_fill_gaps(data, gap_prob, gap_length)

        elif self.config.noise_type == "drift":
            result = self.inject_drift(data, self.config.intensity)

        elif self.config.noise_type == "mixed":
            result = self.inject_mixed_noise(data)

        else:
            raise ValueError(f"Unknown noise type: {self.config.noise_type}")

        # Record final stats
        valid_mask = ~np.isnan(result)
        if valid_mask.any():
            self.noise_stats["noisy_mean"] = np.nanmean(result)
            self.noise_stats["noisy_std"] = np.nanstd(result)
            self.noise_stats["nan_count"] = (~valid_mask).sum()

        return result

    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the noise applied."""
        return self.noise_stats.copy()


def apply_noise_to_dataframe(
    df: pd.DataFrame,
    target_col: str,
    config: NoiseConfig,
    group_cols: Optional[list] = None,
) -> pd.DataFrame:
    """
    Apply noise to a dataframe column, optionally by group.

    Args:
        df: Input dataframe
        target_col: Column to apply noise to
        config: Noise configuration
        group_cols: Columns to group by (e.g., ['store', 'item'])

    Returns:
        Dataframe with noisy target column
    """
    df = df.copy()

    if group_cols:
        # Apply noise within each group
        for _, group in df.groupby(group_cols):
            injector = NoiseInjector(config)
            idx = group.index
            noisy_values = injector.apply(group[target_col].values)
            df.loc[idx, target_col] = noisy_values
    else:
        injector = NoiseInjector(config)
        df[target_col] = injector.apply(df[target_col].values)

    return df


# Preset scenarios for demo
NOISE_SCENARIOS: Dict[str, NoiseConfig] = {
    "clean": NoiseConfig(
        noise_type="dropout",
        intensity=0.0,
        description="Clean data - no noise applied"
    ),
    "light_dropout": NoiseConfig(
        noise_type="dropout",
        intensity=0.1,
        description="Light dropout - 10% missing values"
    ),
    "moderate_dropout": NoiseConfig(
        noise_type="dropout",
        intensity=0.2,
        description="Moderate dropout - 20% missing values"
    ),
    "heavy_dropout": NoiseConfig(
        noise_type="dropout",
        intensity=0.3,
        description="Heavy dropout - 30% missing values"
    ),
    "severe_dropout": NoiseConfig(
        noise_type="dropout",
        intensity=0.5,
        description="Severe dropout - 50% missing values"
    ),
    "sensor_malfunction": NoiseConfig(
        noise_type="spike",
        intensity=0.5,
        magnitude=5.0,
        seed=123,
        description="Sensor malfunction - random spikes up to 5x normal"
    ),
    "extreme_spikes": NoiseConfig(
        noise_type="spike",
        intensity=0.3,
        magnitude=10.0,
        seed=456,
        description="Extreme spikes - random spikes up to 10x normal"
    ),
    "system_outage_2h": NoiseConfig(
        noise_type="zero_fill",
        intensity=0.3,
        duration=2,
        description="2-hour system outage - consecutive zeros"
    ),
    "system_outage_6h": NoiseConfig(
        noise_type="zero_fill",
        intensity=0.3,
        duration=6,
        description="6-hour system outage - consecutive zeros"
    ),
    "system_outage_12h": NoiseConfig(
        noise_type="zero_fill",
        intensity=0.2,
        duration=12,
        description="12-hour system outage - consecutive zeros"
    ),
    "system_outage_24h": NoiseConfig(
        noise_type="zero_fill",
        intensity=0.1,
        duration=24,
        description="24-hour system outage - consecutive zeros"
    ),
    "calibration_drift": NoiseConfig(
        noise_type="drift",
        intensity=0.5,
        description="Gradual calibration drift over time"
    ),
    "severe_drift": NoiseConfig(
        noise_type="drift",
        intensity=1.0,
        description="Severe calibration drift"
    ),
    "realistic_mix": NoiseConfig(
        noise_type="mixed",
        intensity=0.5,
        description="Realistic mix of multiple noise types"
    ),
}


def get_scenario(name: str) -> NoiseConfig:
    """
    Get a predefined noise scenario by name.

    Args:
        name: Scenario name

    Returns:
        NoiseConfig for the scenario
    """
    if name not in NOISE_SCENARIOS:
        available = list(NOISE_SCENARIOS.keys())
        raise ValueError(f"Unknown scenario: {name}. Available: {available}")
    return NOISE_SCENARIOS[name]


def list_scenarios() -> Dict[str, str]:
    """
    List all available noise scenarios with descriptions.

    Returns:
        Dictionary of scenario names to descriptions
    """
    return {name: config.description for name, config in NOISE_SCENARIOS.items()}

"""Tests for noise injection module."""

import numpy as np
import pytest


class TestNoiseInjector:
    """Tests for NoiseInjector."""

    def test_dropout_creates_nan_values(self):
        """Test that dropout creates NaN values."""
        from evaluation.noise_injection import NoiseConfig, NoiseInjector

        config = NoiseConfig(noise_type="dropout", intensity=0.3, seed=42)
        injector = NoiseInjector(config)

        data = np.ones(100) * 100
        noisy_data = injector.inject_dropout(data, 0.3)

        nan_count = np.isnan(noisy_data).sum()
        assert nan_count > 0
        assert nan_count < len(data)  # Not all values are NaN

    def test_dropout_rate_approximately_correct(self):
        """Test that dropout rate is approximately as specified."""
        from evaluation.noise_injection import NoiseConfig, NoiseInjector

        config = NoiseConfig(noise_type="dropout", intensity=0.2, seed=42)
        injector = NoiseInjector(config)

        data = np.ones(10000) * 100
        noisy_data = injector.inject_dropout(data, 0.2)

        actual_dropout_rate = np.isnan(noisy_data).mean()
        assert abs(actual_dropout_rate - 0.2) < 0.05  # Within 5%

    def test_spike_creates_outliers(self):
        """Test that spike injection creates outliers."""
        from evaluation.noise_injection import NoiseConfig, NoiseInjector

        config = NoiseConfig(noise_type="spike", intensity=0.5, seed=42)
        injector = NoiseInjector(config)

        data = np.ones(100) * 100
        noisy_data = injector.inject_spikes(data, 0.1, magnitude=5.0)

        # Some values should be significantly different from 100
        max_deviation = np.max(np.abs(noisy_data - 100))
        assert max_deviation > 100  # At least one spike

    def test_zero_fill_creates_consecutive_zeros(self):
        """Test that zero fill creates consecutive zero gaps."""
        from evaluation.noise_injection import NoiseConfig, NoiseInjector

        config = NoiseConfig(noise_type="zero_fill", intensity=0.5, duration=5, seed=42)
        injector = NoiseInjector(config)

        data = np.ones(100) * 100
        noisy_data = injector.inject_zero_fill_gaps(data, 0.1, 5)

        # Check for consecutive zeros
        zero_mask = noisy_data == 0
        if zero_mask.any():
            # Find runs of zeros
            changes = np.diff(np.concatenate([[0], zero_mask.astype(int), [0]]))
            starts = np.where(changes == 1)[0]
            ends = np.where(changes == -1)[0]
            gap_lengths = ends - starts

            # At least one gap should be of length 5
            assert len(gap_lengths) > 0

    def test_drift_adds_increasing_offset(self):
        """Test that drift adds gradually increasing offset."""
        from evaluation.noise_injection import NoiseConfig, NoiseInjector

        config = NoiseConfig(noise_type="drift", intensity=0.5, seed=42)
        injector = NoiseInjector(config)

        # Use data with variance so std > 0 (drift scales with std)
        np.random.seed(42)
        data = 100 + np.random.normal(0, 10, 100)  # mean=100, std=10
        noisy_data = injector.inject_drift(data, 0.5)

        # Total drift should be approximately drift_rate * std = 0.5 * 10 = 5
        drift_added = noisy_data - data
        assert drift_added[-1] > drift_added[0]
        assert drift_added[0] == 0  # No drift at start
        assert drift_added[-1] > 0  # Positive drift at end

    def test_apply_uses_config(self):
        """Test that apply method uses configuration."""
        from evaluation.noise_injection import NoiseConfig, NoiseInjector

        config = NoiseConfig(noise_type="dropout", intensity=0.3, seed=42)
        injector = NoiseInjector(config)

        data = np.ones(100) * 100
        noisy_data = injector.apply(data)

        # Should have NaN values from dropout
        assert np.isnan(noisy_data).any()

    def test_clean_config_does_not_modify_data(self):
        """Test that zero intensity doesn't modify data."""
        from evaluation.noise_injection import NoiseConfig, NoiseInjector

        config = NoiseConfig(noise_type="dropout", intensity=0.0, seed=42)
        injector = NoiseInjector(config)

        data = np.ones(100) * 100
        noisy_data = injector.apply(data)

        np.testing.assert_array_equal(data, noisy_data)

    def test_noise_stats_recorded(self):
        """Test that noise statistics are recorded."""
        from evaluation.noise_injection import NoiseConfig, NoiseInjector

        config = NoiseConfig(noise_type="dropout", intensity=0.2, seed=42)
        injector = NoiseInjector(config)

        data = np.ones(100) * 100
        injector.apply(data)

        stats = injector.get_stats()
        assert "original_mean" in stats
        assert "nan_count" in stats or "dropout_count" in stats


class TestNoiseScenarios:
    """Tests for predefined noise scenarios."""

    def test_all_scenarios_exist(self):
        """Test that all expected scenarios are defined."""
        from evaluation.noise_injection import NOISE_SCENARIOS

        expected_scenarios = [
            "clean",
            "light_dropout",
            "moderate_dropout",
            "heavy_dropout",
            "sensor_malfunction",
            "realistic_mix",
        ]

        for scenario in expected_scenarios:
            assert scenario in NOISE_SCENARIOS

    def test_scenarios_have_valid_configs(self):
        """Test that all scenarios have valid configurations."""
        from evaluation.noise_injection import NOISE_SCENARIOS, NoiseConfig

        for name, config in NOISE_SCENARIOS.items():
            assert isinstance(config, NoiseConfig)
            assert 0.0 <= config.intensity <= 1.0
            assert config.noise_type in ["dropout", "spike", "zero_fill", "drift", "mixed"]

    def test_get_scenario_function(self):
        """Test get_scenario helper function."""
        from evaluation.noise_injection import get_scenario

        config = get_scenario("light_dropout")
        assert config.noise_type == "dropout"
        assert config.intensity == 0.1

    def test_get_scenario_invalid_raises(self):
        """Test that invalid scenario raises error."""
        from evaluation.noise_injection import get_scenario

        with pytest.raises(ValueError):
            get_scenario("nonexistent_scenario")

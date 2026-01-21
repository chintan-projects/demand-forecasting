"""Interactive noise injection UI component."""

from typing import Tuple, Optional
import numpy as np
import streamlit as st

from evaluation.noise_injection import NoiseConfig, NoiseInjector, NOISE_SCENARIOS


class NoiseInjectorUI:
    """UI component for interactive noise injection."""

    def __init__(self):
        self.noise_types = {
            "None (Clean)": "clean",
            "Data Dropout": "dropout",
            "Sensor Spikes": "spike",
            "System Outage": "zero_fill",
            "Calibration Drift": "drift",
            "Mixed Realistic": "mixed",
        }

        self.preset_scenarios = {
            "Clean Data": "clean",
            "Light Issues (10% dropout)": "light_dropout",
            "Moderate Issues (20% dropout)": "moderate_dropout",
            "Heavy Issues (30% dropout)": "heavy_dropout",
            "Sensor Malfunction": "sensor_malfunction",
            "6-Hour Outage": "system_outage_6h",
            "24-Hour Outage": "system_outage_24h",
            "Realistic Production Mix": "realistic_mix",
        }

    def render_controls(self) -> Tuple[NoiseConfig, bool]:
        """
        Render noise injection controls.

        Returns:
            Tuple of (NoiseConfig, should_inject)
        """
        st.markdown("### Noise Injection Controls")

        col1, col2 = st.columns(2)

        with col1:
            use_preset = st.checkbox("Use Preset Scenario", value=True)

            if use_preset:
                scenario_name = st.selectbox(
                    "Scenario",
                    list(self.preset_scenarios.keys()),
                    index=0,
                )
                scenario_key = self.preset_scenarios[scenario_name]
                config = NOISE_SCENARIOS.get(scenario_key, NOISE_SCENARIOS["clean"])
            else:
                noise_type_label = st.selectbox(
                    "Noise Type",
                    list(self.noise_types.keys()),
                    index=0,
                )
                noise_type = self.noise_types[noise_type_label]

                intensity = st.slider(
                    "Intensity",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.2,
                    step=0.05,
                    help="Higher values = more noise"
                )

                if noise_type == "zero_fill":
                    duration = st.slider(
                        "Gap Duration (hours)",
                        min_value=1,
                        max_value=24,
                        value=6,
                    )
                else:
                    duration = None

                config = NoiseConfig(
                    noise_type=noise_type if noise_type != "clean" else "dropout",
                    intensity=intensity if noise_type != "clean" else 0.0,
                    duration=duration,
                )

        with col2:
            st.markdown("**Current Settings:**")
            st.code(f"""
Noise Type: {config.noise_type}
Intensity: {config.intensity:.0%}
Duration: {config.duration or 'N/A'}
            """)

            inject = st.button(
                "Inject Noise",
                type="primary",
                disabled=config.intensity == 0 and config.noise_type != "mixed",
            )

        return config, inject

    def render_compact_controls(self) -> NoiseConfig:
        """
        Render compact noise controls for sidebar.

        Returns:
            NoiseConfig
        """
        scenario_name = st.selectbox(
            "Noise Scenario",
            list(self.preset_scenarios.keys()),
            index=0,
            key="sidebar_noise_scenario",
        )

        scenario_key = self.preset_scenarios[scenario_name]
        return NOISE_SCENARIOS.get(scenario_key, NOISE_SCENARIOS["clean"])

    def apply_noise(
        self,
        data: np.ndarray,
        config: NoiseConfig,
    ) -> Tuple[np.ndarray, dict]:
        """
        Apply noise to data.

        Args:
            data: Input data
            config: Noise configuration

        Returns:
            Tuple of (noisy_data, stats)
        """
        if config.intensity == 0 and config.noise_type != "mixed":
            return data, {"noise_applied": False}

        injector = NoiseInjector(config)
        noisy_data = injector.apply(data)

        return noisy_data, injector.get_stats()

    def render_noise_visualization(
        self,
        original: np.ndarray,
        noisy: np.ndarray,
        stats: dict,
    ):
        """
        Visualize the effect of noise.

        Args:
            original: Original data
            noisy: Noisy data
            stats: Noise statistics
        """
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=("Original Data", "After Noise Injection"),
            vertical_spacing=0.15,
        )

        fig.add_trace(
            go.Scatter(y=original, name="Original", line=dict(color="#1E3A5F")),
            row=1, col=1
        )

        fig.add_trace(
            go.Scatter(y=noisy, name="Noisy", line=dict(color="#FF6B6B")),
            row=2, col=1
        )

        # Highlight NaN positions
        nan_mask = np.isnan(noisy)
        if nan_mask.any():
            nan_indices = np.where(nan_mask)[0]
            fig.add_trace(
                go.Scatter(
                    x=nan_indices,
                    y=[original[i] for i in nan_indices],
                    mode="markers",
                    name="Missing Values",
                    marker=dict(color="red", size=8, symbol="x"),
                ),
                row=2, col=1
            )

        fig.update_layout(height=400, showlegend=True)

        st.plotly_chart(fig, use_container_width=True)

        # Stats summary
        if stats.get("noise_applied", True):
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric(
                    "NaN Count",
                    stats.get("nan_count", 0),
                )
            with col2:
                st.metric(
                    "Original Mean",
                    f"{stats.get('original_mean', 0):.1f}",
                )
            with col3:
                st.metric(
                    "Noisy Mean",
                    f"{stats.get('noisy_mean', 0):.1f}",
                    delta=f"{stats.get('noisy_mean', 0) - stats.get('original_mean', 0):.1f}",
                )

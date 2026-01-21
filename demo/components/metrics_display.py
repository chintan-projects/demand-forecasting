"""Metrics display component."""

from typing import Dict, Any, Optional
import streamlit as st
import numpy as np
import plotly.graph_objects as go


class MetricsDisplay:
    """Component for displaying forecast metrics."""

    def __init__(self):
        self.colors = {
            "positive": "#00A896",
            "negative": "#FF6B6B",
            "neutral": "#1E3A5F",
        }

    def render_metric_card(
        self,
        label: str,
        value: float,
        delta: Optional[float] = None,
        delta_color: str = "normal",
        format_str: str = ".1f",
        suffix: str = "",
    ):
        """
        Render a single metric card.

        Args:
            label: Metric label
            value: Metric value
            delta: Optional delta value
            delta_color: 'normal', 'inverse', or 'off'
            format_str: Format string for value
            suffix: Suffix to add (e.g., '%', 'ms')
        """
        formatted_value = f"{value:{format_str}}{suffix}"

        if delta is not None:
            formatted_delta = f"{delta:+{format_str}}{suffix}"
            st.metric(
                label=label,
                value=formatted_value,
                delta=formatted_delta,
                delta_color=delta_color,
            )
        else:
            st.metric(label=label, value=formatted_value)

    def render_comparison_metrics(
        self,
        lfm_metrics: Dict[str, Any],
        baseline_metrics: Dict[str, Any],
        lfm_name: str = "LFM",
        baseline_name: str = "Transformer",
    ):
        """
        Render side-by-side metric comparison.

        Args:
            lfm_metrics: LFM model metrics
            baseline_metrics: Baseline model metrics
            lfm_name: LFM model name
            baseline_name: Baseline model name
        """
        col1, col2 = st.columns(2)

        with col1:
            st.markdown(f"### {lfm_name}")

            m1, m2, m3 = st.columns(3)

            with m1:
                self.render_metric_card(
                    "MAPE",
                    lfm_metrics.get("mape", 0),
                    delta=lfm_metrics.get("mape", 0) - baseline_metrics.get("mape", 0),
                    suffix="%",
                )

            with m2:
                self.render_metric_card(
                    "Noise Resilience",
                    lfm_metrics.get("noise_resilience", 1) * 100,
                    delta=(lfm_metrics.get("noise_resilience", 1) -
                           baseline_metrics.get("noise_resilience", 1)) * 100,
                    suffix="%",
                )

            with m3:
                self.render_metric_card(
                    "Latency",
                    lfm_metrics.get("inference_time_ms", 0),
                    suffix="ms",
                )

        with col2:
            st.markdown(f"### {baseline_name}")

            m1, m2, m3 = st.columns(3)

            with m1:
                self.render_metric_card(
                    "MAPE",
                    baseline_metrics.get("mape", 0),
                    delta=baseline_metrics.get("mape", 0) - lfm_metrics.get("mape", 0),
                    delta_color="inverse",
                    suffix="%",
                )

            with m2:
                self.render_metric_card(
                    "Noise Resilience",
                    baseline_metrics.get("noise_resilience", 1) * 100,
                    delta=(baseline_metrics.get("noise_resilience", 1) -
                           lfm_metrics.get("noise_resilience", 1)) * 100,
                    delta_color="inverse",
                    suffix="%",
                )

            with m3:
                self.render_metric_card(
                    "Latency",
                    baseline_metrics.get("inference_time_ms", 0),
                    suffix="ms",
                )

    def render_metrics_table(
        self,
        metrics: Dict[str, Dict[str, Any]],
    ):
        """
        Render a metrics comparison table.

        Args:
            metrics: Dict of {model_name: {metric_name: value}}
        """
        import pandas as pd

        # Convert to DataFrame
        data = []
        for model_name, model_metrics in metrics.items():
            row = {"Model": model_name}
            row.update(model_metrics)
            data.append(row)

        df = pd.DataFrame(data)

        # Style the dataframe
        st.dataframe(
            df.style.format({
                "mape": "{:.2f}%",
                "rmse": "{:.2f}",
                "mae": "{:.2f}",
                "noise_resilience": "{:.0%}",
                "inference_time_ms": "{:.1f}ms",
                "memory_mb": "{:.1f}MB",
            }).background_gradient(
                subset=["mape"],
                cmap="RdYlGn_r",
            ).background_gradient(
                subset=["noise_resilience"],
                cmap="RdYlGn",
            ),
            use_container_width=True,
        )

    def render_resilience_gauge(
        self,
        resilience: float,
        model_name: str = "Model",
    ):
        """
        Render a gauge chart for resilience score.

        Args:
            resilience: Resilience score (0-1)
            model_name: Model name
        """
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=resilience * 100,
            title={"text": f"{model_name} Noise Resilience"},
            domain={"x": [0, 1], "y": [0, 1]},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": self.colors["positive"] if resilience > 0.7 else self.colors["negative"]},
                "steps": [
                    {"range": [0, 40], "color": "#FFEBEE"},
                    {"range": [40, 70], "color": "#FFF3E0"},
                    {"range": [70, 100], "color": "#E8F5E9"},
                ],
                "threshold": {
                    "line": {"color": "red", "width": 4},
                    "thickness": 0.75,
                    "value": 50,
                },
            },
        ))

        fig.update_layout(height=250)
        st.plotly_chart(fig, use_container_width=True)

    def render_benchmark_summary(
        self,
        benchmark_results: Dict[str, Dict[str, float]],
    ):
        """
        Render benchmark summary visualization.

        Args:
            benchmark_results: Results from benchmark runner
        """
        import pandas as pd

        # Create summary chart
        models = list(benchmark_results.keys())
        mape_values = [r.get("mape", 0) for r in benchmark_results.values()]
        resilience_values = [r.get("noise_resilience", 0) * 100 for r in benchmark_results.values()]

        fig = go.Figure()

        fig.add_trace(go.Bar(
            x=models,
            y=mape_values,
            name="MAPE (%)",
            marker_color="#FF6B6B",
            yaxis="y",
        ))

        fig.add_trace(go.Scatter(
            x=models,
            y=resilience_values,
            name="Noise Resilience (%)",
            mode="lines+markers",
            marker=dict(color="#00A896", size=12),
            line=dict(color="#00A896", width=3),
            yaxis="y2",
        ))

        fig.update_layout(
            title="Model Comparison Summary",
            yaxis=dict(title="MAPE (%)", side="left"),
            yaxis2=dict(title="Noise Resilience (%)", side="right", overlaying="y"),
            legend=dict(orientation="h", y=-0.15),
            height=400,
        )

        st.plotly_chart(fig, use_container_width=True)

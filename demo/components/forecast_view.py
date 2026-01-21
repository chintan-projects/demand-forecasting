"""Forecast visualization component."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, Any, Optional


class ForecastView:
    """Component for visualizing forecast comparisons."""

    def __init__(self):
        self.color_palette = {
            "historical": "#1E3A5F",
            "actual": "#2E86AB",
            "lfm_forecast": "#00A896",
            "baseline_forecast": "#FF6B6B",
            "confidence": "rgba(0, 168, 150, 0.2)",
        }

    def create_comparison_chart(
        self,
        dates: pd.DatetimeIndex,
        historical: np.ndarray,
        actual: np.ndarray,
        lfm_forecast: np.ndarray,
        baseline_forecast: np.ndarray,
        lfm_name: str = "LFM",
        baseline_name: str = "Transformer",
        title: str = "Forecast Comparison",
    ) -> go.Figure:
        """
        Create side-by-side forecast comparison chart.

        Args:
            dates: Date index for historical data
            historical: Historical values
            actual: Actual future values
            lfm_forecast: LFM predictions
            baseline_forecast: Baseline predictions
            lfm_name: Name of LFM model
            baseline_name: Name of baseline model
            title: Chart title

        Returns:
            Plotly figure
        """
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=(f"{lfm_name} Forecast", f"{baseline_name} Forecast"),
            horizontal_spacing=0.1,
        )

        # Historical data
        hist_dates = dates[:len(historical)]

        # Forecast dates
        if len(dates) > len(historical):
            forecast_dates = dates[len(historical):]
        else:
            forecast_dates = pd.date_range(
                start=dates[-1] + pd.Timedelta(days=1),
                periods=len(actual),
                freq="D"
            )

        # LFM subplot
        fig.add_trace(
            go.Scatter(
                x=hist_dates, y=historical,
                name="Historical",
                line=dict(color=self.color_palette["historical"], width=2),
                showlegend=True,
            ),
            row=1, col=1
        )

        fig.add_trace(
            go.Scatter(
                x=forecast_dates, y=actual,
                name="Actual",
                line=dict(color=self.color_palette["actual"], width=2, dash="dot"),
                showlegend=True,
            ),
            row=1, col=1
        )

        fig.add_trace(
            go.Scatter(
                x=forecast_dates, y=lfm_forecast,
                name=f"{lfm_name} Forecast",
                line=dict(color=self.color_palette["lfm_forecast"], width=3),
                showlegend=True,
            ),
            row=1, col=1
        )

        # Baseline subplot
        fig.add_trace(
            go.Scatter(
                x=hist_dates, y=historical,
                name="Historical",
                line=dict(color=self.color_palette["historical"], width=2),
                showlegend=False,
            ),
            row=1, col=2
        )

        fig.add_trace(
            go.Scatter(
                x=forecast_dates, y=actual,
                name="Actual",
                line=dict(color=self.color_palette["actual"], width=2, dash="dot"),
                showlegend=False,
            ),
            row=1, col=2
        )

        fig.add_trace(
            go.Scatter(
                x=forecast_dates, y=baseline_forecast,
                name=f"{baseline_name} Forecast",
                line=dict(color=self.color_palette["baseline_forecast"], width=3),
                showlegend=True,
            ),
            row=1, col=2
        )

        fig.update_layout(
            title=title,
            height=400,
            legend=dict(orientation="h", yanchor="bottom", y=-0.2),
        )

        return fig

    def create_single_forecast_chart(
        self,
        historical: np.ndarray,
        forecast: np.ndarray,
        actual: Optional[np.ndarray] = None,
        confidence_lower: Optional[np.ndarray] = None,
        confidence_upper: Optional[np.ndarray] = None,
        model_name: str = "Forecast",
        is_stable: bool = True,
    ) -> go.Figure:
        """
        Create a single forecast chart.

        Args:
            historical: Historical values
            forecast: Forecast values
            actual: Optional actual values
            confidence_lower: Lower confidence bound
            confidence_upper: Upper confidence bound
            model_name: Model name
            is_stable: Whether this is the stable (LFM) model

        Returns:
            Plotly figure
        """
        fig = go.Figure()

        # Historical
        hist_x = list(range(len(historical)))
        fig.add_trace(
            go.Scatter(
                x=hist_x, y=historical,
                name="Historical",
                line=dict(color=self.color_palette["historical"], width=2),
            )
        )

        # Forecast
        forecast_x = list(range(len(historical), len(historical) + len(forecast)))
        forecast_color = self.color_palette["lfm_forecast"] if is_stable else self.color_palette["baseline_forecast"]

        # Confidence interval
        if confidence_lower is not None and confidence_upper is not None:
            fig.add_trace(
                go.Scatter(
                    x=forecast_x + forecast_x[::-1],
                    y=list(confidence_upper) + list(confidence_lower)[::-1],
                    fill="toself",
                    fillcolor=self.color_palette["confidence"],
                    line=dict(color="rgba(0,0,0,0)"),
                    name="95% Confidence",
                    showlegend=True,
                )
            )

        fig.add_trace(
            go.Scatter(
                x=forecast_x, y=forecast,
                name=f"{model_name}",
                line=dict(color=forecast_color, width=3, dash="dash"),
            )
        )

        # Actual if provided
        if actual is not None:
            fig.add_trace(
                go.Scatter(
                    x=forecast_x, y=actual,
                    name="Actual",
                    line=dict(color=self.color_palette["actual"], width=2, dash="dot"),
                )
            )

        fig.update_layout(
            height=300,
            margin=dict(l=20, r=20, t=40, b=20),
            legend=dict(orientation="h", y=-0.15),
            xaxis_title="Day",
            yaxis_title="Sales",
        )

        return fig

    def create_noise_impact_chart(
        self,
        scenarios: list,
        lfm_mape: list,
        baseline_mape: list,
        lfm_name: str = "LFM",
        baseline_name: str = "Transformer",
    ) -> go.Figure:
        """
        Create chart showing noise impact on different models.

        Args:
            scenarios: List of scenario names
            lfm_mape: MAPE values for LFM
            baseline_mape: MAPE values for baseline
            lfm_name: LFM model name
            baseline_name: Baseline model name

        Returns:
            Plotly figure
        """
        fig = go.Figure()

        fig.add_trace(
            go.Bar(
                x=scenarios,
                y=lfm_mape,
                name=lfm_name,
                marker_color=self.color_palette["lfm_forecast"],
            )
        )

        fig.add_trace(
            go.Bar(
                x=scenarios,
                y=baseline_mape,
                name=baseline_name,
                marker_color=self.color_palette["baseline_forecast"],
            )
        )

        fig.update_layout(
            title="MAPE by Noise Scenario",
            xaxis_title="Scenario",
            yaxis_title="MAPE (%)",
            barmode="group",
            height=400,
        )

        return fig

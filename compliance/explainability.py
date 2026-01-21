"""
Explainability module for prediction transparency.

Provides:
- Feature attribution for predictions
- Model decision explanations
- Compliance-ready documentation
"""

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class FeatureAttribution:
    """Attribution of a single feature to the prediction."""

    feature_name: str
    feature_value: float
    attribution_score: float
    attribution_percentage: float
    direction: str  # "positive" or "negative"


@dataclass
class PredictionExplanation:
    """Full explanation for a prediction."""

    prediction_value: float
    baseline_value: float
    attributions: List[FeatureAttribution]
    top_contributors: List[str]
    confidence_score: float
    explanation_text: str


class ExplainabilityEngine:
    """
    Generate explanations for demand forecasting predictions.

    Provides feature attribution and human-readable explanations
    for compliance and debugging purposes.
    """

    def __init__(self):
        self.feature_descriptions = {
            "sales_lag_1": "Yesterday's sales",
            "sales_lag_7": "Sales 7 days ago (same weekday)",
            "sales_lag_14": "Sales 14 days ago",
            "sales_lag_28": "Sales 28 days ago",
            "rolling_mean_7": "7-day average sales",
            "rolling_mean_28": "28-day average sales",
            "day_of_week": "Day of the week",
            "is_weekend": "Weekend indicator",
            "is_holiday": "Holiday indicator",
            "temperature": "Temperature",
            "precipitation": "Precipitation",
            "is_promotion": "Promotional activity",
            "store_avg_sales": "Store average sales",
            "item_avg_sales": "Item average sales",
        }

    def explain_prediction(
        self,
        prediction: float,
        features: Dict[str, float],
        historical_data: Optional[np.ndarray] = None,
        model_type: str = "LFM",
    ) -> PredictionExplanation:
        """
        Generate explanation for a prediction.

        Args:
            prediction: The forecasted value
            features: Feature values used for prediction
            historical_data: Optional historical data
            model_type: Type of model used

        Returns:
            PredictionExplanation with attributions
        """
        # Calculate baseline (simple mean of recent data)
        if historical_data is not None:
            baseline = np.mean(historical_data[-28:])
        else:
            baseline = features.get("rolling_mean_28", prediction)

        # Calculate feature attributions using simplified SHAP-like approach
        attributions = self._calculate_attributions(prediction, baseline, features)

        # Get top contributors
        sorted_attr = sorted(
            attributions,
            key=lambda x: abs(x.attribution_score),
            reverse=True
        )
        top_contributors = [a.feature_name for a in sorted_attr[:5]]

        # Calculate confidence
        confidence = self._calculate_confidence(features, historical_data)

        # Generate explanation text
        explanation_text = self._generate_explanation_text(
            prediction, baseline, sorted_attr[:3], model_type
        )

        return PredictionExplanation(
            prediction_value=prediction,
            baseline_value=baseline,
            attributions=attributions,
            top_contributors=top_contributors,
            confidence_score=confidence,
            explanation_text=explanation_text,
        )

    def _calculate_attributions(
        self,
        prediction: float,
        baseline: float,
        features: Dict[str, float],
    ) -> List[FeatureAttribution]:
        """Calculate feature attributions."""
        attributions = []
        total_diff = prediction - baseline

        if abs(total_diff) < 0.01:
            total_diff = 0.01  # Avoid division by zero

        # Simple attribution based on feature importance weights
        # In production, use SHAP or similar
        importance_weights = {
            "sales_lag_1": 0.25,
            "sales_lag_7": 0.20,
            "rolling_mean_7": 0.15,
            "rolling_mean_28": 0.10,
            "is_weekend": 0.08,
            "is_holiday": 0.07,
            "is_promotion": 0.05,
            "temperature": 0.03,
            "store_avg_sales": 0.04,
            "item_avg_sales": 0.03,
        }

        total_weight = sum(
            importance_weights.get(f, 0.01)
            for f in features.keys()
        )

        for feature_name, feature_value in features.items():
            weight = importance_weights.get(feature_name, 0.01)
            normalized_weight = weight / total_weight

            # Calculate attribution
            attribution_score = total_diff * normalized_weight

            # Determine direction based on feature value relative to baseline
            if feature_name in ["is_weekend", "is_holiday", "is_promotion"]:
                direction = "positive" if feature_value > 0.5 else "negative"
            else:
                direction = "positive" if attribution_score > 0 else "negative"

            attributions.append(FeatureAttribution(
                feature_name=feature_name,
                feature_value=feature_value,
                attribution_score=attribution_score,
                attribution_percentage=abs(normalized_weight) * 100,
                direction=direction,
            ))

        return attributions

    def _calculate_confidence(
        self,
        features: Dict[str, float],
        historical_data: Optional[np.ndarray],
    ) -> float:
        """Calculate confidence score for the prediction."""
        confidence = 0.8  # Base confidence

        # Adjust based on data quality
        if historical_data is not None:
            # Check for recent volatility
            if len(historical_data) >= 28:
                recent_std = np.std(historical_data[-28:])
                recent_mean = np.mean(historical_data[-28:])
                cv = recent_std / (recent_mean + 1)  # Coefficient of variation

                # Lower confidence for high volatility
                confidence -= min(0.2, cv * 0.5)

            # Check for data completeness
            nan_ratio = np.isnan(historical_data).mean()
            confidence -= nan_ratio * 0.3

        # Adjust based on feature availability
        key_features = ["sales_lag_1", "sales_lag_7", "rolling_mean_7"]
        available_key_features = sum(1 for f in key_features if f in features)
        confidence += (available_key_features / len(key_features)) * 0.1

        return max(0.3, min(0.99, confidence))

    def _generate_explanation_text(
        self,
        prediction: float,
        baseline: float,
        top_attributions: List[FeatureAttribution],
        model_type: str,
    ) -> str:
        """Generate human-readable explanation text."""
        diff = prediction - baseline
        diff_pct = (diff / baseline * 100) if baseline != 0 else 0

        direction = "higher" if diff > 0 else "lower"

        # Build explanation
        lines = [
            f"Predicted demand: {prediction:.1f} units",
            f"This is {abs(diff_pct):.1f}% {direction} than the baseline of {baseline:.1f} units.",
            "",
            "Key factors influencing this prediction:",
        ]

        for i, attr in enumerate(top_attributions, 1):
            description = self.feature_descriptions.get(
                attr.feature_name,
                attr.feature_name
            )
            impact = "increased" if attr.direction == "positive" else "decreased"
            lines.append(
                f"{i}. {description} ({attr.feature_value:.1f}): "
                f"{impact} forecast by {abs(attr.attribution_percentage):.1f}%"
            )

        lines.extend([
            "",
            f"Model: {model_type}",
            "Note: These attributions are approximations for interpretability.",
        ])

        return "\n".join(lines)

    def generate_compliance_report(
        self,
        explanations: List[PredictionExplanation],
        store_id: int,
        date_range: tuple,
    ) -> str:
        """
        Generate a compliance report for predictions.

        Args:
            explanations: List of prediction explanations
            store_id: Store identifier
            date_range: Tuple of (start_date, end_date)

        Returns:
            Formatted compliance report
        """
        report_lines = [
            "=" * 60,
            "DEMAND FORECASTING COMPLIANCE REPORT",
            "=" * 60,
            "",
            f"Store ID: {store_id}",
            f"Date Range: {date_range[0]} to {date_range[1]}",
            f"Total Predictions: {len(explanations)}",
            "",
            "-" * 60,
            "SUMMARY STATISTICS",
            "-" * 60,
        ]

        if explanations:
            avg_prediction = np.mean([e.prediction_value for e in explanations])
            avg_confidence = np.mean([e.confidence_score for e in explanations])

            report_lines.extend([
                f"Average Prediction: {avg_prediction:.1f} units",
                f"Average Confidence: {avg_confidence:.1%}",
                "",
            ])

            # Feature importance summary
            all_attributions = [a for e in explanations for a in e.attributions]
            feature_importance = {}
            for attr in all_attributions:
                if attr.feature_name not in feature_importance:
                    feature_importance[attr.feature_name] = []
                feature_importance[attr.feature_name].append(abs(attr.attribution_percentage))

            report_lines.extend([
                "-" * 60,
                "FEATURE IMPORTANCE SUMMARY",
                "-" * 60,
            ])

            for feature, importances in sorted(
                feature_importance.items(),
                key=lambda x: np.mean(x[1]),
                reverse=True
            )[:10]:
                avg_imp = np.mean(importances)
                description = self.feature_descriptions.get(feature, feature)
                report_lines.append(f"  {description}: {avg_imp:.1f}%")

        report_lines.extend([
            "",
            "=" * 60,
            "END OF REPORT",
            "=" * 60,
        ])

        return "\n".join(report_lines)

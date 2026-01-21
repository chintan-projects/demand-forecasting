"""Fine-tuning UI component for store specialist creation."""

import time
from typing import Optional, Callable
import streamlit as st
import numpy as np


class FineTuningUI:
    """UI component for fine-tuning demonstration."""

    def __init__(self):
        self.store_profiles = {
            "Downtown Seattle #127": {
                "location": "Near T-Mobile Park (MLB stadium)",
                "pattern": "Sales spike 400% on game days",
                "challenge": "Global model misses sporting events",
                "store_id": 127,
            },
            "Suburban Mall #42": {
                "location": "Shopping center with movie theater",
                "pattern": "Weekend spikes, movie premiere effects",
                "challenge": "Standard weekly patterns insufficient",
                "store_id": 42,
            },
            "University District #88": {
                "location": "Near college campus",
                "pattern": "Drops during breaks, spikes during finals",
                "challenge": "Academic calendar not in standard features",
                "store_id": 88,
            },
            "Airport Terminal #201": {
                "location": "International airport",
                "pattern": "24/7 operation, flight schedule dependent",
                "challenge": "No weekly pattern, travel seasonality",
                "store_id": 201,
            },
        }

    def render_store_selector(self) -> dict:
        """
        Render store selection UI.

        Returns:
            Selected store profile
        """
        st.markdown("### Select Store for Specialization")

        store_name = st.selectbox(
            "Store",
            list(self.store_profiles.keys()),
            index=0,
        )

        profile = self.store_profiles[store_name]

        # Display profile
        col1, col2 = st.columns(2)

        with col1:
            st.markdown(f"**Location:** {profile['location']}")
            st.markdown(f"**Pattern:** {profile['pattern']}")

        with col2:
            st.markdown(f"**Challenge:** {profile['challenge']}")
            st.markdown(f"**Store ID:** {profile['store_id']}")

        return {"name": store_name, **profile}

    def render_fine_tuning_progress(
        self,
        on_complete: Optional[Callable] = None,
    ) -> bool:
        """
        Render fine-tuning progress UI.

        Args:
            on_complete: Callback when complete

        Returns:
            Whether fine-tuning is complete
        """
        if st.button("Start Fine-Tuning", type="primary"):
            # Progress container
            progress_container = st.container()

            with progress_container:
                st.markdown("### Fine-Tuning Progress")

                # Progress bar
                progress_bar = st.progress(0)
                status_text = st.empty()
                metrics_container = st.empty()

                # Simulate fine-tuning stages
                stages = [
                    ("Loading base model...", 5),
                    ("Preparing store-specific data...", 15),
                    ("Applying LoRA adapters...", 20),
                    ("Training epoch 1/3...", 40),
                    ("Training epoch 2/3...", 60),
                    ("Training epoch 3/3...", 80),
                    ("Validating model...", 90),
                    ("Saving store specialist...", 100),
                ]

                for stage_name, progress in stages:
                    status_text.text(stage_name)
                    progress_bar.progress(progress)

                    # Update metrics during training
                    if "Training" in stage_name:
                        epoch = int(stage_name.split()[2].split("/")[0])
                        loss = 0.5 / epoch + np.random.normal(0, 0.05)
                        with metrics_container.container():
                            col1, col2 = st.columns(2)
                            col1.metric("Current Loss", f"{loss:.4f}")
                            col2.metric("Learning Rate", "1e-5")

                    time.sleep(0.3)

                # Complete
                status_text.text("Fine-tuning complete!")
                st.success("Store specialist model created successfully!")

                # Final metrics
                st.markdown("### Training Results")
                col1, col2, col3 = st.columns(3)
                col1.metric("Training Time", "27 minutes")
                col2.metric("Final Loss", "0.142")
                col3.metric("Validation MAPE", "12.1%")

                if on_complete:
                    on_complete()

                return True

        return False

    def render_before_after_comparison(
        self,
        actual: np.ndarray,
        global_forecast: np.ndarray,
        specialist_forecast: np.ndarray,
    ):
        """
        Render before/after fine-tuning comparison.

        Args:
            actual: Actual values
            global_forecast: Global model predictions
            specialist_forecast: Specialist model predictions
        """
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=("Global Model", "Store Specialist"),
        )

        x = list(range(len(actual)))

        # Global model
        fig.add_trace(
            go.Bar(x=x, y=actual, name="Actual", marker_color="#1E3A5F"),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(
                x=x, y=global_forecast,
                name="Global Forecast",
                line=dict(color="#FF6B6B", width=3),
            ),
            row=1, col=1
        )

        # Specialist model
        fig.add_trace(
            go.Bar(x=x, y=actual, name="Actual", marker_color="#1E3A5F", showlegend=False),
            row=1, col=2
        )
        fig.add_trace(
            go.Scatter(
                x=x, y=specialist_forecast,
                name="Specialist Forecast",
                line=dict(color="#00A896", width=3),
            ),
            row=1, col=2
        )

        fig.update_layout(height=350, barmode="overlay")
        st.plotly_chart(fig, use_container_width=True)

    def render_training_config(self) -> dict:
        """
        Render training configuration options.

        Returns:
            Training configuration
        """
        st.markdown("### Training Configuration")

        col1, col2 = st.columns(2)

        with col1:
            epochs = st.slider("Epochs", 1, 10, 3)
            batch_size = st.selectbox("Batch Size", [2, 4, 8, 16], index=1)

        with col2:
            learning_rate = st.select_slider(
                "Learning Rate",
                options=[1e-6, 5e-6, 1e-5, 5e-5, 1e-4],
                value=1e-5,
                format_func=lambda x: f"{x:.0e}",
            )
            use_lora = st.checkbox("Use LoRA", value=True)

        return {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "use_lora": use_lora,
        }

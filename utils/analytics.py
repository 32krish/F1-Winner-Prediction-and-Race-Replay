"""Post-race analytics and chart generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import pandas as pd

from .config import PLOTS_DIR
from .logger import get_logger

matplotlib.use("Agg")


class RaceAnalytics:
    """Generate analytical plots from a simulation result."""

    def __init__(self, output_dir: Path | str = PLOTS_DIR) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = get_logger("f1_prediction.analytics")

    def generate_all(
        self,
        simulation_result: Any,
        winner_probabilities: pd.DataFrame,
        top_n: int = 8,
        include_animation: bool = True,
    ) -> dict[str, Path]:
        """Create all analytics plots and return generated paths."""
        lap_df = simulation_result.to_lap_dataframe()
        top_drivers = self._top_drivers(lap_df, top_n=top_n)

        paths = {
            "lap_time_comparison": self._plot_lap_time_comparison(
                lap_df,
                top_drivers,
            ),
            "tire_degradation": self._plot_tire_degradation(
                lap_df,
                top_drivers,
            ),
            "position_vs_lap": self._plot_position_vs_lap(
                lap_df,
                top_drivers,
            ),
            "winner_probability": self._plot_winner_probability(
                winner_probabilities,
            ),
        }

        if include_animation:
            position_anim = self._animate_position_race(
                lap_df,
                top_drivers,
            )

            if position_anim is not None:
                paths["position_animation"] = position_anim

            lap_time_anim = self._animate_lap_time_progression(
                lap_df,
                top_drivers,
            )

            if lap_time_anim is not None:
                paths["lap_time_animation"] = lap_time_anim

        return paths

    def _get_normal_lap_data(self, lap_df: pd.DataFrame) -> pd.DataFrame:
        """Return valid non-pit laps for pace comparison."""

        if lap_df.empty:
            return lap_df.copy()

        data = lap_df.copy()

        data["lap_time_s"] = pd.to_numeric(
            data["lap_time_s"], errors="coerce"
        )
        data["lap"] = pd.to_numeric(
            data["lap"], errors="coerce"
        )

        valid = (
            np.isfinite(data["lap_time_s"])
            & np.isfinite(data["lap"])
            & (data["lap_time_s"] > 0)
            & (data["lap"] > 0)
        )

        if "pit_stop" in data.columns:
            pit_values = data["pit_stop"].fillna(False)

            if pit_values.dtype == object:
                is_pit_stop = (
                    pit_values.astype(str)
                    .str.strip()
                    .str.lower()
                    .isin(["true", "1", "yes"])
                )
            else:
                is_pit_stop = pit_values.astype(bool)

            valid &= ~is_pit_stop

        clean = data.loc[valid].copy()

        if not clean.empty:
            # Calculate a robust baseline separately for each driver.
            driver_median = clean.groupby("driver")["lap_time_s"].transform("median")

            # Remove extreme pace outliers without changing source data.
            allowed_deviation = np.maximum(8.0, driver_median * 0.10)

            clean = clean[
                clean["lap_time_s"] <= driver_median + allowed_deviation
            ].copy()

        return clean.sort_values(["driver", "lap"]).copy()

    def _plot_lap_time_comparison(
        self,
        lap_df: pd.DataFrame,
        top_drivers: list[str],
    ) -> Path:
        plot_df = self._get_normal_lap_data(lap_df)

        fig, ax = plt.subplots(figsize=(12, 6))

        for driver in top_drivers:
            driver_df = plot_df[plot_df["driver"] == driver]

            ax.plot(
                driver_df["lap"],
                driver_df["lap_time_s"],
                label=driver,
                linewidth=1.8,
            )

        ax.set_title("Lap Time Comparison")
        ax.set_xlabel("Lap")
        ax.set_ylabel("Lap Time (s)")
        ax.grid(alpha=0.25)
        ax.legend(ncol=4, fontsize=9)

        fig.tight_layout()

        output = self.output_dir / "lap_time_comparison.png"

        fig.savefig(
            output,
            dpi=160,
        )

        plt.close(fig)

        return output

    def _plot_tire_degradation(
        self,
        lap_df: pd.DataFrame,
        top_drivers: list[str],
    ) -> Path:
        plot_df = lap_df.copy()

        fig, ax = plt.subplots(figsize=(12, 6))

        for driver in top_drivers:
            driver_df = plot_df[plot_df["driver"] == driver]

            ax.plot(
                driver_df["lap"],
                driver_df["tire_wear"],
                label=driver,
                linewidth=1.8,
            )

        ax.set_title("Tire Degradation Curves")
        ax.set_xlabel("Lap")
        ax.set_ylabel("Tire Wear (0-1)")
        ax.set_ylim(0, 1.0)
        ax.grid(alpha=0.25)
        ax.legend(ncol=4, fontsize=9)

        fig.tight_layout()

        output = self.output_dir / "tire_degradation.png"

        fig.savefig(
            output,
            dpi=160,
        )

        plt.close(fig)

        return output

    def _plot_position_vs_lap(
        self,
        lap_df: pd.DataFrame,
        top_drivers: list[str],
    ) -> Path:
        plot_df = lap_df.copy()

        fig, ax = plt.subplots(figsize=(12, 6))

        for driver in top_drivers:
            driver_df = plot_df[plot_df["driver"] == driver]

            ax.plot(
                driver_df["lap"],
                driver_df["position"],
                label=driver,
                linewidth=1.8,
            )

        ax.set_title("Position Changes by Lap")
        ax.set_xlabel("Lap")
        ax.set_ylabel("Position")
        ax.invert_yaxis()
        ax.grid(alpha=0.25)
        ax.legend(ncol=4, fontsize=9)

        fig.tight_layout()

        output = self.output_dir / "position_vs_lap.png"

        fig.savefig(
            output,
            dpi=160,
        )

        plt.close(fig)

        return output

    def _plot_winner_probability(
        self,
        winner_probabilities: pd.DataFrame,
    ) -> Path:
        """Create a ranked horizontal winner-probability bar chart."""

        if winner_probabilities.empty:
            fig, ax = plt.subplots(figsize=(12, 6))

            ax.set_title("Predicted Winner Probability")
            ax.text(
                0.5,
                0.5,
                "No winner probability data available",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )

            ax.set_axis_off()

            fig.tight_layout()

            output = self.output_dir / "winner_probability.png"

            fig.savefig(
                output,
                dpi=160,
                bbox_inches="tight",
            )

            plt.close(fig)

            return output

        # Keep the top 10 predictions for a clean analytics visualization.
        df = (
            winner_probabilities[
                ["driver", "win_probability"]
            ]
            .copy()
            .sort_values(
                "win_probability",
                ascending=False,
            )
            .head(10)
            .reset_index(drop=True)
        )

        df["probability_percent"] = (
            pd.to_numeric(
                df["win_probability"],
                errors="coerce",
            )
            .fillna(0.0)
            * 100.0
        )

        # Reverse so the highest probability appears at the top.
        plot_df = df.iloc[::-1].reset_index(drop=True)

        fig, ax = plt.subplots(figsize=(12, 6))

        bars = ax.barh(
            plot_df["driver"],
            plot_df["probability_percent"],
            height=0.62,
        )

        # Add probability labels at the end of each bar.
        max_probability = float(
            plot_df["probability_percent"].max()
        )

        for bar, probability in zip(
            bars,
            plot_df["probability_percent"],
        ):
            ax.text(
                probability + max_probability * 0.015,
                bar.get_y() + bar.get_height() / 2,
                f"{probability:.2f}%",
                va="center",
                fontsize=9,
                fontweight="bold",
            )

        ax.set_title("Predicted Winner Probability")
        ax.set_xlabel("Win Probability (%)")
        ax.set_ylabel("Driver")

        # Give labels enough room without making the chart oversized.
        right_limit = max(
            10.0,
            max_probability * 1.18,
        )

        ax.set_xlim(
            0,
            right_limit,
        )

        ax.grid(
            axis="x",
            alpha=0.25,
        )

        ax.set_axisbelow(True)

        fig.tight_layout()

        output = self.output_dir / "winner_probability.png"

        fig.savefig(
            output,
            dpi=160,
        )

        plt.close(fig)

        return output

    def _animate_position_race(
        self,
        lap_df: pd.DataFrame,
        top_drivers: list[str],
    ) -> Path | None:
        """Create animated position evolution GIF."""

        if lap_df.empty or not top_drivers:
            return None

        try:
            total_laps = int(
                lap_df["lap"].max()
            )

            fig, ax = plt.subplots(
                figsize=(12, 6)
            )

            cmap = plt.get_cmap("tab10")

            colors = {
                driver: cmap(idx % 10)
                for idx, driver in enumerate(top_drivers)
            }

            def draw_frame(frame_lap: int) -> None:
                ax.clear()

                current = lap_df[
                    (lap_df["lap"] == frame_lap)
                    & (
                        lap_df["driver"].isin(
                            top_drivers
                        )
                    )
                ]

                current = current.sort_values(
                    "position"
                )

                if current.empty:
                    return

                y_pos = np.arange(
                    len(current)
                )

                ax.barh(
                    y_pos,
                    current["position"].iloc[::-1],
                    color=[
                        colors[d]
                        for d in current[
                            "driver"
                        ].iloc[::-1]
                    ],
                    alpha=0.85,
                )

                ax.set_yticks(y_pos)

                ax.set_yticklabels(
                    current[
                        "driver"
                    ].iloc[::-1]
                )

                ax.set_xlim(
                    len(top_drivers) + 1,
                    0,
                )

                ax.set_xlabel(
                    "Race Position (1 = Leader)"
                )

                ax.set_title(
                    f"Position Evolution Animation - "
                    f"Lap {frame_lap}/{total_laps}"
                )

                ax.grid(
                    axis="x",
                    alpha=0.25,
                )

            animation = FuncAnimation(
                fig,
                draw_frame,
                frames=range(
                    1,
                    total_laps + 1,
                ),
                interval=120,
                repeat=False,
            )

            output = (
                self.output_dir
                / "position_evolution.gif"
            )

            animation.save(
                output,
                writer=PillowWriter(
                    fps=10
                ),
            )

            plt.close(fig)

            return output

        except Exception as error:
            self.logger.warning(
                "Could not generate position animation: %s",
                error,
            )

            return None

    def _animate_lap_time_progression(
        self,
        lap_df: pd.DataFrame,
        top_drivers: list[str],
    ) -> Path | None:
        """Create animated lap-time progression GIF."""

        if lap_df.empty or not top_drivers:
            return None

        try:
            data = self._get_normal_lap_data(lap_df)

            data = data[
                data["driver"].isin(top_drivers)
            ].copy()

            if data.empty:
                return None

            total_laps = int(
                data["lap"].max()
            )

            fig, ax = plt.subplots(
                figsize=(12, 6)
            )

            cmap = plt.get_cmap("tab10")

            colors = {
                driver: cmap(idx % 10)
                for idx, driver in enumerate(top_drivers)
            }

            def draw_frame(
                frame_lap: int,
            ) -> None:
                ax.clear()

                for driver in top_drivers:
                    ddf = data[
                        (data["driver"] == driver)
                        & (
                            data["lap"]
                            <= frame_lap
                        )
                    ]

                    if ddf.empty:
                        continue

                    ax.plot(
                        ddf["lap"],
                        ddf["lap_time_s"],
                        linewidth=2.0,
                        color=colors[driver],
                        label=driver,
                    )

                ax.set_title(
                    f"Lap Time Progression Animation - "
                    f"Lap {frame_lap}/{total_laps}"
                )

                ax.set_xlabel("Lap")
                ax.set_ylabel("Lap Time (s)")

                ax.grid(alpha=0.25)

                ax.legend(
                    ncol=4,
                    fontsize=9,
                    loc="upper right",
                )

            animation = FuncAnimation(
                fig,
                draw_frame,
                frames=range(
                    1,
                    total_laps + 1,
                ),
                interval=120,
                repeat=False,
            )

            output = (
                self.output_dir
                / "lap_time_progression.gif"
            )

            animation.save(
                output,
                writer=PillowWriter(
                    fps=10
                ),
            )

            plt.close(fig)

            return output

        except Exception as error:
            self.logger.warning(
                "Could not generate lap-time animation: %s",
                error,
            )

            return None

    def _top_drivers(
        self,
        lap_df: pd.DataFrame,
        top_n: int,
    ) -> list[str]:
        """Return leading drivers by best race position."""

        if lap_df.empty:
            return []

        return (
            lap_df.groupby(
                "driver",
                as_index=False,
            )["position"]
            .min()
            .sort_values("position")
            .head(top_n)["driver"]
            .tolist()
        )

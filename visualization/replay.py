"""Arcade-based race replay visualization."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from simulation.entities import RaceSimulationResult
from utils.config import TEAM_COLORS, TrackProfile
from utils.logger import get_logger

try:
    import arcade
except Exception:  # pragma: no cover - runtime fallback
    arcade = None

WindowBase = arcade.Window if arcade is not None else object


@dataclass
class _TrackGeometry:
    """Polyline + cumulative lengths for progress interpolation."""

    points: list[tuple[float, float]]
    cumulative: np.ndarray
    total_length: float

    def point_at_progress(self, progress: float) -> tuple[float, float]:
        """Interpolate point along closed track polyline."""
        if not self.points:
            return 0.0, 0.0
        target = (progress % 1.0) * self.total_length
        index = int(np.searchsorted(self.cumulative, target, side="right"))
        index = max(1, min(index, len(self.points) - 1))

        prev_len = self.cumulative[index - 1]
        next_len = self.cumulative[index]
        span = max(1e-9, next_len - prev_len)
        ratio = (target - prev_len) / span

        x0, y0 = self.points[index - 1]
        x1, y1 = self.points[index]
        x = x0 + ratio * (x1 - x0)
        y = y0 + ratio * (y1 - y0)
        return x, y


class RaceReplayWindow(WindowBase):
    """Arcade top-down replay for simulated F1 races."""

    def __init__(
        self,
        simulation_result: RaceSimulationResult,
        track_profile: TrackProfile,
        width: int = 1400,
        height: int = 860,
        playback_speed: float = 18.0,
    ) -> None:
        if arcade is None:
            raise RuntimeError("Arcade is not installed. Install dependencies from requirements.txt.")

        super().__init__(width, height, f"F1 Replay - {track_profile.name}", update_rate=1 / 60)
        self.result = simulation_result
        self.track_profile = track_profile
        self.playback_speed = playback_speed
        self.elapsed_sim_time = 0.0
        self.max_time = float(self.result.standings["total_time_s"].max())
        self.logger = get_logger("f1_prediction.replay")

        self.track_geometry = self._build_track_geometry()
        self.driver_order = self.result.standings.sort_values("position")["driver"].tolist()
        self.background_top = arcade.color.DARK_SLATE_GRAY
        self.background_bottom = arcade.color.DARK_MIDNIGHT_BLUE

        arcade.set_background_color(arcade.color.BLACK)

    def on_update(self, delta_time: float) -> None:
        """Advance playback clock."""
        self.elapsed_sim_time += delta_time * self.playback_speed
        if self.elapsed_sim_time > self.max_time + 15.0:
            self.elapsed_sim_time = self.max_time + 15.0

    def on_draw(self) -> None:
        """Render current replay frame."""
        self.clear()
        self._draw_background()
        self._draw_track()

        states = self._collect_current_states()
        self._draw_cars(states)
        self._draw_ui(states)

    def _draw_background(self) -> None:
        """Draw gradient background."""
        arcade.draw_lrbt_rectangle_filled(
            left=0,
            right=self.width,
            bottom=0,
            top=self.height,
            color=self.background_bottom,
        )
        arcade.draw_lrtb_rectangle_filled(
            left=0,
            right=self.width,
            top=self.height,
            bottom=self.height * 0.65,
            color=self.background_top,
        )

    def _draw_track(self) -> None:
        """Render track boundaries and start line."""
        line_width_outer = 28
        line_width_inner = 20
        arcade.draw_line_strip(self.track_geometry.points, arcade.color.DIM_GRAY, line_width_outer)
        arcade.draw_line_strip(self.track_geometry.points, arcade.color.ASH_GREY, line_width_inner)

        start_a = self.track_geometry.point_at_progress(0.0)
        start_b = self.track_geometry.point_at_progress(0.015)
        arcade.draw_line(
            start_a[0],
            start_a[1],
            start_b[0],
            start_b[1],
            arcade.color.WHITE,
            4,
        )

    def _collect_current_states(self) -> list[dict]:
        """Build per-driver state at current replay time."""
        states = []
        for driver in self.driver_order:
            progress, speed, cumulative = self.result.get_interpolated_state(driver, self.elapsed_sim_time)
            lap_fraction = progress % 1.0
            x, y = self.track_geometry.point_at_progress(lap_fraction)
            states.append(
                {
                    "driver": driver,
                    "progress": progress,
                    "speed": speed,
                    "cumulative": cumulative,
                    "x": x,
                    "y": y,
                    "pit": self._is_pit_state(driver),
                }
            )

        states.sort(key=lambda row: (-row["progress"], row["cumulative"]))
        for index, state in enumerate(states, start=1):
            state["position"] = index
        return states

    def _draw_cars(self, states: list[dict]) -> None:
        """Render all cars with speed variation effect."""
        speed_values = [row["speed"] for row in states]
        min_speed = min(speed_values) if speed_values else 0.0
        max_speed = max(speed_values) if speed_values else 1.0
        speed_span = max(1e-6, max_speed - min_speed)

        for state in states:
            team = self._team_for_driver(state["driver"])
            color = TEAM_COLORS.get(team, TEAM_COLORS["Unknown"])
            speed_norm = (state["speed"] - min_speed) / speed_span

            base_radius = 7.0 + speed_norm * 4.8
            glow_alpha = int(90 + speed_norm * 130)
            glow_color = (*color, glow_alpha)
            car_color = color

            arcade.draw_circle_filled(state["x"], state["y"], base_radius + 5.0, glow_color)
            arcade.draw_circle_filled(state["x"], state["y"], base_radius, car_color)
            arcade.draw_circle_outline(state["x"], state["y"], base_radius, arcade.color.WHITE, 1.6)

            if state["pit"]:
                arcade.draw_circle_outline(
                    state["x"],
                    state["y"],
                    base_radius + 8.0,
                    arcade.color.YELLOW_ORANGE,
                    2.3,
                )

            label = state["driver"]
            arcade.draw_text(
                label,
                state["x"] + 10,
                state["y"] + 9,
                arcade.color.WHITE,
                11,
                bold=True,
            )

    def _draw_ui(self, states: list[dict]) -> None:
        """Render leaderboard, lap counter, and timing."""
        panel_x = self.width - 380
        panel_y = self.height - 32
        panel_w = 352
        panel_h = 420
        arcade.draw_lrtb_rectangle_filled(
            left=panel_x,
            right=panel_x + panel_w,
            top=panel_y,
            bottom=panel_y - panel_h,
            color=(10, 18, 28, 220),
        )
        arcade.draw_lrtb_rectangle_outline(
            left=panel_x,
            right=panel_x + panel_w,
            top=panel_y,
            bottom=panel_y - panel_h,
            color=arcade.color.WHITE_SMOKE,
            border_width=1.4,
        )

        leader = states[0] if states else None
        current_lap = int(min(self.result.total_laps, math.floor(leader["progress"]) + 1)) if leader else 0

        arcade.draw_text(
            f"{self.track_profile.name}",
            24,
            self.height - 38,
            arcade.color.WHITE,
            17,
            bold=True,
        )
        arcade.draw_text(
            f"Lap {current_lap} / {self.result.total_laps}",
            24,
            self.height - 68,
            arcade.color.SKY_BLUE,
            14,
            bold=True,
        )
        arcade.draw_text(
            f"Playback: {self.playback_speed:.1f}x",
            24,
            self.height - 93,
            arcade.color.LIGHT_GRAY,
            12,
        )

        title_y = panel_y - 26
        arcade.draw_text("LIVE LEADERBOARD", panel_x + 18, title_y, arcade.color.ORANGE, 14, bold=True)
        row_y = title_y - 28
        for state in states[:12]:
            position = state["position"]
            driver = state["driver"]
            team = self._team_for_driver(driver)
            color = TEAM_COLORS.get(team, TEAM_COLORS["Unknown"])
            gap = self._gap_to_leader(driver, states)

            arcade.draw_text(f"{position:>2}", panel_x + 16, row_y, arcade.color.WHITE, 12, bold=True)
            arcade.draw_circle_filled(panel_x + 56, row_y + 8, 5, color)
            arcade.draw_text(driver, panel_x + 70, row_y, arcade.color.WHITE, 12)
            gap_text = "LEADER" if position == 1 else f"+{gap:5.2f}s"
            arcade.draw_text(gap_text, panel_x + 248, row_y, arcade.color.LIGHT_GRAY, 11)
            row_y -= 27

        event_y = panel_y - panel_h + 20
        arcade.draw_text(
            "Status: replay running",
            panel_x + 18,
            event_y,
            arcade.color.LIGHT_GREEN,
            11,
        )

    def _build_track_geometry(self) -> _TrackGeometry:
        """Generate a closed-loop track polyline based on layout style."""
        points = self._generate_layout_points(self.track_profile.layout_style)
        if points[0] != points[-1]:
            points.append(points[0])

        cumulative = [0.0]
        for idx in range(1, len(points)):
            x0, y0 = points[idx - 1]
            x1, y1 = points[idx]
            segment = math.dist((x0, y0), (x1, y1))
            cumulative.append(cumulative[-1] + segment)
        cumulative_arr = np.array(cumulative, dtype=np.float64)
        return _TrackGeometry(points=points, cumulative=cumulative_arr, total_length=float(cumulative_arr[-1]))

    def _generate_layout_points(self, style: str, point_count: int = 520) -> list[tuple[float, float]]:
        """Create visually distinct track shapes."""
        cx = self.width * 0.43
        cy = self.height * 0.48
        rx = self.width * 0.30
        ry = self.height * 0.30
        points: list[tuple[float, float]] = []

        for i in range(point_count):
            t = 2.0 * math.pi * i / point_count
            if style in {"street_fast", "strip"}:
                wobble = 0.16 * math.sin(3 * t + 0.7) + 0.08 * math.cos(7 * t)
                x = cx + (rx * (1.08 + wobble)) * math.cos(t)
                y = cy + (ry * (0.78 + 0.07 * math.sin(2 * t))) * math.sin(t)
            elif style in {"harbor", "night_street"}:
                wobble = 0.20 * math.sin(4 * t - 0.4)
                x = cx + (rx * (0.88 + wobble)) * math.cos(t + 0.15 * math.sin(2 * t))
                y = cy + (ry * (0.84 + 0.18 * math.cos(3 * t))) * math.sin(t)
            elif style in {"flowing", "forest", "airfield"}:
                wobble = 0.11 * math.sin(6 * t)
                x = cx + (rx * (1.0 + wobble)) * math.cos(t + 0.14 * math.sin(3 * t))
                y = cy + (ry * (0.95 + 0.08 * math.cos(5 * t))) * math.sin(t)
            elif style in {"ovalish", "stadium"}:
                wobble = 0.05 * math.sin(8 * t)
                x = cx + (rx * (1.16 + wobble)) * math.cos(t)
                y = cy + (ry * (0.66 + 0.08 * math.sin(2 * t))) * math.sin(t)
            else:
                wobble = 0.12 * math.sin(5 * t + 0.3)
                x = cx + (rx * (1.0 + wobble)) * math.cos(t + 0.08 * math.sin(4 * t))
                y = cy + (ry * (0.90 + 0.10 * math.cos(3 * t))) * math.sin(t)

            points.append((x, y))
        return points

    def _team_for_driver(self, driver: str) -> str:
        """Resolve team by driver from standings."""
        row = self.result.standings[self.result.standings["driver"] == driver]
        if row.empty:
            return "Unknown"
        return str(row["team"].iloc[0])

    def _gap_to_leader(self, driver: str, states: list[dict]) -> float:
        """Approximate time gap to leader in replay."""
        if not states:
            return 0.0
        leader = states[0]
        current = next((row for row in states if row["driver"] == driver), leader)
        lap_gap = leader["progress"] - current["progress"]
        return float(max(0.0, lap_gap * self.track_profile.base_lap_time))

    def _is_pit_state(self, driver: str) -> bool:
        """Detect if a driver is in a pit-stop lap at current replay time."""
        snapshots = self.result.lap_records.get(driver, [])
        if not snapshots:
            return False
        for snap in snapshots:
            if self.elapsed_sim_time <= snap.cumulative_time_s:
                return bool(snap.pit_stop)
        return False


def launch_replay(
    simulation_result: RaceSimulationResult,
    track_profile: TrackProfile,
    playback_speed: float = 18.0,
) -> None:
    """Launch Arcade replay window."""
    if arcade is None:
        raise RuntimeError("Arcade is not installed. Install dependencies from requirements.txt.")
    RaceReplayWindow(
        simulation_result=simulation_result,
        track_profile=track_profile,
        playback_speed=playback_speed,
    )
    arcade.run()

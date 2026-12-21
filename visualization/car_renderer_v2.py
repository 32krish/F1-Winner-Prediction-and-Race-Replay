"""Professional car renderer with rotation, glow, shadow, and trails."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Callable

import numpy as np

from utils.config import TEAM_COLORS

try:
    import arcade
except Exception:  # pragma: no cover - runtime dependency
    arcade = None


TEAM_BROADCAST_COLORS: dict[str, tuple[int, int, int]] = {
    "Red Bull Racing": (18, 35, 132),
    "Ferrari": (224, 16, 30),
    "Mercedes": (195, 195, 195),
    "McLaren": (255, 140, 0),
    "Aston Martin": (0, 112, 76),
    "Alpine": (0, 146, 255),
    "Williams": (35, 102, 255),
    "RB": (70, 86, 255),
    "Sauber": (0, 200, 90),
    "Haas F1 Team": (178, 178, 178),
    "Unknown": (245, 245, 245),
}


@dataclass
class CarVisualState:
    """Per-frame car state used for rendering and leaderboard."""

    driver: str
    team: str
    x: float
    y: float
    angle_rad: float
    progress_laps: float
    lap_number: int
    speed_kmh: float
    tire_wear: float
    in_pit: bool
    finished: bool
    rank: int
    gap_to_leader_s: float


class CarRenderer:
    """Render cars with improved visibility and orientation cues."""

    def __init__(self) -> None:
        self.base_length = 26.0
        self.base_width = 12.2
        self.trail_len = 24

    def new_trail_buffer(self) -> deque[tuple[float, float]]:
        """Create a new trail deque."""
        return deque(maxlen=self.trail_len)

    def draw_cars(
        self,
        ordered_states: list[CarVisualState],
        trails: dict[str, deque[tuple[float, float]]],
        transform: Callable[[tuple[float, float]], tuple[float, float]],
        flash_strength: dict[str, float],
    ) -> None:
        """Draw all cars back-to-front."""
        if arcade is None or not ordered_states:
            return

        speeds = [state.speed_kmh for state in ordered_states]
        min_speed = min(speeds)
        max_speed = max(speeds)
        speed_span = max(1e-6, max_speed - min_speed)

        for state in reversed(ordered_states):
            self._draw_car(
                state=state,
                trail=trails.get(state.driver),
                transform=transform,
                speed_norm=(state.speed_kmh - min_speed) / speed_span,
                flash=flash_strength.get(state.driver, 0.0),
            )

    def _draw_car(
        self,
        state: CarVisualState,
        trail: deque[tuple[float, float]] | None,
        transform: Callable[[tuple[float, float]], tuple[float, float]],
        speed_norm: float,
        flash: float,
    ) -> None:
        """Draw one car entity."""
        team_color = self.team_color(state.team)
        x, y = transform((state.x, state.y))

        if trail is not None:
            self._draw_trail(trail, team_color, transform)

        # Speed glow
        glow_radius = 9.5 + 8.5 * speed_norm
        arcade.draw_circle_filled(x, y, glow_radius, (*team_color, 70))

        # Pit indicator
        if state.in_pit:
            arcade.draw_circle_outline(x, y, 14.5, (255, 208, 90), 2.4)

        # Shadow
        shadow = self._rotated_rectangle(x + 1.8, y - 1.8, self.base_length + 1.2, self.base_width + 1.3, state.angle_rad)
        arcade.draw_polygon_filled(shadow, (6, 6, 8, 155))

        # Body
        tire_dim = int(44 * state.tire_wear)
        body_color = (
            max(0, team_color[0] - tire_dim),
            max(0, team_color[1] - tire_dim),
            max(0, team_color[2] - tire_dim),
        )
        body = self._rotated_rectangle(
            x,
            y,
            self.base_length * (0.93 if state.in_pit else 1.0),
            self.base_width * (0.93 if state.in_pit else 1.0),
            state.angle_rad,
        )
        arcade.draw_polygon_filled(body, body_color)
        arcade.draw_polygon_outline(body, (245, 245, 245), 2.0)

        # Nose and cockpit highlight for better orientation
        nose = self._nose_triangle(x, y, state.angle_rad)
        cockpit = self._rotated_rectangle(x, y, self.base_length * 0.22, self.base_width * 0.40, state.angle_rad)
        arcade.draw_polygon_filled(nose, (250, 250, 250, 190))
        arcade.draw_polygon_filled(cockpit, (36, 36, 40, 180))

        if flash > 0.0:
            arcade.draw_circle_outline(x, y, 15.0 + 12.0 * flash, (255, 250, 138), 2.4)

        arcade.draw_text(
            self.driver_code(state.driver),
            x + 12,
            y + 9,
            (250, 250, 250),
            10,
            bold=True,
        )

    def _draw_trail(
        self,
        trail: deque[tuple[float, float]],
        color: tuple[int, int, int],
        transform: Callable[[tuple[float, float]], tuple[float, float]],
    ) -> None:
        """Draw fading trail dots."""
        points = list(trail)[-16:]
        if len(points) < 2:
            return
        for idx, (tx, ty) in enumerate(points):
            alpha = int(18 + 84 * (idx / max(1, len(points) - 1)))
            radius = 1.9 + idx * 0.11
            px, py = transform((tx, ty))
            arcade.draw_circle_filled(px, py, radius, (*color, alpha))

    def team_color(self, team: str) -> tuple[int, int, int]:
        """Return display color for a team."""
        if team in TEAM_BROADCAST_COLORS:
            return TEAM_BROADCAST_COLORS[team]
        if team in TEAM_COLORS:
            return TEAM_COLORS[team]
        return TEAM_BROADCAST_COLORS["Unknown"]

    def driver_code(self, driver: str) -> str:
        """Driver display code."""
        return str(driver).upper().strip()[:3]

    def _rotated_rectangle(
        self,
        cx: float,
        cy: float,
        length: float,
        width: float,
        angle_rad: float,
    ) -> list[tuple[float, float]]:
        """Build a rotated rectangle polygon."""
        hl = 0.5 * length
        hw = 0.5 * width
        corners = np.array(
            [[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]],
            dtype=np.float64,
        )
        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)
        rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float64)
        rotated = corners @ rot.T
        rotated[:, 0] += cx
        rotated[:, 1] += cy
        return [(float(x), float(y)) for x, y in rotated]

    def _nose_triangle(self, cx: float, cy: float, angle_rad: float) -> list[tuple[float, float]]:
        """Draw front nose triangle for heading clarity."""
        forward = np.array([math.cos(angle_rad), math.sin(angle_rad)], dtype=np.float64)
        lateral = np.array([-forward[1], forward[0]], dtype=np.float64)
        tip = np.array([cx, cy], dtype=np.float64) + forward * (self.base_length * 0.58)
        left = np.array([cx, cy], dtype=np.float64) + forward * (self.base_length * 0.20) + lateral * 2.2
        right = np.array([cx, cy], dtype=np.float64) + forward * (self.base_length * 0.20) - lateral * 2.2
        return [
            (float(tip[0]), float(tip[1])),
            (float(left[0]), float(left[1])),
            (float(right[0]), float(right[1])),
        ]

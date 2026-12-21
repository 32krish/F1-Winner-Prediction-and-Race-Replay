"""Car rendering module for the Arcade race replay."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np

from utils.config import TEAM_COLORS

try:
    import arcade
except Exception:  # pragma: no cover - runtime dependency
    arcade = None


TEAM_BROADCAST_COLORS: dict[str, tuple[int, int, int]] = {
    "Red Bull Racing": (16, 34, 128),
    "Ferrari": (220, 12, 28),
    "Mercedes": (192, 192, 192),
    "McLaren": (255, 132, 0),
    "Aston Martin": (0, 112, 72),
    "Alpine": (0, 146, 255),
    "Williams": (32, 98, 255),
    "RB": (70, 86, 255),
    "Sauber": (0, 200, 80),
    "Haas F1 Team": (175, 175, 175),
    "Unknown": (245, 245, 245),
}


@dataclass
class CarVisualState:
    """Renderable state for a single car at the current frame."""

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
    """Draw cars with rotation, glow, shadow, and trail effects."""

    def __init__(self) -> None:
        self.base_length = 24.0
        self.base_width = 11.0

    def draw_cars(
        self,
        ordered_states: list[CarVisualState],
        trails: dict[str, deque[tuple[float, float]]],
        transform: Callable[[tuple[float, float]], tuple[float, float]],
        flash_strength: dict[str, float],
    ) -> None:
        """Draw all cars back-to-front for clean overlap."""
        if arcade is None or not ordered_states:
            return

        speeds = [state.speed_kmh for state in ordered_states]
        min_speed = min(speeds)
        max_speed = max(speeds)
        span = max(1e-6, max_speed - min_speed)

        for state in reversed(ordered_states):
            color = self.team_color(state.team)
            trail_points = list(trails.get(state.driver, []))
            self._draw_trail(trail_points, color, transform)

            x, y = transform((state.x, state.y))
            speed_norm = (state.speed_kmh - min_speed) / span
            glow_radius = 9.0 + speed_norm * 7.5
            arcade.draw_circle_filled(x, y, glow_radius, (*color, 62))

            if state.in_pit:
                arcade.draw_circle_outline(x, y, 14.0, (255, 196, 92), 2.2)

            shadow_points = self._rotated_rectangle_points(
                x + 1.7,
                y - 1.7,
                self.base_length + 1.0,
                self.base_width + 1.2,
                state.angle_rad,
            )
            arcade.draw_polygon_filled(shadow_points, (4, 4, 6, 140))

            tire_dim = int(42 * state.tire_wear)
            body_color = (
                max(0, color[0] - tire_dim),
                max(0, color[1] - tire_dim),
                max(0, color[2] - tire_dim),
            )
            body_points = self._rotated_rectangle_points(
                x,
                y,
                self.base_length * (0.92 if state.in_pit else 1.0),
                self.base_width * (0.92 if state.in_pit else 1.0),
                state.angle_rad,
            )
            arcade.draw_polygon_filled(body_points, body_color)
            arcade.draw_polygon_outline(body_points, (238, 238, 238), 1.8)

            nose = self._nose_points(x, y, state.angle_rad)
            arcade.draw_polygon_filled(nose, (250, 250, 250, 180))

            pulse = flash_strength.get(state.driver, 0.0)
            if pulse > 0.0:
                radius = 14.0 + 13.0 * pulse
                arcade.draw_circle_outline(x, y, radius, (255, 248, 124), 2.3)

            arcade.draw_text(
                self.driver_code(state.driver),
                x + 12,
                y + 8.5,
                (245, 245, 245),
                10,
                bold=True,
            )

    def team_color(self, team: str) -> tuple[int, int, int]:
        """Get display color for a team."""
        if team in TEAM_BROADCAST_COLORS:
            return TEAM_BROADCAST_COLORS[team]
        if team in TEAM_COLORS:
            return TEAM_COLORS[team]
        return TEAM_BROADCAST_COLORS["Unknown"]

    def driver_code(self, driver: str) -> str:
        """3-letter display code."""
        return str(driver).upper().strip()[:3]

    def _draw_trail(
        self,
        points: Iterable[tuple[float, float]],
        color: tuple[int, int, int],
        transform: Callable[[tuple[float, float]], tuple[float, float]],
    ) -> None:
        """Draw a subtle fading trail behind each car."""
        trail = list(points)[-16:]
        if len(trail) < 2:
            return
        for idx, (tx, ty) in enumerate(trail):
            alpha = int(18 + (idx / max(1, len(trail) - 1)) * 82)
            radius = 2.0 + idx * 0.11
            x, y = transform((tx, ty))
            arcade.draw_circle_filled(x, y, radius, (*color, alpha))

    def _rotated_rectangle_points(
        self,
        cx: float,
        cy: float,
        length: float,
        width: float,
        angle_rad: float,
    ) -> list[tuple[float, float]]:
        """Create a rotated rectangle polygon."""
        half_length = length * 0.5
        half_width = width * 0.5
        corners = np.array(
            [
                [half_length, half_width],
                [half_length, -half_width],
                [-half_length, -half_width],
                [-half_length, half_width],
            ],
            dtype=np.float64,
        )
        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)
        rotation = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float64)
        rotated = corners @ rotation.T
        rotated[:, 0] += cx
        rotated[:, 1] += cy
        return [(float(x), float(y)) for x, y in rotated]

    def _nose_points(self, cx: float, cy: float, angle_rad: float) -> list[tuple[float, float]]:
        """Build a small triangular nose to emphasize heading."""
        front = np.array([math.cos(angle_rad), math.sin(angle_rad)], dtype=np.float64)
        side = np.array([-front[1], front[0]], dtype=np.float64)
        tip = np.array([cx, cy], dtype=np.float64) + front * (self.base_length * 0.56)
        left = np.array([cx, cy], dtype=np.float64) + front * (self.base_length * 0.18) + side * 2.1
        right = np.array([cx, cy], dtype=np.float64) + front * (self.base_length * 0.18) - side * 2.1
        return [
            (float(tip[0]), float(tip[1])),
            (float(left[0]), float(left[1])),
            (float(right[0]), float(right[1])),
        ]


# Re-export v2 implementation as the active API.
from visualization.car_renderer_v2 import CarRenderer as CarRenderer  # noqa: E402,F401
from visualization.car_renderer_v2 import CarVisualState as CarVisualState  # noqa: E402,F401

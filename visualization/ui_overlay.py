"""F1-style HUD overlay for the Arcade race replay."""

from __future__ import annotations

from collections import deque
from typing import Callable

import numpy as np

from visualization.car_renderer import CarVisualState
from visualization.track_renderer_v2 import TrackGeometry

try:
    import arcade
except Exception:  # pragma: no cover - runtime dependency
    arcade = None


class F1UIOverlay:
    """Draw broadcast-like overlay components."""

    def __init__(self, width: int, height: int) -> None:
        self.width = int(width)
        self.height = int(height)

    def resize(self, width: int, height: int) -> None:
        """Update overlay dimensions."""
        self.width = int(width)
        self.height = int(height)

    def draw_background(self) -> None:
        """Draw a dark themed gradient-ish background and subtle grid."""
        if arcade is None:
            return
        arcade.draw_lrbt_rectangle_filled(0, self.width, 0, self.height, (8, 12, 20))
        arcade.draw_lrbt_rectangle_filled(0, self.width, self.height * 0.66, self.height, (14, 21, 36))
        for x in range(0, self.width, 28):
            alpha = 11 if (x // 28) % 2 == 0 else 7
            arcade.draw_line(x, 0, x, self.height, (88, 118, 172, alpha), 1)

    def draw_header(
        self,
        track_name: str,
        source_event: str,
        source_season: int,
        lap_number: int,
        total_laps: int,
        playback_speed: float,
        status: str,
        follow_camera: bool,
    ) -> None:
        """Draw top-left title and top-center lap/status bar."""
        if arcade is None:
            return

        arcade.draw_text("F1 Race Simulation 2026", 24, self.height - 40, (255, 246, 218), 22, bold=True)
        subtitle = f"{track_name}  |  Track source: {source_event} ({source_season})"
        arcade.draw_text(subtitle, 24, self.height - 64, (158, 210, 255), 12)

        bar_w = 340
        bar_l = (self.width - bar_w) * 0.5
        bar_r = bar_l + bar_w
        bar_t = self.height - 18
        bar_b = bar_t - 46
        arcade.draw_lrbt_rectangle_filled(bar_l, bar_r, bar_b, bar_t, (11, 16, 27, 218))
        arcade.draw_lrbt_rectangle_outline(bar_l, bar_r, bar_b, bar_t, (84, 95, 120), 1.4)
        arcade.draw_text(f"Lap {lap_number}/{total_laps}", bar_l + 12, bar_b + 17, (122, 232, 255), 14, bold=True)
        camera_label = "FOLLOW" if follow_camera else "STATIC"
        right_text = f"x{playback_speed:.1f}  |  {status}  |  {camera_label}"
        arcade.draw_text(right_text, bar_l + 154, bar_b + 18, (232, 232, 236), 11)

    def draw_leaderboard(
        self,
        ordered_states: list[CarVisualState],
        team_color_lookup: Callable[[str], tuple[int, int, int]],
    ) -> None:
        """Draw the right-side live leaderboard."""
        if arcade is None:
            return

        left = self.width - 390
        right = self.width - 20
        top = self.height - 22
        bottom = 84

        arcade.draw_lrbt_rectangle_filled(left, right, bottom, top, (9, 14, 24, 226))
        arcade.draw_lrbt_rectangle_outline(left, right, bottom, top, (84, 92, 114), 1.5)
        arcade.draw_text("LIVE LEADERBOARD", left + 14, top - 28, (255, 166, 66), 14, bold=True)

        row_y = top - 58
        for state in ordered_states[:20]:
            pos_color = (255, 216, 96) if state.rank <= 3 else (244, 244, 244)
            gap_text = "LEADER" if state.rank == 1 else f"+{state.gap_to_leader_s:5.2f}s"
            if state.in_pit:
                gap_text = "PIT"

            arcade.draw_text(f"{state.rank:>2}", left + 12, row_y, pos_color, 11, bold=True)
            team_color = team_color_lookup(state.team)
            arcade.draw_circle_filled(left + 52, row_y + 7, 4.4, team_color)
            arcade.draw_text(state.driver[:3], left + 64, row_y, (244, 244, 244), 11, bold=True)
            arcade.draw_text(gap_text, left + 248, row_y, (200, 206, 220), 10)
            row_y -= 22

    def draw_event_feed(self, event_feed: deque[str]) -> None:
        """Draw bottom event ticker."""
        if arcade is None:
            return
        x = 24
        y = 82
        arcade.draw_lrbt_rectangle_filled(x, x + 530, y, y + 122, (10, 16, 28, 192))
        arcade.draw_lrbt_rectangle_outline(x, x + 530, y, y + 122, (74, 88, 116), 1.3)
        arcade.draw_text("Race Feed", x + 12, y + 96, (255, 180, 84), 12, bold=True)

        row = y + 72
        for text in list(event_feed)[:4]:
            arcade.draw_text(f"- {text}", x + 12, row, (230, 236, 245), 10)
            row -= 21

    def draw_controls_help(self) -> None:
        """Draw controls hint strip."""
        if arcade is None:
            return
        hint = "SPACE: Pause  |  LEFT/RIGHT: Speed  |  R: Restart  |  C: Camera  |  M: Mini-map"
        arcade.draw_text(hint, 24, 24, (176, 184, 201), 10)

    def draw_minimap(
        self,
        geometry: TrackGeometry,
        ordered_states: list[CarVisualState],
        team_color_lookup: Callable[[str], tuple[int, int, int]],
    ) -> None:
        """Draw optional mini-map with current top runners."""
        if arcade is None:
            return

        box_left = self.width - 374
        box_right = self.width - 36
        box_top = self.height - 502
        box_bottom = self.height - 742

        arcade.draw_lrbt_rectangle_filled(box_left, box_right, box_bottom, box_top, (8, 12, 20, 210))
        arcade.draw_lrbt_rectangle_outline(box_left, box_right, box_bottom, box_top, (70, 84, 110), 1.2)
        arcade.draw_text("Mini-map", box_left + 10, box_top - 20, (188, 212, 255), 11, bold=True)

        bounds = geometry.centerline
        x_min, y_min = bounds.min(axis=0)
        x_max, y_max = bounds.max(axis=0)
        span_x = max(1e-6, x_max - x_min)
        span_y = max(1e-6, y_max - y_min)

        def map_point(px: float, py: float) -> tuple[float, float]:
            mx = box_left + 18 + ((px - x_min) / span_x) * (box_right - box_left - 36)
            my = box_bottom + 22 + ((py - y_min) / span_y) * (box_top - box_bottom - 46)
            return float(mx), float(my)

        track_points = [map_point(float(x), float(y)) for x, y in geometry.centerline]
        arcade.draw_line_strip(track_points, (118, 128, 150), 3.0)

        for state in ordered_states[:12]:
            color = team_color_lookup(state.team)
            mx, my = map_point(state.x, state.y)
            arcade.draw_circle_filled(mx, my, 3.1, color)

        # Sector guides (S1, S2, S3) at thirds of lap distance.
        for idx, frac in enumerate((0.0, 1.0 / 3.0, 2.0 / 3.0), start=1):
            sx, sy, _, _ = geometry.center_path.sample(frac)
            mx, my = map_point(sx, sy)
            arcade.draw_circle_outline(mx, my, 7.2, (120, 224, 255), 1.2)
            arcade.draw_text(f"S{idx}", mx + 8, my + 4, (188, 236, 255), 9, bold=True)


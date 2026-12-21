"""High-quality real-time Arcade race replay system."""
# this is my arcade_replay.py file.
from __future__ import annotations

import math
import re
from collections import deque
from dataclasses import dataclass

import numpy as np

from simulation.entities import RaceSimulationResult
from utils.config import TEAM_COLORS, TrackProfile
from utils.logger import get_logger
from visualization.track_loader import load_track_layout
from visualization.track_renderer import TrackGeometry, TrackRenderer

try:
    import arcade
except Exception:  # pragma: no cover - runtime dependency
    arcade = None

WindowBase = arcade.Window if arcade is not None else object


TEAM_BROADCAST_COLORS: dict[str, tuple[int, int, int]] = {
    "Red Bull Racing": (16, 34, 128),   # Dark blue
    "Ferrari": (220, 12, 28),           # Red
    "Mercedes": (192, 192, 192),        # Silver
    "McLaren": (255, 132, 0),           # Orange
    "Aston Martin": (0, 112, 72),       # Green
    "Alpine": (0, 146, 255),
    "Williams": (32, 98, 255),
    "RB": (70, 86, 255),
    "Sauber": (0, 200, 80),
    "Haas F1 Team": (175, 175, 175),
    "Unknown": (245, 245, 245),
}


@dataclass
class DriverTimeline:
    """Time-indexed lap data for one driver."""

    driver: str
    team: str
    lap_numbers: np.ndarray
    lap_start_times: np.ndarray
    lap_end_times: np.ndarray
    lap_durations: np.ndarray
    pit_flags: np.ndarray
    tire_wear: np.ndarray
    speed_kmh: np.ndarray
    final_time: float

    def state_at(
        self,
        elapsed_time: float,
        total_laps: int,
    ) -> tuple[int, float, float, bool, float, float, bool, float]:
        """Return live timeline state for current race time."""
        if elapsed_time >= self.final_time:
            last_idx = len(self.lap_numbers) - 1
            return (
                total_laps,
                1.0,
                float(total_laps),
                False,
                float(self.tire_wear[last_idx]),
                float(self.speed_kmh[last_idx]),
                True,
                float(self.lap_durations[last_idx]),
            )

        idx = int(np.searchsorted(self.lap_end_times, elapsed_time, side="right"))
        idx = max(0, min(idx, len(self.lap_end_times) - 1))

        lap_start = float(self.lap_start_times[idx])
        lap_duration = max(1e-6, float(self.lap_durations[idx]))
        raw_local = float(np.clip((elapsed_time - lap_start) / lap_duration, 0.0, 1.0))

        wear = float(self.tire_wear[idx])
        visual_local = float(np.clip(raw_local ** (1.0 + 0.22 * wear), 0.0, 1.0))
        lap_number = int(self.lap_numbers[idx])
        progress_laps = float((lap_number - 1) + visual_local)
        speed = float(max(70.0, self.speed_kmh[idx] * (0.96 - 0.10 * wear + 0.05 * math.sin(raw_local * math.pi))))
        pit = bool(self.pit_flags[idx])
        return lap_number, visual_local, progress_laps, pit, wear, speed, False, lap_duration


@dataclass
class DriverRenderState:
    """Renderable per-frame driver state."""

    driver: str
    team: str
    x: float
    y: float
    angle_rad: float
    progress_laps: float
    lap_number: int
    local_fraction: float
    speed_kmh: float
    tire_wear: float
    in_pit: bool
    finished: bool
    rank: int = 0
    gap_to_leader_s: float = 0.0


@dataclass
class OvertakeFlash:
    """Short-lived visual effect for an overtake."""

    driver: str
    start_t: float
    duration: float = 1.1


class RaceReplayWindow(WindowBase):
    """Real-time F1 replay window with game-like visuals and controls."""

    def __init__(
        self,
        simulation_result: RaceSimulationResult,
        track_profile: TrackProfile,
        width: int = 1600,
        height: int = 900,
        playback_speed: float = 14.0,
    ) -> None:
        if arcade is None:
            raise RuntimeError("Arcade is not installed. Install dependencies from requirements.txt.")

        super().__init__(width, height, "F1 Race Simulation 2026", update_rate=1 / 120)
        self.logger = get_logger("f1_prediction.arcade_replay")
        self.result = simulation_result
        self.track_profile = track_profile
        self.base_playback_speed = float(playback_speed)
        self.playback_speed = float(playback_speed)
        self.min_speed = 0.5
        self.max_speed = 42.0
        self.elapsed_sim_time = 0.0
        self.max_sim_time = float(self.result.standings["total_time_s"].max()) + 2.0
        self.paused = False
        self.finished = False

        self.track_layout = load_track_layout(self.track_profile.name)
        self.track_renderer = TrackRenderer(
            self.track_layout,
            viewport=(44.0, self.width - 420.0, 70.0, self.height - 62.0),
        )
        self.track_bundle: TrackGeometry = self.track_renderer.build_geometry()
        self.track_geometry = self.track_bundle.center_path
        self.pit_geometry = self.track_bundle.pit_path
        self.pit_window = self.track_bundle.pit_window
        self.timelines = self._build_timelines()
        self.trails: dict[str, deque[tuple[float, float]]] = {
            driver: deque(maxlen=28) for driver in self.timelines
        }

        self.live_states: dict[str, DriverRenderState] = {}
        self.sorted_drivers: list[str] = []
        self.previous_order: list[str] = []
        self.last_overtake_t: dict[str, float] = {}
        self.overtake_flashes: list[OvertakeFlash] = []

        self.follow_leader = False
        self.show_minimap = True
        self.camera_offset = (0.0, 0.0)
        self.camera_zoom = 1.0
        self.target_camera_zoom = 1.0

        self.event_feed: deque[str] = deque(maxlen=6)
        self.parsed_events = self._parse_lap_events(self.result.events)
        self.next_event_idx = 0

        arcade.set_background_color((7, 10, 20))
        self.setup()

    def setup(self) -> None:
        """Reset replay to start."""
        self.elapsed_sim_time = 0.0
        self.playback_speed = self.base_playback_speed
        self.paused = False
        self.finished = False
        self.live_states.clear()
        self.sorted_drivers.clear()
        self.previous_order.clear()
        self.last_overtake_t.clear()
        self.overtake_flashes.clear()
        self.event_feed.clear()
        self.next_event_idx = 0
        self.camera_offset = (0.0, 0.0)
        self.camera_zoom = 1.0
        self.target_camera_zoom = 1.0
        for trail in self.trails.values():
            trail.clear()
        self._refresh_live_states()

    def on_update(self, delta_time: float) -> None:
        """Arcade callback."""
        self.update(delta_time)

    def update(self, delta_time: float) -> None:
        """Advance simulation time and recompute frame states."""
        if not self.paused and not self.finished:
            self.elapsed_sim_time += float(delta_time) * self.playback_speed
            if self.elapsed_sim_time >= self.max_sim_time:
                self.elapsed_sim_time = self.max_sim_time
                self.finished = True

        self._refresh_live_states()
        self._update_camera()
        self._prune_fx()

    def on_draw(self) -> None:
        """Render full frame."""
        self.clear()
        self._draw_background()
        self.draw_track()
        self.draw_cars()
        self.draw_leaderboard()
        self._draw_header()
        self._draw_event_feed()
        if self.show_minimap:
            self._draw_minimap()

    def draw_track(self) -> None:
        """Draw circuit and pit lane."""
        if arcade is None:
            return
        self.track_renderer.draw_track(self.track_bundle, self._apply_camera)

    def draw_cars(self) -> None:
        """Draw all cars with smooth movement and overtake/pit effects."""
        if arcade is None or not self.sorted_drivers:
            return

        speed_values = [self.live_states[d].speed_kmh for d in self.sorted_drivers]
        min_speed = min(speed_values)
        max_speed = max(speed_values)
        speed_span = max(1e-6, max_speed - min_speed)
        flash_state = self._active_flash_strength()

        # Draw from back to front for cleaner overlap.
        for driver in reversed(self.sorted_drivers):
            state = self.live_states[driver]
            trail = list(self.trails.get(driver, []))
            color = self._team_color(state.team)

            for idx, (tx, ty) in enumerate(trail[-14:]):
                alpha = int(20 + (idx / max(1, len(trail[-14:]))) * 70)
                radius = 2.0 + idx * 0.12
                x, y = self._apply_camera((tx, ty))
                arcade.draw_circle_filled(x, y, radius, (*color, alpha))

            x, y = self._apply_camera((state.x, state.y))
            speed_norm = (state.speed_kmh - min_speed) / speed_span
            glow_radius = 9.0 + speed_norm * 6.0
            arcade.draw_circle_filled(x, y, glow_radius, (*color, 68))

            car_length = 22.0
            car_width = 11.5
            if state.in_pit:
                car_length *= 0.90
                car_width *= 0.90
            if state.finished:
                car_width *= 0.95

            tire_dim = int(40 * state.tire_wear)
            body_color = (
                max(0, color[0] - tire_dim),
                max(0, color[1] - tire_dim),
                max(0, color[2] - tire_dim),
            )
            car_polygon = self._rotated_rectangle_points(x, y, car_length, car_width, state.angle_rad)
            arcade.draw_polygon_filled(car_polygon, body_color)
            arcade.draw_polygon_outline(car_polygon, (240, 240, 240), 2.0)

            if state.in_pit:
                arcade.draw_circle_outline(x, y, 13.5, (255, 208, 86), 2.4)

            flash_strength = flash_state.get(driver, 0.0)
            if flash_strength > 0.0:
                pulse_radius = 14.0 + 12.0 * flash_strength
                arcade.draw_circle_outline(x, y, pulse_radius, (255, 248, 125), 2.6)

            arcade.draw_text(
                self._driver_code(driver),
                x + 12,
                y + 9,
                (245, 245, 245),
                11,
                bold=True,
            )

    def draw_leaderboard(self) -> None:
        """Draw live leaderboard with position, driver, and gap."""
        if arcade is None:
            return

        panel_left = self.width - 386
        panel_right = self.width - 20
        panel_top = self.height - 22
        panel_bottom = 86

        arcade.draw_lrbt_rectangle_filled(panel_left, panel_right, panel_bottom, panel_top, (9, 14, 24, 225))
        arcade.draw_lrbt_rectangle_outline(panel_left, panel_right, panel_bottom, panel_top, (84, 92, 114), 1.5)

        leader_state = self.live_states[self.sorted_drivers[0]] if self.sorted_drivers else None
        leader_lap = leader_state.lap_number if leader_state else 0
        leader_lap = int(np.clip(leader_lap, 0, self.result.total_laps))

        arcade.draw_text("LIVE LEADERBOARD", panel_left + 14, panel_top - 28, (255, 166, 66), 14, bold=True)
        arcade.draw_text(
            f"Lap {leader_lap}/{self.result.total_laps}",
            panel_left + 14,
            panel_top - 52,
            (120, 220, 255),
            12,
            bold=True,
        )
        arcade.draw_text(
            f"Speed x{self.playback_speed:.1f}",
            panel_left + 150,
            panel_top - 52,
            (220, 220, 220),
            11,
        )

        row_y = panel_top - 82
        for driver in self.sorted_drivers[:20]:
            state = self.live_states[driver]
            pos_text = f"{state.rank:>2}"
            code = self._driver_code(driver)
            team_color = self._team_color(state.team)
            gap = "LEADER" if state.rank == 1 else f"+{state.gap_to_leader_s:5.2f}s"
            if state.in_pit:
                gap = "PIT"

            arcade.draw_text(pos_text, panel_left + 12, row_y, (244, 244, 244), 11, bold=True)
            arcade.draw_circle_filled(panel_left + 50, row_y + 7, 4.4, team_color)
            arcade.draw_text(code, panel_left + 63, row_y, (244, 244, 244), 11, bold=True)
            arcade.draw_text(gap, panel_left + 244, row_y, (200, 205, 218), 10)
            row_y -= 22

        status = "PAUSED" if self.paused else ("FINISHED" if self.finished else "RUNNING")
        arcade.draw_text(f"Status: {status}", panel_left + 14, panel_bottom + 12, (146, 246, 162), 10)

    def on_key_press(self, symbol: int, modifiers: int) -> None:
        """Keyboard controls for replay interactivity."""
        if arcade is None:
            return

        if symbol == arcade.key.SPACE:
            self.paused = not self.paused
        elif symbol == arcade.key.LEFT:
            self.playback_speed = max(self.min_speed, self.playback_speed * 0.80)
        elif symbol == arcade.key.RIGHT:
            self.playback_speed = min(self.max_speed, self.playback_speed * 1.25)
        elif symbol == arcade.key.R:
            self.setup()
        elif symbol == arcade.key.C:
            self.follow_leader = not self.follow_leader
        elif symbol == arcade.key.M:
            self.show_minimap = not self.show_minimap

    def _refresh_live_states(self) -> None:
        """Compute render states for the current frame."""
        states: dict[str, DriverRenderState] = {}
        for driver, timeline in self.timelines.items():
            lap_no, local_frac, progress_laps, pit_lap, wear, speed, finished, current_lap_duration = timeline.state_at(
                self.elapsed_sim_time,
                self.result.total_laps,
            )
            track_fraction = progress_laps / max(1, self.result.total_laps)
            x, y, angle = self.track_geometry.sample(track_fraction)

            in_pit = False
            if pit_lap and self.pit_geometry is not None:
                pit_entry, pit_exit = self.pit_window
                if pit_entry <= local_frac <= pit_exit:
                    pit_rel = (local_frac - pit_entry) / max(1e-6, pit_exit - pit_entry)
                    if 0.44 <= pit_rel <= 0.56:
                        pit_rel = 0.50
                        speed *= 0.08
                    x, y, angle = self.pit_geometry.sample(pit_rel)
                    in_pit = True

            state = DriverRenderState(
                driver=driver,
                team=timeline.team,
                x=x,
                y=y,
                angle_rad=angle,
                progress_laps=progress_laps,
                lap_number=lap_no,
                local_fraction=local_frac,
                speed_kmh=speed,
                tire_wear=wear,
                in_pit=in_pit,
                finished=finished,
            )
            states[driver] = state
            self.trails[driver].append((x, y))

        ranked = sorted(states.values(), key=lambda s: (s.progress_laps, -s.tire_wear), reverse=True)
        if ranked:
            leader = ranked[0]
            reference_lap_time = self._lap_duration(leader.driver, leader.lap_number)
            reference_lap_time = max(70.0, reference_lap_time)
            for idx, state in enumerate(ranked, start=1):
                state.rank = idx
                if idx == 1:
                    state.gap_to_leader_s = 0.0
                else:
                    state.gap_to_leader_s = max(0.0, (leader.progress_laps - state.progress_laps) * reference_lap_time)

            self._update_overtake_fx([state.driver for state in ranked])
            self._ingest_scheduled_events(leader.lap_number)

        self.live_states = {state.driver: state for state in ranked}
        self.sorted_drivers = [state.driver for state in ranked]

    def _build_timelines(self) -> dict[str, DriverTimeline]:
        """Convert simulation lap snapshots into timeline arrays."""
        timelines: dict[str, DriverTimeline] = {}
        team_lookup = {
            str(row["driver"]): str(row["team"])
            for _, row in self.result.standings.iterrows()
        }

        for driver, snapshots in self.result.lap_records.items():
            if not snapshots:
                continue
            ordered = sorted(snapshots, key=lambda snap: snap.lap)
            lap_numbers = np.array([snap.lap for snap in ordered], dtype=np.int32)
            lap_end_times = np.array([snap.cumulative_time_s for snap in ordered], dtype=np.float64)
            lap_start_times = np.concatenate(([0.0], lap_end_times[:-1]))
            lap_durations = np.maximum(1e-6, lap_end_times - lap_start_times)
            pit_flags = np.array([snap.pit_stop for snap in ordered], dtype=bool)
            wear = np.array([snap.tire_wear for snap in ordered], dtype=np.float64)
            speeds = np.array([snap.speed_kmh for snap in ordered], dtype=np.float64)
            timelines[driver] = DriverTimeline(
                driver=driver,
                team=team_lookup.get(driver, "Unknown"),
                lap_numbers=lap_numbers,
                lap_start_times=lap_start_times,
                lap_end_times=lap_end_times,
                lap_durations=lap_durations,
                pit_flags=pit_flags,
                tire_wear=wear,
                speed_kmh=speeds,
                final_time=float(lap_end_times[-1]),
            )
        return timelines

    def _driver_code(self, driver: str) -> str:
        """Normalize display code."""
        code = str(driver).upper().strip()
        return code[:3]

    def _team_color(self, team: str) -> tuple[int, int, int]:
        """Resolve broadcast team color."""
        if team in TEAM_BROADCAST_COLORS:
            return TEAM_BROADCAST_COLORS[team]
        if team in TEAM_COLORS:
            return TEAM_COLORS[team]
        return TEAM_BROADCAST_COLORS["Unknown"]

    def _lap_duration(self, driver: str, lap_number: int) -> float:
        """Fetch lap duration estimate for gap conversion."""
        timeline = self.timelines[driver]
        idx = int(np.clip(lap_number - 1, 0, len(timeline.lap_durations) - 1))
        return float(timeline.lap_durations[idx])

    def _update_overtake_fx(self, current_order: list[str]) -> None:
        """Detect ranking changes and trigger overtake effects."""
        if not self.previous_order:
            self.previous_order = current_order
            return

        previous_positions = {driver: idx for idx, driver in enumerate(self.previous_order)}
        for new_idx, driver in enumerate(current_order):
            old_idx = previous_positions.get(driver, new_idx)
            if old_idx <= new_idx:
                continue

            last_t = self.last_overtake_t.get(driver, -999.0)
            if self.elapsed_sim_time - last_t < 0.9:
                continue

            passed_driver = self.previous_order[new_idx] if new_idx < len(self.previous_order) else ""
            if passed_driver == driver and new_idx + 1 < len(self.previous_order):
                passed_driver = self.previous_order[new_idx + 1]
            if passed_driver and passed_driver != driver:
                self.event_feed.appendleft(f"{self._driver_code(driver)} overtook {self._driver_code(passed_driver)}")

            self.last_overtake_t[driver] = self.elapsed_sim_time
            self.overtake_flashes.append(OvertakeFlash(driver=driver, start_t=self.elapsed_sim_time))

        self.previous_order = current_order

    def _active_flash_strength(self) -> dict[str, float]:
        """Return flash intensity for active overtake effects."""
        active: dict[str, float] = {}
        for fx in self.overtake_flashes:
            progress = (self.elapsed_sim_time - fx.start_t) / max(1e-6, fx.duration)
            if 0.0 <= progress <= 1.0:
                active[fx.driver] = 1.0 - progress
        return active

    def _prune_fx(self) -> None:
        """Drop expired visual effects."""
        self.overtake_flashes = [
            fx for fx in self.overtake_flashes if (self.elapsed_sim_time - fx.start_t) <= fx.duration
        ]

    def _parse_lap_events(self, events: list[str]) -> list[tuple[int, str]]:
        """Parse simulation event strings with lap numbers."""
        parsed: list[tuple[int, str]] = []
        for text in events:
            match = re.match(r"Lap\s+(\d+):\s+(.*)", text)
            if match:
                parsed.append((int(match.group(1)), str(match.group(2))))
        parsed.sort(key=lambda row: row[0])
        return parsed

    def _ingest_scheduled_events(self, leader_lap: int) -> None:
        """Push lap-scoped simulation events into ticker."""
        while self.next_event_idx < len(self.parsed_events):
            lap_no, text = self.parsed_events[self.next_event_idx]
            if lap_no > leader_lap:
                break
            self.event_feed.appendleft(text)
            self.next_event_idx += 1

    def _update_camera(self) -> None:
        """Update optional follow-leader camera offset."""
        if not self.follow_leader or not self.sorted_drivers:
            self.camera_offset = (
                self.camera_offset[0] * 0.90,
                self.camera_offset[1] * 0.90,
            )
            self.target_camera_zoom = 1.0
        else:
            leader = self.live_states[self.sorted_drivers[0]]
            target_x = self.width * 0.36
            target_y = self.height * 0.50
            desired_offset = (target_x - leader.x, target_y - leader.y)
            self.camera_offset = (
                self.camera_offset[0] + (desired_offset[0] - self.camera_offset[0]) * 0.12,
                self.camera_offset[1] + (desired_offset[1] - self.camera_offset[1]) * 0.12,
            )
            self.target_camera_zoom = 1.10
        self.camera_zoom = self.camera_zoom + (self.target_camera_zoom - self.camera_zoom) * 0.10

    def _apply_camera(self, point: tuple[float, float]) -> tuple[float, float]:
        """Apply camera offset to one point."""
        x = point[0] + self.camera_offset[0]
        y = point[1] + self.camera_offset[1]
        if abs(self.camera_zoom - 1.0) < 1e-3:
            return x, y
        center_x = self.width * 0.34
        center_y = self.height * 0.50
        zx = center_x + (x - center_x) * self.camera_zoom
        zy = center_y + (y - center_y) * self.camera_zoom
        return zx, zy

    def _transform_points(self, points: np.ndarray) -> list[tuple[float, float]]:
        """Apply camera offset to a full polyline."""
        if self.camera_offset == (0.0, 0.0):
            return [(float(x), float(y)) for x, y in points]
        shifted = points + np.array(self.camera_offset, dtype=np.float64)
        return [(float(x), float(y)) for x, y in shifted]

    def _rotated_rectangle_points(
        self,
        cx: float,
        cy: float,
        length: float,
        width: float,
        angle_rad: float,
    ) -> list[tuple[float, float]]:
        """Build a rotated rectangle polygon."""
        hl = length * 0.5
        hw = width * 0.5
        corners = np.array(
            [
                [hl, hw],
                [hl, -hw],
                [-hl, -hw],
                [-hl, hw],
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

    def _draw_background(self) -> None:
        """Draw dark racing HUD background."""
        if arcade is None:
            return
        arcade.draw_lrbt_rectangle_filled(0, self.width, 0, self.height, (8, 12, 22))
        arcade.draw_lrbt_rectangle_filled(0, self.width, self.height * 0.68, self.height, (14, 20, 36))

        for x in range(0, self.width, 28):
            alpha = 10 if (x // 28) % 2 == 0 else 6
            arcade.draw_line(x, 0, x, self.height, (90, 120, 180, alpha), 1)

    def _draw_header(self) -> None:
        """Top-left dashboard information."""
        if arcade is None:
            return
        title = "F1 Race Simulation 2026"
        subtitle = f"{self.track_profile.name}  |  {self.track_profile.country}"
        arcade.draw_text(title, 24, self.height - 38, (255, 244, 210), 22, bold=True)
        arcade.draw_text(subtitle, 24, self.height - 64, (155, 207, 255), 12)

        controls = "SPACE: Pause  |  LEFT/RIGHT: Speed  |  R: Restart  |  C: Camera  |  M: Mini-map"
        arcade.draw_text(controls, 24, 26, (176, 184, 201), 10)

    def _draw_event_feed(self) -> None:
        """Event ticker for overtakes and race events."""
        if arcade is None:
            return
        x = 24
        y = 84
        arcade.draw_lrbt_rectangle_filled(x, x + 490, y, y + 114, (10, 16, 28, 190))
        arcade.draw_lrbt_rectangle_outline(x, x + 490, y, y + 114, (74, 88, 116), 1.4)
        arcade.draw_text("Race Feed", x + 12, y + 89, (255, 180, 84), 12, bold=True)

        row_y = y + 64
        for text in list(self.event_feed)[:3]:
            arcade.draw_text(f"- {text}", x + 12, row_y, (230, 236, 245), 10)
            row_y -= 22

    def _draw_minimap(self) -> None:
        """Bonus mini-map with live car dots."""
        if arcade is None:
            return

        box_left = self.width - 372
        box_right = self.width - 36
        box_top = self.height - 500
        box_bottom = self.height - 740

        arcade.draw_lrbt_rectangle_filled(box_left, box_right, box_bottom, box_top, (8, 12, 20, 210))
        arcade.draw_lrbt_rectangle_outline(box_left, box_right, box_bottom, box_top, (70, 84, 110), 1.2)
        arcade.draw_text("Mini-map", box_left + 10, box_top - 20, (188, 212, 255), 11, bold=True)

        bounds = self.track_geometry.points
        x_min, y_min = bounds.min(axis=0)
        x_max, y_max = bounds.max(axis=0)
        span_x = max(1e-6, x_max - x_min)
        span_y = max(1e-6, y_max - y_min)

        def map_point(px: float, py: float) -> tuple[float, float]:
            mx = box_left + 18 + ((px - x_min) / span_x) * (box_right - box_left - 36)
            my = box_bottom + 22 + ((py - y_min) / span_y) * (box_top - box_bottom - 46)
            return mx, my

        map_track = [map_point(float(x), float(y)) for x, y in self.track_geometry.points]
        arcade.draw_line_strip(map_track, (115, 125, 148), 3)
        for driver in self.sorted_drivers[:12]:
            state = self.live_states[driver]
            color = self._team_color(state.team)
            mx, my = map_point(state.x, state.y)
            arcade.draw_circle_filled(mx, my, 3.2, color)


def launch_replay(
    simulation_result: RaceSimulationResult,
    track_profile: TrackProfile,
    playback_speed: float = 14.0,
) -> None:
    """Launch real-time Arcade replay window."""
    if arcade is None:
        raise RuntimeError("Arcade is not installed. Install dependencies from requirements.txt.")

    RaceReplayWindow(
        simulation_result=simulation_result,
        track_profile=track_profile,
        playback_speed=playback_speed,
    )
    arcade.run()


# Use the v3 telemetry-track engine as the active public API.
from visualization.arcade_replay_v3 import RaceReplayWindow as RaceReplayWindow  # noqa: E402,F401
from visualization.arcade_replay_v3 import launch_replay as launch_replay  # noqa: E402,F401

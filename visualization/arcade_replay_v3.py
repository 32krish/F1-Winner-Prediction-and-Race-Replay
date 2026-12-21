"""Professional real-time F1 replay using true FastF1 telemetry."""
# this is my arcade_replay_v3.py file.

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import re

import numpy as np

from simulation.entities import RaceSimulationResult
from utils.config import TrackProfile
from utils.logger import get_logger
from visualization.car_renderer import CarRenderer, CarVisualState
from visualization.kerb_generator import KerbSet, generate_kerbs
from visualization.track_builder import BuiltTrack, build_track
from visualization.track_loader import TelemetryTrack, load_track_telemetry

try:
    import arcade
except Exception:  # pragma: no cover - runtime dependency
    arcade = None

WindowBase = arcade.Window if arcade is not None else object


LOGGER = get_logger("f1_prediction.arcade_replay")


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
    completed_laps: int

    def state_at(
        self,
        elapsed_time: float,
        total_laps: int,
    ) -> tuple[int, float, float, bool, float, float, bool, float]:
        """Return live lap state at a simulation time."""
        if elapsed_time >= self.final_time:
            last_idx = len(self.lap_numbers) - 1
            completed = int(max(0, min(total_laps, self.completed_laps)))
            return (
                completed,
                1.0,
                float(completed),
                False,
                float(self.tire_wear[last_idx]),
                float(self.speed_kmh[last_idx]),
                True,
                float(self.final_time),
            )

        idx = int(np.searchsorted(self.lap_end_times, elapsed_time, side="right"))
        idx = max(0, min(idx, len(self.lap_end_times) - 1))

        lap_start = float(self.lap_start_times[idx])
        lap_duration = max(1e-6, float(self.lap_durations[idx]))
        lap_fraction = float(np.clip((elapsed_time - lap_start) / lap_duration, 0.0, 1.0))
        lap_number = int(self.lap_numbers[idx])
        progress_laps = float((lap_number - 1) + lap_fraction)

        return (
            lap_number,
            lap_fraction,
            progress_laps,
            bool(self.pit_flags[idx]),
            float(self.tire_wear[idx]),
            float(self.speed_kmh[idx]),
            False,
            float(min(elapsed_time, self.final_time)),
        )


@dataclass
class OvertakeFlash:
    """Temporary pulse for recently overtaken cars."""

    driver: str
    start_t: float
    duration: float = 1.0


class RaceReplayWindow(WindowBase):
    """Live telemetry-based race replay window."""

    def __init__(
        self,
        simulation_result: RaceSimulationResult,
        track_profile: TrackProfile,
        season: int,
        width: int = 1600,
        height: int = 900,
        playback_speed: float = 14.0,
    ) -> None:
        if arcade is None:
            raise RuntimeError("Arcade is not installed.")

        super().__init__(width, height, f"F1 Race Simulation {season}", update_rate=1 / 60)
        self.result = simulation_result
        self.track_profile = track_profile
        self.season = season

        self.base_playback_speed = float(playback_speed)
        self.playback_speed = float(playback_speed)
        self.min_speed = 0.5
        self.max_speed = 45.0
        self.elapsed_sim_time = 0.0
        finite_times = np.asarray(self.result.standings["total_time_s"], dtype=np.float64)
        finite_times = finite_times[np.isfinite(finite_times)]
        self.max_sim_time = float(finite_times.max()) + 2.0 if len(finite_times) else 2.0
        self.paused = False
        self.finished = False

        self.telemetry_track = self._load_track()
        self.track = build_track(
            raw_xy=self.telemetry_track.closed_xy,
            viewport=(54.0, self.width - 418.0, 76.0, self.height - 66.0),
            base_width_px=54.0,
            width_variation=0.15,
            padding_ratio=0.055,
        )
        self.kerbs: KerbSet = generate_kerbs(
            track=self.track,
            kerb_width_px=8.0,
            corner_quantile=0.69,
            stripe_length_px=14.0,
            min_corner_points=8,
        )

        self._precompute_track_polygons()

        self.timelines = self._build_timelines()
        self.car_renderer = CarRenderer()
        self.trails = {driver: self.car_renderer.new_trail_buffer() for driver in self.timelines}

        self.live_states: dict[str, CarVisualState] = {}
        self.sorted_drivers: list[str] = []
        self.previous_order: list[str] = []
        self.last_overtake_t: dict[str, float] = {}
        self.overtake_flashes: list[OvertakeFlash] = []

        self.event_feed: deque[str] = deque(maxlen=6)
        self.parsed_events = self._parse_lap_events(self.result.events)
        self.next_event_idx = 0

        self.follow_camera = False
        self.show_minimap = True
        self.camera_offset = np.array([0.0, 0.0], dtype=np.float64)
        self.camera_zoom = 1.0
        self.target_zoom = 1.0

        self.setup()

    def setup(self) -> None:
        """Reset replay state."""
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
        self.camera_offset[:] = 0.0
        self.camera_zoom = 1.0
        self.target_zoom = 1.0
        for trail in self.trails.values():
            trail.clear()
        self._refresh_live_states()

    def on_update(self, delta_time: float) -> None:
        """Arcade update callback."""
        if not self.paused and not self.finished:
            self.elapsed_sim_time += float(delta_time) * self.playback_speed
            if self.elapsed_sim_time >= self.max_sim_time:
                self.elapsed_sim_time = self.max_sim_time
                self.finished = True

        self._refresh_live_states()
        self._update_camera(delta_time)
        self._prune_fx()

    def on_draw(self) -> None:
        """Arcade draw callback."""
        self.clear()
        self._draw_background()
        self._draw_track()

        ordered_states = [self.live_states[driver] for driver in self.sorted_drivers]
        self.car_renderer.draw_cars(
            ordered_states=ordered_states,
            trails=self.trails,
            transform=self._apply_camera,
            flash_strength=self._active_flash_strength(),
        )

        self._draw_header()
        self._draw_leaderboard(ordered_states)
        self._draw_event_feed()
        if self.show_minimap:
            self._draw_minimap(ordered_states)

    def on_key_press(self, symbol: int, modifiers: int) -> None:
        """Keyboard controls."""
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
            self.follow_camera = not self.follow_camera
        elif symbol == arcade.key.M:
            self.show_minimap = not self.show_minimap

    def on_resize(self, width: int, height: int) -> None:
        """Keep HUD usable after resize."""
        super().on_resize(width, height)

    def _load_track(self) -> TelemetryTrack:
        """Load real telemetry path for this circuit."""
        return load_track_telemetry(
            track_name=self.track_profile.name,
            season=self.season,
            force_refresh=False,
            smooth_alpha=0.06,
        )

    def _build_timelines(self) -> dict[str, DriverTimeline]:
        """Convert lap snapshots to arrays for real-time playback."""
        timelines: dict[str, DriverTimeline] = {}
        team_lookup = {str(row["driver"]): str(row["team"]) for _, row in self.result.standings.iterrows()}

        for driver, snapshots in self.result.lap_records.items():
            if not snapshots:
                continue
            ordered = sorted(snapshots, key=lambda snap: snap.lap)
            lap_numbers = np.array([snap.lap for snap in ordered], dtype=np.int32)
            lap_end_times = np.array([snap.cumulative_time_s for snap in ordered], dtype=np.float64)
            lap_start_times = np.concatenate(([0.0], lap_end_times[:-1]))
            lap_durations = np.maximum(1e-6, lap_end_times - lap_start_times)
            pit_flags = np.array([snap.pit_stop for snap in ordered], dtype=bool)
            tire_wear = np.array([snap.tire_wear for snap in ordered], dtype=np.float64)
            speed_kmh = np.array([snap.speed_kmh for snap in ordered], dtype=np.float64)

            timelines[driver] = DriverTimeline(
                driver=driver,
                team=team_lookup.get(driver, "Unknown"),
                lap_numbers=lap_numbers,
                lap_start_times=lap_start_times,
                lap_end_times=lap_end_times,
                lap_durations=lap_durations,
                pit_flags=pit_flags,
                tire_wear=tire_wear,
                speed_kmh=speed_kmh,
                final_time=float(lap_end_times[-1]),
                completed_laps=int(lap_numbers[-1]),
            )
        return timelines

    def _refresh_live_states(self) -> None:
        """Update all car states for current frame."""
        states: dict[str, CarVisualState] = {}
        driver_clock_s: dict[str, float] = {}
        total_laps = max(1, self.result.total_laps)

        for driver, timeline in self.timelines.items():
            lap_number, lap_fraction, progress_laps, pit_stop, tire_wear, base_speed, finished, driver_time_s = timeline.state_at(
                self.elapsed_sim_time,
                total_laps,
            )

            x, y, angle, curvature, _width = self.track.sample(lap_fraction)
            corner_slowdown = np.clip(1.18 - min(0.65, abs(curvature) * 5.2), 0.56, 1.16)
            tire_factor = np.clip(1.0 - tire_wear * 0.12, 0.76, 1.02)
            speed_kmh = max(75.0, base_speed * corner_slowdown * tire_factor)
            in_pit = bool(pit_stop and 0.84 <= lap_fraction <= 0.97)
            if in_pit:
                speed_kmh *= 0.45

            state = CarVisualState(
                driver=driver,
                team=timeline.team,
                x=x,
                y=y,
                angle_rad=angle,
                progress_laps=progress_laps,
                lap_number=lap_number,
                speed_kmh=float(speed_kmh),
                tire_wear=float(tire_wear),
                in_pit=in_pit,
                finished=finished,
                rank=0,
                gap_to_leader_s=0.0,
            )
            states[driver] = state
            driver_clock_s[driver] = float(driver_time_s)
            self.trails[driver].append((x, y))

        ranked = sorted(
            states.values(),
            key=lambda row: (row.progress_laps, -driver_clock_s[row.driver]),
            reverse=True,
        )
        if ranked:
            leader = ranked[0]
            leader_clock = driver_clock_s[leader.driver]
            leader_lap_time = self._lap_duration(leader.driver, leader.lap_number)
            leader_lap_time = max(70.0, leader_lap_time)

            for pos, state in enumerate(ranked, start=1):
                state.rank = pos
                if pos == 1:
                    state.gap_to_leader_s = 0.0
                else:
                    delta_laps = max(0.0, leader.progress_laps - state.progress_laps)
                    if delta_laps > 1e-6:
                        state.gap_to_leader_s = float(delta_laps * leader_lap_time)
                    else:
                        state.gap_to_leader_s = float(max(0.0, driver_clock_s[state.driver] - leader_clock))

            self._update_overtake_fx([item.driver for item in ranked])
            self._ingest_scheduled_events(leader.lap_number)

        self.live_states = {state.driver: state for state in ranked}
        self.sorted_drivers = [state.driver for state in ranked]

    def _lap_duration(self, driver: str, lap_number: int) -> float:
        """Return lap duration estimate for one driver."""
        timeline = self.timelines[driver]
        idx = int(np.clip(lap_number - 1, 0, len(timeline.lap_durations) - 1))
        return float(timeline.lap_durations[idx])

    def _update_overtake_fx(self, order: list[str]) -> None:
        """Detect order changes and emit visual/event effects."""
        if not self.previous_order:
            self.previous_order = order
            return

        previous_pos = {driver: idx for idx, driver in enumerate(self.previous_order)}
        for new_idx, driver in enumerate(order):
            old_idx = previous_pos.get(driver, new_idx)
            if old_idx <= new_idx:
                continue
            if self.elapsed_sim_time - self.last_overtake_t.get(driver, -999.0) < 0.9:
                continue

            passed = self.previous_order[new_idx] if new_idx < len(self.previous_order) else ""
            if passed and passed != driver:
                self.event_feed.appendleft(
                    f"{self.car_renderer.driver_code(driver)} overtook {self.car_renderer.driver_code(passed)}"
                )
            self.last_overtake_t[driver] = self.elapsed_sim_time
            self.overtake_flashes.append(OvertakeFlash(driver=driver, start_t=self.elapsed_sim_time))

        self.previous_order = order

    def _active_flash_strength(self) -> dict[str, float]:
        """Return per-driver flash intensity."""
        active: dict[str, float] = {}
        for flash in self.overtake_flashes:
            ratio = (self.elapsed_sim_time - flash.start_t) / max(1e-6, flash.duration)
            if 0.0 <= ratio <= 1.0:
                active[flash.driver] = 1.0 - ratio
        return active

    def _prune_fx(self) -> None:
        """Remove expired effects."""
        self.overtake_flashes = [
            flash for flash in self.overtake_flashes if (self.elapsed_sim_time - flash.start_t) <= flash.duration
        ]

    def _parse_lap_events(self, events: list[str]) -> list[tuple[int, str]]:
        """Parse simulation events with lap prefix."""
        parsed: list[tuple[int, str]] = []
        for text in events:
            match = re.match(r"Lap\s+(\d+):\s+(.*)", text)
            if match:
                parsed.append((int(match.group(1)), str(match.group(2))))
        parsed.sort(key=lambda row: row[0])
        return parsed

    def _ingest_scheduled_events(self, leader_lap: int) -> None:
        """Publish queued lap events."""
        while self.next_event_idx < len(self.parsed_events):
            lap_no, message = self.parsed_events[self.next_event_idx]
            if lap_no > leader_lap:
                break
            self.event_feed.appendleft(message)
            self.next_event_idx += 1

    def _precompute_track_polygons(self) -> None:
        """Precompute static track polygons for performance."""
        self.track_shadow_quads: list[list[tuple[float, float]]] = []
        self.track_asphalt_quads: list[list[tuple[float, float]]] = []
        self.track_inner_line = [(float(x), float(y)) for x, y in self.track.inner_boundary]
        self.track_outer_line = [(float(x), float(y)) for x, y in self.track.outer_boundary]
        self.racing_line = [(float(x), float(y)) for x, y in self.track.racing_line]

        for idx in range(len(self.track.inner_boundary) - 1):
            outer_a = self.track.outer_boundary[idx]
            outer_b = self.track.outer_boundary[idx + 1]
            inner_b = self.track.inner_boundary[idx + 1]
            inner_a = self.track.inner_boundary[idx]

            quad = [
                (float(outer_a[0]), float(outer_a[1])),
                (float(outer_b[0]), float(outer_b[1])),
                (float(inner_b[0]), float(inner_b[1])),
                (float(inner_a[0]), float(inner_a[1])),
            ]
            shadow_quad = [(point[0] + 2.1, point[1] - 2.1) for point in quad]
            self.track_shadow_quads.append(shadow_quad)
            self.track_asphalt_quads.append(quad)

    def _draw_background(self) -> None:
        """Draw dark broadcast-style background."""
        arcade.draw_lrbt_rectangle_filled(0, self.width, 0, self.height, (8, 12, 20))
        arcade.draw_lrbt_rectangle_filled(0, self.width, self.height * 0.66, self.height, (14, 21, 36))
        for x in range(0, self.width, 28):
            alpha = 10 if (x // 28) % 2 == 0 else 6
            arcade.draw_line(x, 0, x, self.height, (84, 112, 164, alpha), 1)

    def _draw_track(self) -> None:
        """Draw asphalt, boundaries, kerbs, and true racing line."""
        for quad in self.track_shadow_quads:
            points = [self._apply_camera(point) for point in quad]
            arcade.draw_polygon_filled(points, (10, 10, 12, 110))

        for quad in self.track_asphalt_quads:
            points = [self._apply_camera(point) for point in quad]
            arcade.draw_polygon_filled(points, (46, 46, 46))  # #2e2e2e

        outer = [self._apply_camera(point) for point in self.track_outer_line]
        inner = [self._apply_camera(point) for point in self.track_inner_line]
        arcade.draw_line_strip(outer, (242, 242, 242), 2.4)
        arcade.draw_line_strip(inner, (242, 242, 242), 2.4)

        for kerb_quad in self.kerbs.quads:
            points = [self._apply_camera(point) for point in kerb_quad.points]
            arcade.draw_polygon_filled(points, kerb_quad.color)

        racing = [self._apply_camera(point) for point in self.racing_line]
        arcade.draw_line_strip(racing, (74, 214, 255, 140), 2.0)

    def _draw_header(self) -> None:
        """Top-left title and top-center lap panel."""
        leader_lap = int(np.clip(self.live_states[self.sorted_drivers[0]].lap_number, 0, self.result.total_laps)) if self.sorted_drivers else 0
        status = "PAUSED" if self.paused else ("FINISHED" if self.finished else "RUNNING")

        arcade.draw_text(f"F1 Race Simulation {self.season}", 24, self.height - 40, (255, 246, 220), 22, bold=True)
        subtitle = f"{self.track_profile.name} | Source: {self.telemetry_track.source_event} ({self.telemetry_track.source_season})"
        arcade.draw_text(subtitle, 24, self.height - 64, (158, 208, 255), 12)

        panel_w = 360
        panel_l = (self.width - panel_w) * 0.5
        panel_r = panel_l + panel_w
        panel_t = self.height - 18
        panel_b = panel_t - 46
        arcade.draw_lrbt_rectangle_filled(panel_l, panel_r, panel_b, panel_t, (12, 18, 29, 218))
        arcade.draw_lrbt_rectangle_outline(panel_l, panel_r, panel_b, panel_t, (84, 95, 120), 1.3)
        arcade.draw_text(f"Lap {leader_lap}/{self.result.total_laps}", panel_l + 12, panel_b + 17, (124, 232, 255), 14, bold=True)
        cam_label = "FOLLOW" if self.follow_camera else "STATIC"
        arcade.draw_text(
            f"x{self.playback_speed:.1f} | {status} | {cam_label}",
            panel_l + 170,
            panel_b + 18,
            (232, 232, 236),
            11,
        )

        controls = "SPACE: Pause  LEFT/RIGHT: Speed  R: Restart  C: Camera  M: Minimap"
        arcade.draw_text(controls, 24, 24, (176, 184, 201), 10)

    def _draw_leaderboard(self, ordered_states: list[CarVisualState]) -> None:
        """Right panel leaderboard."""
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
            gap = "LEADER" if state.rank == 1 else f"+{state.gap_to_leader_s:5.2f}s"
            if state.in_pit:
                gap = "PIT"

            arcade.draw_text(f"{state.rank:>2}", left + 12, row_y, pos_color, 11, bold=True)
            color = self.car_renderer.team_color(state.team)
            arcade.draw_circle_filled(left + 52, row_y + 7, 4.4, color)
            arcade.draw_text(self.car_renderer.driver_code(state.driver), left + 64, row_y, (244, 244, 244), 11, bold=True)
            arcade.draw_text(gap, left + 248, row_y, (200, 206, 220), 10)
            row_y -= 22

    def _draw_event_feed(self) -> None:
        """Bottom race feed ticker."""
        x = 24
        y = 82
        arcade.draw_lrbt_rectangle_filled(x, x + 530, y, y + 122, (10, 16, 28, 192))
        arcade.draw_lrbt_rectangle_outline(x, x + 530, y, y + 122, (74, 88, 116), 1.3)
        arcade.draw_text("Race Feed", x + 12, y + 96, (255, 180, 84), 12, bold=True)

        row = y + 72
        for text in list(self.event_feed)[:4]:
            arcade.draw_text(f"- {text}", x + 12, row, (230, 236, 245), 10)
            row -= 21

    def _draw_minimap(self, ordered_states: list[CarVisualState]) -> None:
        """Top-right minimap."""
        left = self.width - 374
        right = self.width - 36
        top = self.height - 502
        bottom = self.height - 742

        arcade.draw_lrbt_rectangle_filled(left, right, bottom, top, (8, 12, 20, 210))
        arcade.draw_lrbt_rectangle_outline(left, right, bottom, top, (70, 84, 110), 1.2)
        arcade.draw_text("Mini-map", left + 10, top - 20, (188, 212, 255), 11, bold=True)

        bounds = self.track.centerline
        x_min, y_min = bounds.min(axis=0)
        x_max, y_max = bounds.max(axis=0)
        span_x = max(1e-6, x_max - x_min)
        span_y = max(1e-6, y_max - y_min)

        def map_point(px: float, py: float) -> tuple[float, float]:
            mx = left + 18 + ((px - x_min) / span_x) * (right - left - 36)
            my = bottom + 22 + ((py - y_min) / span_y) * (top - bottom - 46)
            return float(mx), float(my)

        track_line = [map_point(float(x), float(y)) for x, y in self.track.centerline]
        arcade.draw_line_strip(track_line, (118, 128, 150), 3.0)

        for state in ordered_states[:12]:
            color = self.car_renderer.team_color(state.team)
            mx, my = map_point(state.x, state.y)
            arcade.draw_circle_filled(mx, my, 3.1, color)

    def _update_camera(self, delta_time: float) -> None:
        """Update optional follow camera."""
        dt = float(max(1e-4, delta_time))
        if self.follow_camera and self.sorted_drivers:
            leader = self.live_states[self.sorted_drivers[0]]
            target_x = self.width * 0.35
            target_y = self.height * 0.50
            desired = np.array([target_x - leader.x, target_y - leader.y], dtype=np.float64)
            alpha = 1.0 - math.exp(-9.0 * dt)
            self.camera_offset += (desired - self.camera_offset) * alpha
            self.target_zoom = 1.10
        else:
            alpha = 1.0 - math.exp(-7.0 * dt)
            self.camera_offset += (np.array([0.0, 0.0]) - self.camera_offset) * alpha
            self.target_zoom = 1.0

        zoom_alpha = 1.0 - math.exp(-8.0 * dt)
        self.camera_zoom += (self.target_zoom - self.camera_zoom) * zoom_alpha

    def _apply_camera(self, point: tuple[float, float]) -> tuple[float, float]:
        """Transform world point using camera offset and zoom."""
        x = point[0] + float(self.camera_offset[0])
        y = point[1] + float(self.camera_offset[1])
        if abs(self.camera_zoom - 1.0) < 1e-4:
            return x, y
        anchor_x = self.width * 0.35
        anchor_y = self.height * 0.50
        zx = anchor_x + (x - anchor_x) * self.camera_zoom
        zy = anchor_y + (y - anchor_y) * self.camera_zoom
        return zx, zy


def launch_replay(
    simulation_result: RaceSimulationResult,
    track_profile: TrackProfile,
    season: int,
    playback_speed: float = 14.0,
) -> None:
    """Launch replay window."""
    if arcade is None:
        raise RuntimeError("Arcade is not installed.")
    RaceReplayWindow(
        simulation_result=simulation_result,
        track_profile=track_profile,
        season=season,
        playback_speed=playback_speed,
    )
    arcade.run()

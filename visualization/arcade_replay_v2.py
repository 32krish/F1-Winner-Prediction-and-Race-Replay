"""High-end real-time Arcade replay using real FastF1 track telemetry."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
import math
import re

import numpy as np

from simulation.entities import RaceSimulationResult
from utils.config import TrackProfile
from utils.logger import get_logger
from visualization.camera import ReplayCamera
from visualization.car_renderer import CarRenderer, CarVisualState
from visualization.track_from_fastf1 import FastF1TrackLayout, load_track_layout_from_fastf1
from visualization.track_renderer_v2 import TrackGeometry, TrackRenderer
from visualization.ui_overlay import F1UIOverlay

try:
    import arcade
except Exception:  # pragma: no cover - runtime dependency
    arcade = None

WindowBase = arcade.Window if arcade is not None else object


@dataclass
class DriverTimeline:
    """Time-indexed race progression for one driver."""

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
        """Return timeline state at simulation clock `elapsed_time`."""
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
        local_fraction = float(np.clip((elapsed_time - lap_start) / lap_duration, 0.0, 1.0))

        lap_number = int(self.lap_numbers[idx])
        # progress_laps: continuous laps completed including fractional current lap
        progress_laps = float((lap_number - 1) + local_fraction)
        # track_fraction: position on circuit as 0-1 fraction of one lap
        track_fraction = local_fraction
        return (
            lap_number,
            track_fraction,
            progress_laps,
            bool(self.pit_flags[idx]),
            float(self.tire_wear[idx]),
            float(self.speed_kmh[idx]),
            False,
            lap_duration,
        )


@dataclass
class OvertakeFlash:
    """Transient highlight shown when a car gains position."""

    driver: str
    start_t: float
    duration: float = 1.05


class RaceReplayWindow(WindowBase):
    """Modern live race replay with telemetry-derived track rendering."""

    def __init__(
        self,
        simulation_result: RaceSimulationResult,
        track_profile: TrackProfile,
        season: int | None = None,
        width: int = 1600,
        height: int = 900,
        playback_speed: float = 14.0,
    ) -> None:
        if arcade is None:
            raise RuntimeError("Arcade is not installed. Install dependencies from requirements.txt.")

        super().__init__(width, height, f"F1 Race Simulation {season or datetime.now().year}", update_rate=1 / 120)
        self.logger = get_logger("f1_prediction.arcade_replay")
        self.result = simulation_result
        self.track_profile = track_profile
        self.season = season or datetime.now().year

        self.base_playback_speed = float(playback_speed)
        self.playback_speed = float(playback_speed)
        self.min_speed = 0.5
        self.max_speed = 45.0
        self.elapsed_sim_time = 0.0
        self.max_sim_time = float(self.result.standings["total_time_s"].max()) + 2.0
        self.paused = False
        self.finished = False

        self.track_layout = self._load_track_layout()
        self.track_renderer = TrackRenderer(
            viewport=(56.0, self.width - 420.0, 80.0, self.height - 66.0),
            track_width_px=58.0,
            kerb_width_px=9.0,
        )
        self.track_geometry: TrackGeometry = self.track_renderer.build_geometry(
            self.track_layout,
            resample_count=690,
        )

        self.timelines = self._build_timelines()
        self.trails: dict[str, deque[tuple[float, float]]] = {
            driver: deque(maxlen=30) for driver in self.timelines
        }

        self.live_states: dict[str, CarVisualState] = {}
        self.sorted_drivers: list[str] = []
        self.previous_order: list[str] = []
        self.last_overtake_t: dict[str, float] = {}
        self.overtake_flashes: list[OvertakeFlash] = []

        self.car_renderer = CarRenderer()
        self.camera = ReplayCamera(self.width, self.height)
        self.ui_overlay = F1UIOverlay(self.width, self.height)
        self.show_minimap = True

        arcade.set_background_color((8, 12, 20))

        self.event_feed: deque[str] = deque(maxlen=6)
        self.parsed_events = self._parse_lap_events(self.result.events)
        self.next_event_idx = 0

        self.setup()

    def setup(self) -> None:
        """Reset replay runtime state."""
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
        self.camera.reset()
        for trail in self.trails.values():
            trail.clear()
        self._refresh_live_states()

    def on_update(self, delta_time: float) -> None:
        """Arcade update callback."""
        self.update(delta_time)

    def update(self, delta_time: float) -> None:
        """Advance replay and recompute car states."""
        if not self.paused and not self.finished:
            self.elapsed_sim_time += float(delta_time) * self.playback_speed
            if self.elapsed_sim_time >= self.max_sim_time:
                self.elapsed_sim_time = self.max_sim_time
                self.finished = True

        self._refresh_live_states()
        leader_pos = None
        if self.sorted_drivers:
            leader = self.live_states[self.sorted_drivers[0]]
            leader_pos = (leader.x, leader.y)
        self.camera.update(leader_pos, delta_time)
        self._prune_fx()

    def on_draw(self) -> None:
        """Arcade draw callback."""
        self.clear()
        self.ui_overlay.draw_background()
        self.track_renderer.draw_track(self.track_geometry, transform=self.camera.apply)

        ordered_states = [self.live_states[driver] for driver in self.sorted_drivers]
        self.car_renderer.draw_cars(
            ordered_states=ordered_states,
            trails=self.trails,
            transform=self.camera.apply,
            flash_strength=self._active_flash_strength(),
        )

        leader_lap = ordered_states[0].lap_number if ordered_states else 0
        status = "PAUSED" if self.paused else ("FINISHED" if self.finished else "RUNNING")
        self.ui_overlay.draw_header(
            track_name=self.track_profile.name,
            source_event=self.track_layout.source_event,
            source_season=self.season,
            lap_number=int(np.clip(leader_lap, 0, self.result.total_laps)),
            total_laps=self.result.total_laps,
            playback_speed=self.playback_speed,
            status=status,
            follow_camera=self.camera.follow_enabled,
        )
        self.ui_overlay.draw_leaderboard(ordered_states, team_color_lookup=self.car_renderer.team_color)
        self.ui_overlay.draw_event_feed(self.event_feed)
        self.ui_overlay.draw_controls_help()
        if self.show_minimap:
            self.ui_overlay.draw_minimap(
                geometry=self.track_geometry,
                ordered_states=ordered_states,
                team_color_lookup=self.car_renderer.team_color,
            )

    def on_key_press(self, symbol: int, modifiers: int) -> None:
        """Interactive replay controls."""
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
            self.camera.toggle_follow()
        elif symbol == arcade.key.M:
            self.show_minimap = not self.show_minimap

    def on_resize(self, width: int, height: int) -> None:
        """Keep camera and UI aligned when window size changes."""
        super().on_resize(width, height)
        self.camera.resize(width, height)
        self.ui_overlay.resize(width, height)

    def _load_track_layout(self) -> FastF1TrackLayout:
        """Load telemetry layout for the selected track."""
        drs_count = max(1, int(self.track_profile.drs_zones))
        return load_track_layout_from_fastf1(
            track_name=self.track_profile.name,
            target_season=self.season,
            drs_zone_count=drs_count,
        )

    def _refresh_live_states(self) -> None:
        """Compute render-state map for all drivers."""
        states: dict[str, CarVisualState] = {}
        total_laps = max(1, self.result.total_laps)

        for driver, timeline in self.timelines.items():
            lap_no, lap_t, progress_laps, pit_lap, tire_wear, base_speed, finished, current_lap_time = timeline.state_at(
                self.elapsed_sim_time,
                total_laps,
            )

            # Use lap_t (0-1 within current lap) for track position sampling.
            x, y, angle, curvature = self.track_geometry.sample_time_fraction(lap_t)
            in_pit = False
            if pit_lap and self.track_geometry.pit_path is not None:
                dist_frac = self.track_geometry.distance_fraction_from_time(lap_t)
                pit_rel = self._pit_window_progress(dist_frac)
                if pit_rel is not None:
                    if 0.45 <= pit_rel <= 0.57:
                        pit_rel = 0.51
                        base_speed *= 0.07
                    x, y, angle, _ = self.track_geometry.pit_path.sample(pit_rel)
                    in_pit = True

            corner_factor = np.clip(1.16 - min(0.62, abs(curvature) * 4.8), 0.55, 1.16)
            tire_factor = np.clip(1.0 - tire_wear * 0.13, 0.74, 1.02)
            speed = max(120.0, base_speed * corner_factor * tire_factor)

            state = CarVisualState(
                driver=driver,
                team=timeline.team,
                x=x,
                y=y,
                angle_rad=angle,
                progress_laps=progress_laps,
                lap_number=lap_no,
                speed_kmh=speed,
                tire_wear=tire_wear,
                in_pit=in_pit,
                finished=finished,
                rank=0,
                gap_to_leader_s=0.0,
            )
            states[driver] = state
            self.trails[driver].append((x, y))

        ranked = sorted(states.values(), key=lambda state: state.progress_laps, reverse=True)
        if ranked:
            leader = ranked[0]

            for index, state in enumerate(ranked, start=1):
                state.rank = index
                if index == 1:
                    state.gap_to_leader_s = 0.0
                else:
                    # Gap in laps × average lap time gives approximate time gap
                    delta_laps = max(0.0, leader.progress_laps - state.progress_laps)
                    # Use the follower's lap time as reference (more accurate for their pace)
                    reference_lap_time = self._lap_duration(state.driver, state.lap_number)
                    reference_lap_time = max(70.0, reference_lap_time)
                    state.gap_to_leader_s = round(delta_laps * reference_lap_time, 2)

            self._update_overtake_fx([state.driver for state in ranked])
            self._ingest_scheduled_events(leader.lap_number)

        self.live_states = {state.driver: state for state in ranked}
        self.sorted_drivers = [state.driver for state in ranked]

    def _pit_window_progress(self, lap_distance_fraction: float) -> float | None:
        """Convert lap fraction to pit-lane relative progress."""
        start, end = self.track_geometry.pit_window
        lap_fraction = lap_distance_fraction % 1.0
        if end >= start:
            if not (start <= lap_fraction <= end):
                return None
            return (lap_fraction - start) / max(1e-6, end - start)
        # Wrapped interval
        if lap_fraction < start and lap_fraction > end:
            return None
        if lap_fraction >= start:
            return (lap_fraction - start) / max(1e-6, (1.0 - start) + end)
        return ((1.0 - start) + lap_fraction) / max(1e-6, (1.0 - start) + end)

    def _build_timelines(self) -> dict[str, DriverTimeline]:
        """Convert lap snapshots to per-driver timeline arrays."""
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
            speed = np.array([snap.speed_kmh for snap in ordered], dtype=np.float64)

            timelines[driver] = DriverTimeline(
                driver=driver,
                team=team_lookup.get(driver, "Unknown"),
                lap_numbers=lap_numbers,
                lap_start_times=lap_start_times,
                lap_end_times=lap_end_times,
                lap_durations=lap_durations,
                pit_flags=pit_flags,
                tire_wear=tire_wear,
                speed_kmh=speed,
                final_time=float(lap_end_times[-1]),
            )
        return timelines

    def _lap_duration(self, driver: str, lap_number: int) -> float:
        """Return a driver's lap duration for gap conversion."""
        timeline = self.timelines[driver]
        idx = int(np.clip(lap_number - 1, 0, len(timeline.lap_durations) - 1))
        return float(timeline.lap_durations[idx])

    def _parse_lap_events(self, events: list[str]) -> list[tuple[int, str]]:
        """Parse simulator events of the form 'Lap X: event text'."""
        parsed: list[tuple[int, str]] = []
        for event in events:
            match = re.match(r"Lap\s+(\d+):\s+(.*)", event)
            if match:
                parsed.append((int(match.group(1)), str(match.group(2))))
        parsed.sort(key=lambda row: row[0])
        return parsed

    def _ingest_scheduled_events(self, leader_lap: int) -> None:
        """Append new lap-tagged events to feed when leader reaches that lap."""
        while self.next_event_idx < len(self.parsed_events):
            lap_number, text = self.parsed_events[self.next_event_idx]
            if lap_number > leader_lap:
                break
            self.event_feed.appendleft(text)
            self.next_event_idx += 1

    def _update_overtake_fx(self, current_order: list[str]) -> None:
        """Detect order changes to trigger overtake flash/events."""
        if not self.previous_order:
            self.previous_order = current_order
            return

        old_position = {driver: idx for idx, driver in enumerate(self.previous_order)}
        for new_idx, driver in enumerate(current_order):
            old_idx = old_position.get(driver, new_idx)
            if old_idx <= new_idx:
                continue
            if self.elapsed_sim_time - self.last_overtake_t.get(driver, -999.0) < 0.9:
                continue

            passed_driver = self.previous_order[new_idx] if new_idx < len(self.previous_order) else ""
            if passed_driver and passed_driver != driver:
                self.event_feed.appendleft(f"{driver[:3]} overtook {passed_driver[:3]}")
            self.last_overtake_t[driver] = self.elapsed_sim_time
            self.overtake_flashes.append(OvertakeFlash(driver=driver, start_t=self.elapsed_sim_time))

        self.previous_order = current_order

    def _active_flash_strength(self) -> dict[str, float]:
        """Get active intensity for overtake flash effect."""
        active: dict[str, float] = {}
        for flash in self.overtake_flashes:
            progress = (self.elapsed_sim_time - flash.start_t) / max(1e-6, flash.duration)
            if 0.0 <= progress <= 1.0:
                active[flash.driver] = 1.0 - progress
        return active

    def _prune_fx(self) -> None:
        """Remove finished transient visual effects."""
        self.overtake_flashes = [
            flash for flash in self.overtake_flashes if (self.elapsed_sim_time - flash.start_t) <= flash.duration
        ]


def launch_replay(
    simulation_result: RaceSimulationResult,
    track_profile: TrackProfile,
    season: int | None = None,
    playback_speed: float = 14.0,
) -> None:
    """Launch the live Arcade replay window."""
    if arcade is None:
        raise RuntimeError("Arcade is not installed. Install dependencies from requirements.txt.")

    RaceReplayWindow(
        simulation_result=simulation_result,
        track_profile=track_profile,
        season=season,
        playback_speed=playback_speed,
    )
    arcade.run()


"""Professional F1 Race Replay - Broadcast Quality Visualization."""
# this is my professional_replay.py file.

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from simulation.entities import RaceSimulationResult
from utils.config import TrackProfile
from utils.logger import get_logger
from visualization.telemetry_track_loader import load_real_track_telemetry
from visualization.track_builder import build_track_geometry, normalize_to_viewport
from visualization.kerb_generator import detect_corners_and_generate_kerbs
from visualization.professional_car_renderer import ProfessionalCarRenderer, CarState
from visualization.professional_track_renderer import ProfessionalTrackRenderer

try:
    import arcade
except Exception:
    arcade = None

WindowBase = arcade.Window if arcade is not None else object

LOGGER = get_logger("f1_prediction.professional_replay")


@dataclass
class DriverTimeline:
    """Driver race timeline."""
    driver: str
    team: str
    lap_numbers: np.ndarray
    lap_end_times: np.ndarray
    lap_start_times: np.ndarray
    lap_durations: np.ndarray
    speed_kmh: np.ndarray
    pit_flags: np.ndarray
    final_time: float


class ProfessionalF1Replay(WindowBase):
    """Professional F1 race replay with real telemetry."""
    
    def __init__(
        self,
        simulation_result: RaceSimulationResult,
        track_profile: TrackProfile,
        season: int,
        width: int = 1600,
        height: int = 900,
        playback_speed: float = 12.0,
    ):
        if arcade is None:
            raise RuntimeError("Arcade required")
        
        super().__init__(width, height, f"F1 {season} - {track_profile.name}", update_rate=1/120)
        
        self.result = simulation_result
        self.track_profile = track_profile
        self.season = season
        
        # Playback control
        self.playback_speed = playback_speed
        self.elapsed_time = 0.0
        self.max_time = float(simulation_result.standings["total_time_s"].max()) + 2.0
        self.paused = False
        self.finished = False
        
        # Load REAL track from telemetry
        LOGGER.info("Loading REAL track telemetry...")
        track_data = load_real_track_telemetry(track_profile.name, season)
        
        # Build track geometry with proper width
        LOGGER.info("Building track geometry with realistic width...")
        geometry = build_track_geometry(
            track_data.x_coords,
            track_data.y_coords,
            track_width_meters=12.0,
        )
        
        # Normalize to viewport
        self.geometry = normalize_to_viewport(
            geometry,
            viewport_left=50,
            viewport_right=width - 400,
            viewport_bottom=70,
            viewport_top=height - 70,
            padding=0.08,
        )
        
        # Detect corners and generate kerbs
        LOGGER.info("Detecting corners for kerb placement...")
        self.kerb_segments = detect_corners_and_generate_kerbs(
            self.geometry.curvature,
            curvature_threshold=0.12,
            min_corner_length=8,
        )
        LOGGER.info("Found %d corner segments", len(self.kerb_segments))
        
        # Build driver timelines
        self.timelines = self._build_timelines()
        
        # Renderers
        self.track_renderer = ProfessionalTrackRenderer()
        self.car_renderer = ProfessionalCarRenderer()
        
        # State
        self.car_states: list[CarState] = []
        self.overtake_flashes: dict[str, float] = {}
        
        arcade.set_background_color((12, 16, 24))
        
        LOGGER.info("Professional replay initialized")
    
    def on_update(self, delta_time: float) -> None:
        """Update simulation."""
        if not self.paused and not self.finished:
            self.elapsed_time += delta_time * self.playback_speed
            
            if self.elapsed_time >= self.max_time:
                self.elapsed_time = self.max_time
                self.finished = True
        
        # Update car states
        self._update_car_states()
        
        # Decay overtake flashes
        for driver in list(self.overtake_flashes.keys()):
            self.overtake_flashes[driver] -= delta_time * 2.0
            if self.overtake_flashes[driver] <= 0:
                del self.overtake_flashes[driver]
    
    def on_draw(self) -> None:
        """Render frame."""
        self.clear()
        
        # 1. Background
        self.track_renderer.draw_background(self.width, self.height)
        
        # 2. Track
        self.track_renderer.draw_track(
            self.geometry,
            self.kerb_segments,
        )
        
        # 3. Cars (back to front)
        for state in reversed(self.car_states):
            # Trail
            color = self.car_renderer._get_team_color(state.team)
            self.car_renderer.draw_trail(state.driver, state.x, state.y, color)
            
            # Car
            flash = self.overtake_flashes.get(state.driver, 0.0)
            self.car_renderer.draw_car(state, flash_intensity=flash)
        
        # 4. UI
        self._draw_ui()
    
    def on_key_press(self, symbol: int, modifiers: int) -> None:
        """Handle keyboard."""
        if symbol == arcade.key.SPACE:
            self.paused = not self.paused
        elif symbol == arcade.key.LEFT:
            self.playback_speed = max(0.5, self.playback_speed * 0.8)
        elif symbol == arcade.key.RIGHT:
            self.playback_speed = min(40.0, self.playback_speed * 1.25)
        elif symbol == arcade.key.R:
            self.elapsed_time = 0.0
            self.finished = False
            self.paused = False
    
    def _build_timelines(self) -> dict[str, DriverTimeline]:
        """Build driver timelines from simulation."""
        timelines = {}
        team_lookup = {
            str(row["driver"]): str(row["team"])
            for _, row in self.result.standings.iterrows()
        }
        
        for driver, snapshots in self.result.lap_records.items():
            if not snapshots:
                continue
            
            ordered = sorted(snapshots, key=lambda s: s.lap)
            
            lap_numbers = np.array([s.lap for s in ordered], dtype=np.int32)
            lap_end_times = np.array([s.cumulative_time_s for s in ordered], dtype=np.float64)
            lap_start_times = np.concatenate(([0.0], lap_end_times[:-1]))
            lap_durations = np.maximum(1e-6, lap_end_times - lap_start_times)
            speed_kmh = np.array([s.speed_kmh for s in ordered], dtype=np.float64)
            pit_flags = np.array([s.pit_stop for s in ordered], dtype=bool)
            
            timelines[driver] = DriverTimeline(
                driver=driver,
                team=team_lookup.get(driver, "Unknown"),
                lap_numbers=lap_numbers,
                lap_end_times=lap_end_times,
                lap_start_times=lap_start_times,
                lap_durations=lap_durations,
                speed_kmh=speed_kmh,
                pit_flags=pit_flags,
                final_time=float(lap_end_times[-1]),
            )
        
        return timelines
    
    def _update_car_states(self) -> None:
        """Update all car positions and states."""
        states = []
        
        for driver, timeline in self.timelines.items():
            # Find current lap
            if self.elapsed_time >= timeline.final_time:
                lap_idx = len(timeline.lap_numbers) - 1
                lap_fraction = 1.0
                finished = True
            else:
                lap_idx = int(np.searchsorted(timeline.lap_end_times, self.elapsed_time, side="right"))
                lap_idx = max(0, min(lap_idx, len(timeline.lap_end_times) - 1))
                
                lap_start = timeline.lap_start_times[lap_idx]
                lap_duration = timeline.lap_durations[lap_idx]
                lap_fraction = np.clip((self.elapsed_time - lap_start) / lap_duration, 0.0, 1.0)
                finished = False
            
            # Position on track
            track_fraction = lap_fraction
            x, y, angle = self._sample_track_position(track_fraction)
            
            # Speed
            speed = float(timeline.speed_kmh[lap_idx])
            
            # Adjust speed for corners
            curv_idx = int(track_fraction * len(self.geometry.curvature)) % len(self.geometry.curvature)
            curvature = abs(self.geometry.curvature[curv_idx])
            corner_factor = np.clip(1.0 - curvature * 2.5, 0.5, 1.0)
            speed *= corner_factor
            
            # Progress
            lap_number = int(timeline.lap_numbers[lap_idx])
            progress_laps = (lap_number - 1) + lap_fraction
            
            states.append(CarState(
                driver=driver,
                team=timeline.team,
                x=x,
                y=y,
                angle_rad=angle,
                speed_kmh=speed,
                rank=0,
                gap_s=0.0,
                in_pit=bool(timeline.pit_flags[lap_idx]),
                finished=finished,
            ))
        
        # Sort by progress
        states.sort(key=lambda s: (s.finished, -self._get_progress(s.driver)), reverse=False)
        
        # Assign ranks and gaps
        if states:
            leader_progress = self._get_progress(states[0].driver)
            for i, state in enumerate(states):
                state.rank = i + 1
                if i == 0:
                    state.gap_s = 0.0
                else:
                    progress_diff = leader_progress - self._get_progress(state.driver)
                    state.gap_s = progress_diff * 90.0  # Approximate
        
        self.car_states = states
    
    def _get_progress(self, driver: str) -> float:
        """Get driver's lap progress."""
        timeline = self.timelines[driver]
        if self.elapsed_time >= timeline.final_time:
            return float(len(timeline.lap_numbers))
        
        lap_idx = int(np.searchsorted(timeline.lap_end_times, self.elapsed_time, side="right"))
        lap_idx = max(0, min(lap_idx, len(timeline.lap_end_times) - 1))
        
        lap_start = timeline.lap_start_times[lap_idx]
        lap_duration = timeline.lap_durations[lap_idx]
        lap_fraction = np.clip((self.elapsed_time - lap_start) / lap_duration, 0.0, 1.0)
        
        return float(timeline.lap_numbers[lap_idx] - 1 + lap_fraction)
    
    def _sample_track_position(self, fraction: float) -> tuple[float, float, float]:
        """Sample position and heading on track."""
        fraction = fraction % 1.0
        n = len(self.geometry.centerline)
        idx = int(fraction * n) % n
        next_idx = (idx + 1) % n
        
        p1 = self.geometry.centerline[idx]
        p2 = self.geometry.centerline[next_idx]
        
        # Interpolate position
        local_t = (fraction * n) - idx
        x = p1[0] + local_t * (p2[0] - p1[0])
        y = p1[1] + local_t * (p2[1] - p1[1])
        
        # Compute heading
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        angle = math.atan2(dy, dx)
        
        return float(x), float(y), float(angle)
    
    def _draw_ui(self) -> None:
        """Draw UI overlay."""
        # Title
        arcade.draw_text(
            f"F1 {self.season} - {self.track_profile.name}",
            20, self.height - 40,
            (255, 255, 255), 20, bold=True
        )
        
        # Lap counter
        if self.car_states:
            leader_lap = int(self._get_progress(self.car_states[0].driver)) + 1
            arcade.draw_text(
                f"Lap {leader_lap}/{self.result.total_laps}",
                self.width // 2, self.height - 40,
                (255, 255, 255), 18, bold=True,
                anchor_x="center"
            )
        
        # Leaderboard
        self._draw_leaderboard()
        
        # Controls
        arcade.draw_text(
            "SPACE: Pause | LEFT/RIGHT: Speed | R: Restart",
            20, 20,
            (180, 180, 180), 10
        )
    
    def _draw_leaderboard(self) -> None:
        """Draw live leaderboard."""
        x = self.width - 380
        y = self.height - 80
        
        arcade.draw_text("LIVE STANDINGS", x, y, (255, 200, 100), 14, bold=True)
        y -= 30
        
        for state in self.car_states[:15]:
            color = self.car_renderer._get_team_color(state.team)
            
            # Position
            arcade.draw_text(f"{state.rank:2d}", x, y, (255, 255, 255), 11, bold=True)
            
            # Team color dot
            arcade.draw_circle_filled(x + 30, y + 6, 4, color)
            
            # Driver
            arcade.draw_text(state.driver[:3], x + 45, y, (255, 255, 255), 11, bold=True)
            
            # Gap
            gap_text = "LEAD" if state.rank == 1 else f"+{state.gap_s:.1f}s"
            arcade.draw_text(gap_text, x + 250, y, (200, 200, 200), 10)
            
            y -= 22


def launch_professional_replay(
    simulation_result: RaceSimulationResult,
    track_profile: TrackProfile,
    season: int,
    playback_speed: float = 12.0,
) -> None:
    """Launch professional F1 replay."""
    if arcade is None:
        raise RuntimeError("Arcade required")
    
    ProfessionalF1Replay(
        simulation_result,
        track_profile,
        season,
        playback_speed=playback_speed,
    )
    arcade.run()

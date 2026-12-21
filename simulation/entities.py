"""Domain entities used by the race simulator and replay engine."""
# this is my entities.py file.

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass
class LapSnapshot:
    """One driver's state at end of a lap."""

    lap: int
    lap_time_s: float
    cumulative_time_s: float
    position: int
    tire_compound: str
    tire_wear: float
    pit_stop: bool
    weather_temp_c: float
    rainfall_mm: float
    safety_car_active: bool
    speed_kmh: float


@dataclass
class DriverState:
    """Mutable race state for a driver."""

    driver: str
    team: str
    grid_position: int
    base_skill: float
    team_performance: float
    winner_probability: float
    current_position: int = 0
    total_time_s: float = 0.0
    tire_compound: str = "MEDIUM"
    tire_wear: float = 0.06
    tire_age_laps: int = 1
    pit_stops: int = 0
    history: list[LapSnapshot] = field(default_factory=list)

    def append_snapshot(self, snapshot: LapSnapshot) -> None:
        """Append a lap snapshot to history."""
        self.history.append(snapshot)


@dataclass
class RaceSimulationResult:
    """Simulation outputs used by analytics and visualization."""

    track_name: str
    total_laps: int
    standings: pd.DataFrame
    lap_records: dict[str, list[LapSnapshot]]
    events: list[str]
    winner_probabilities: pd.DataFrame

    def to_lap_dataframe(self) -> pd.DataFrame:
        """Convert nested lap records into a tabular dataframe."""
        rows: list[dict[str, Any]] = []
        for driver, snapshots in self.lap_records.items():
            for snap in snapshots:
                rows.append(
                    {
                        "driver": driver,
                        "lap": snap.lap,
                        "lap_time_s": snap.lap_time_s,
                        "total_time_s": snap.cumulative_time_s,
                        "position": snap.position,
                        "compound": snap.tire_compound,
                        "tire_wear": snap.tire_wear,
                        "pit_stop": snap.pit_stop,
                        "weather_temp_c": snap.weather_temp_c,
                        "weather_rainfall_mm": snap.rainfall_mm,
                        "safety_car_active": snap.safety_car_active,
                        "speed_kmh": snap.speed_kmh,
                    }
                )
        return pd.DataFrame(rows)

    def get_interpolated_state(self, driver: str, elapsed_time: float) -> tuple[float, float, float]:
        """Return (lap_progress, speed_kmh, cumulative_time) at playback time."""
        snapshots = self.lap_records.get(driver, [])
        if not snapshots:
            return 0.0, 0.0, 0.0

        previous_time = 0.0
        previous_lap = 0
        previous_speed = snapshots[0].speed_kmh
        for snap in snapshots:
            if elapsed_time <= snap.cumulative_time_s:
                lap_duration = max(1e-6, snap.lap_time_s)
                frac = (elapsed_time - previous_time) / lap_duration
                lap_progress = previous_lap + max(0.0, min(1.0, frac))
                return lap_progress, snap.speed_kmh, snap.cumulative_time_s
            previous_time = snap.cumulative_time_s
            previous_lap = snap.lap
            previous_speed = snap.speed_kmh

        return float(self.total_laps), previous_speed, snapshots[-1].cumulative_time_s


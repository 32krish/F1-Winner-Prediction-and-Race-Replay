"""Load real F1 track geometry from FastF1 telemetry - NO approximations."""
# thi is my telemetry_track_loader.py file.

from __future__ import annotations

from dataclasses import dataclass
import logging

import numpy as np

from utils.logger import get_logger

try:
    import fastf1
except Exception:
    fastf1 = None

LOGGER = get_logger("f1_prediction.telemetry_track")

# Reduce FastF1 noise
for name in ("fastf1", "fastf1.req", "requests_cache", "urllib3"):
    logging.getLogger(name).setLevel(logging.ERROR)


@dataclass(frozen=True)
class RealTrackData:
    """Raw telemetry track data - no approximations."""
    
    x_coords: np.ndarray  # Raw X coordinates from telemetry
    y_coords: np.ndarray  # Raw Y coordinates from telemetry
    track_name: str
    season: int
    total_points: int


def load_real_track_telemetry(
    track_name: str,
    season: int = 2024,
) -> RealTrackData:
    """Load REAL track coordinates from FastF1 telemetry.
    
    NO manual shapes, NO approximations, NO heavy smoothing.
    """
    if fastf1 is None:
        raise RuntimeError("FastF1 required for real track visualization")
    
    LOGGER.info("Loading REAL telemetry for %s (%s)", track_name, season)
    
    # Load session
    session = fastf1.get_session(season, track_name, "R")
    session.load(laps=True, telemetry=True, weather=False, messages=False)
    
    # Get fastest lap (cleanest racing line)
    fastest_lap = session.laps.pick_fastest()
    if fastest_lap is None:
        raise RuntimeError(f"No fastest lap data for {track_name} {season}")
    
    # Get position data
    pos_data = fastest_lap.get_pos_data()
    if pos_data is None or pos_data.empty:
        raise RuntimeError(f"No position telemetry for {track_name} {season}")
    
    # Extract RAW coordinates
    x_raw = pos_data["X"].values.astype(np.float64)
    y_raw = pos_data["Y"].values.astype(np.float64)
    
    # Remove NaN/invalid points
    valid = ~(np.isnan(x_raw) | np.isnan(y_raw))
    x_clean = x_raw[valid]
    y_clean = y_raw[valid]
    
    if len(x_clean) < 100:
        raise RuntimeError(f"Insufficient telemetry points: {len(x_clean)}")
    
    # MINIMAL cleanup only - remove duplicate consecutive points
    x_final, y_final = _remove_duplicates(x_clean, y_clean)
    
    LOGGER.info("Loaded %d real telemetry points", len(x_final))
    
    return RealTrackData(
        x_coords=x_final,
        y_coords=y_final,
        track_name=track_name,
        season=season,
        total_points=len(x_final),
    )


def _remove_duplicates(x: np.ndarray, y: np.ndarray, threshold: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Remove consecutive duplicate points only."""
    if len(x) < 2:
        return x, y
    
    keep = [True]
    for i in range(1, len(x)):
        dist = np.sqrt((x[i] - x[i-1])**2 + (y[i] - y[i-1])**2)
        keep.append(dist >= threshold)
    
    return x[keep], y[keep]

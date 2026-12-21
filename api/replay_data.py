"""Convert F1 replay results into JSON-safe data for the React frontend."""

from __future__ import annotations

from typing import Any

import numpy as np

from simulation.entities import RaceSimulationResult
from visualization.track_loader import load_track_telemetry
from visualization.track_builder import build_track


def build_replay_payload(
    result: RaceSimulationResult,
    season: int,
    track: str,
    mode: str,
) -> dict[str, Any]:
    """Convert a RaceSimulationResult into a frontend-friendly payload."""

    # ---------------------------------------------------------
    # Load real FastF1 telemetry and build professional track
    # geometry used by the browser replay.
    # ---------------------------------------------------------
    track_data = load_track_telemetry(track, season)

    track_geometry = build_track(
        track_data.closed_xy,
        viewport=(0.0, 900.0, 0.0, 700.0),
    )

    # ---------------------------------------------------------
    # Driver lap data
    # ---------------------------------------------------------
    drivers: list[dict[str, Any]] = []

    for driver, snapshots in result.lap_records.items():
        if not snapshots:
            continue

        standings_row = result.standings[
            result.standings["driver"].astype(str) == str(driver)
        ]

        if standings_row.empty:
            team = "Unknown"
            final_position = 20
            final_time = float(snapshots[-1].cumulative_time_s)
            final_gap = 0.0
        else:
            row = standings_row.iloc[0]

            team = str(row.get("team", "Unknown"))
            final_position = _safe_int(row.get("position"), 20)

            final_time = _safe_float(
                row.get("total_time_s"),
                snapshots[-1].cumulative_time_s,
            )

            final_gap = _safe_float(
                row.get("gap_to_leader_s"),
                0.0,
            )

        laps: list[dict[str, Any]] = []

        for snapshot in snapshots:
            laps.append(
                {
                    "lap": int(snapshot.lap),
                    "lap_time_s": _safe_float(snapshot.lap_time_s),
                    "cumulative_time_s": _safe_float(
                        snapshot.cumulative_time_s
                    ),
                    "position": int(snapshot.position),
                    "tire_compound": str(snapshot.tire_compound),
                    "tire_wear": _safe_float(snapshot.tire_wear),
                    "pit_stop": bool(snapshot.pit_stop),
                    "weather_temp_c": _safe_float(
                        snapshot.weather_temp_c
                    ),
                    "rainfall_mm": _safe_float(
                        snapshot.rainfall_mm
                    ),
                    "safety_car_active": bool(
                        snapshot.safety_car_active
                    ),
                    "speed_kmh": _safe_float(
                        snapshot.speed_kmh
                    ),
                }
            )

        drivers.append(
            {
                "driver": str(driver),
                "team": team,
                "final_position": final_position,
                "final_time_s": final_time,
                "gap_to_leader_s": final_gap,
                "completed_laps": len(laps),
                "laps": laps,
            }
        )

    drivers.sort(key=lambda item: item["final_position"])

    # ---------------------------------------------------------
    # Final standings
    # ---------------------------------------------------------
    standings: list[dict[str, Any]] = []

    for _, row in result.standings.iterrows():
        standings.append(
            {
                "position": _safe_int(
                    row.get("position"),
                    20,
                ),
                "driver": str(
                    row.get("driver", "UNK")
                ),
                "team": str(
                    row.get("team", "Unknown")
                ),
                "total_time_s": _safe_float(
                    row.get("total_time_s"),
                    0.0,
                ),
                "gap_to_leader_s": _safe_float(
                    row.get("gap_to_leader_s"),
                    0.0,
                ),
                "pit_stops": _safe_int(
                    row.get("pit_stops"),
                    0,
                ),
                "best_lap_s": _safe_float(
                    row.get("best_lap_s"),
                    0.0,
                ),
                "completed_laps": _safe_int(
                    row.get("completed_laps"),
                    0,
                ),
                "status": str(
                    row.get("status", "UNKNOWN")
                ),
            }
        )

    # ---------------------------------------------------------
    # Winner probabilities
    # ---------------------------------------------------------
    winner_probabilities: list[dict[str, Any]] = []

    if result.winner_probabilities is not None:
        for _, row in result.winner_probabilities.iterrows():
            winner_probabilities.append(
                {
                    "driver": str(
                        row.get("driver", "UNK")
                    ),
                    "team": str(
                        row.get("team", "Unknown")
                    ),
                    "grid_position": _safe_int(
                        row.get("grid_position"),
                        20,
                    ),
                    "win_probability": _safe_float(
                        row.get("win_probability"),
                        0.0,
                    ),
                }
            )

    # ---------------------------------------------------------
    # Real track geometry for React Canvas
    # ---------------------------------------------------------
    track_payload = {
        "centerline": track_geometry.centerline.tolist(),
        "inner_boundary": track_geometry.inner_boundary.tolist(),
        "outer_boundary": track_geometry.outer_boundary.tolist(),
        "racing_line": track_geometry.racing_line.tolist(),
        "normals": track_geometry.normals.tolist(),
        "tangents": track_geometry.tangents.tolist(),
        "curvature": track_geometry.curvature.tolist(),
        "width_profile": track_geometry.width_profile.tolist(),
        "cumulative_distance": (
            track_geometry.cumulative_distance.tolist()
        ),
        "total_distance": float(
            track_geometry.total_distance
        ),
    }

    # ---------------------------------------------------------
    # Final JSON payload
    # ---------------------------------------------------------
    return {
        "status": "success",
        "race": {
            "season": int(season),
            "track": str(track),
            "mode": str(mode),
            "total_laps": int(result.total_laps),
        },
        "drivers": drivers,
        "standings": standings,
        "events": [
            str(event)
            for event in result.events
        ],
        "winner_probabilities": winner_probabilities,
        "track": track_payload,
    }


def _safe_float(
    value: object,
    default: float = 0.0,
) -> float:
    """Convert numeric values to JSON-safe finite floats."""

    try:
        number = float(value)

        if not np.isfinite(number):
            return float(default)

        return number

    except (TypeError, ValueError):
        return float(default)


def _safe_int(
    value: object,
    default: int = 0,
) -> int:
    """Convert values to JSON-safe integers."""

    try:
        return int(value)

    except (TypeError, ValueError):
        return int(default)
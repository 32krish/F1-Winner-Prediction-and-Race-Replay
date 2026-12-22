"""Build replay data directly from real FastF1 race sessions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable

import numpy as np
import pandas as pd

from simulation.entities import LapSnapshot, RaceSimulationResult
from utils.config import CACHE_DIR, TrackProfile

try:
    import fastf1
except Exception:  # pragma: no cover - runtime dependency
    fastf1 = None


@dataclass(frozen=True)
class RealRaceInfo:
    """Metadata for a resolved real race session."""

    season: int
    event_name: str


def build_real_race_result(
    season: int,
    track_name: str,
    track_profile: TrackProfile,
) -> tuple[RaceSimulationResult, RealRaceInfo]:
    """Prefer bundled CSV data; use FastF1 only when unavailable."""
    result = _load_precomputed_race(season, track_name, track_profile)
    if result is not None:
        return result

    return _build_from_fastf1(season, track_name, track_profile)


def _load_precomputed_race(
    season: int,
    track_name: str,
    track_profile: TrackProfile,
) -> tuple[RaceSimulationResult, RealRaceInfo] | None:
    """Build historical replay from bundled Austrian GP CSV files."""
    root = Path(__file__).resolve().parent.parent / "data" / "precomputed"
    race_path = root / "austrian_gp_races_2022_2026.csv"
    lap_path = root / "austrian_gp_laps_2022_2026.csv"

    if "austrian" not in _normalize_text(track_name):
        return None
    if not race_path.is_file() or not lap_path.is_file():
        return None

    races = pd.read_csv(race_path)
    laps = pd.read_csv(lap_path)

    race_required = {
        "season", "event_name", "driver", "team", "finish_position",
        "grid_position", "laps_completed", "pit_stop_count", "best_lap_time_s"
    }
    lap_required = {
        "season", "event_name", "driver", "lap", "lap_time_s", "position",
        "compound", "tire_life", "pit_stop", "weather_temp_c",
        "weather_rainfall_mm"
    }

    if not race_required.issubset(races.columns):
        raise RuntimeError(f"Race CSV missing columns: {race_required - set(races.columns)}")
    if not lap_required.issubset(laps.columns):
        raise RuntimeError(f"Lap CSV missing columns: {lap_required - set(laps.columns)}")

    races["season"] = pd.to_numeric(races["season"], errors="coerce")
    laps["season"] = pd.to_numeric(laps["season"], errors="coerce")
    races = races[races["season"] == season].copy()
    laps = laps[laps["season"] == season].copy()

    if races.empty or laps.empty:
        return None

    events = races["event_name"].dropna().astype(str).unique().tolist()
    event = _best_event_match(events, _aliases(track_name))
    if event is None:
        return None

    races = races[races["event_name"].astype(str) == event].copy()
    laps = laps[laps["event_name"].astype(str) == event].copy()

    if races.empty or laps.empty:
        return None

    weather_temp = pd.to_numeric(laps["weather_temp_c"], errors="coerce").mean()
    weather_rain = pd.to_numeric(laps["weather_rainfall_mm"], errors="coerce").mean()
    weather_temp = float(weather_temp) if np.isfinite(weather_temp) else 28.0
    weather_rain = float(weather_rain) if np.isfinite(weather_rain) else 0.0

    lap_records = {}
    standings_rows = []
    pit_events = []

    races["finish_position"] = pd.to_numeric(races["finish_position"], errors="coerce")
    races = races.sort_values(["finish_position", "driver"])

    for _, row in races.iterrows():
        driver = str(row["driver"]).strip()
        driver_laps = laps[laps["driver"].astype(str).str.strip() == driver].copy()
        driver_laps["lap"] = pd.to_numeric(driver_laps["lap"], errors="coerce")
        driver_laps["lap_time_s"] = pd.to_numeric(driver_laps["lap_time_s"], errors="coerce")
        driver_laps = driver_laps.dropna(subset=["lap"]).sort_values("lap")

        tire_values = pd.to_numeric(driver_laps["tire_life"], errors="coerce")
        max_tire_life = max(1.0, float(tire_values.max())) if tire_values.notna().any() else 1.0

        snapshots = []
        cumulative = 0.0

        for _, lap in driver_laps.iterrows():
            lap_no = _safe_int(lap["lap"], 0)
            lap_time = lap["lap_time_s"]
            if lap_no <= 0 or not np.isfinite(lap_time) or lap_time <= 0:
                continue

            cumulative += float(lap_time)
            tire_life = pd.to_numeric(lap["tire_life"], errors="coerce")
            if not np.isfinite(tire_life):
                tire_life = float(lap_no)

            pit_value = str(lap["pit_stop"]).strip().lower()
            pit_stop = pit_value in {"true", "1", "yes", "y"}
            if pit_stop:
                pit_events.append((lap_no, driver))

            snapshots.append(
                LapSnapshot(
                    lap=lap_no,
                    lap_time_s=float(lap_time),
                    cumulative_time_s=float(cumulative),
                    position=_safe_int(lap["position"], 20),
                    tire_compound=_normalize_compound(lap["compound"]),
                    tire_wear=float(np.clip(float(tire_life) / max_tire_life, 0, 1)),
                    pit_stop=pit_stop,
                    weather_temp_c=weather_temp,
                    rainfall_mm=weather_rain,
                    safety_car_active=False,
                    speed_kmh=float(track_profile.length_km) * 3600.0 / float(lap_time),
                )
            )

        if not snapshots:
            continue

        lap_records[driver] = snapshots
        completed = _safe_int(row["laps_completed"], snapshots[-1].lap)
        finish = _safe_int(row["finish_position"], 99)

        standings_rows.append({
            "position": finish,
            "driver": driver,
            "team": str(row["team"]),
            "total_time_s": snapshots[-1].cumulative_time_s,
            "gap_to_leader_s": 0.0,
            "pit_stops": _safe_int(row["pit_stop_count"], 0),
            "best_lap_s": min(s.lap_time_s for s in snapshots),
            "completed_laps": completed,
            "status": "UNKNOWN",
        })

    if not standings_rows:
        return None

    standings = pd.DataFrame(standings_rows).sort_values(
        ["position", "total_time_s", "driver"]
    ).reset_index(drop=True)

    leader_time = float(standings.iloc[0]["total_time_s"])
    leader_laps = int(standings["completed_laps"].max())
    standings["gap_to_leader_s"] = [
        0.0 if int(r.position) == 1 else
        (float(r.total_time_s) - leader_time if int(r.completed_laps) >= leader_laps else np.nan)
        for r in standings.itertuples()
    ]

    winner_probs = _build_winner_probs_from_standings(standings)
    total_laps = max(s.lap for records in lap_records.values() for s in records)
    replay_events = [
        f"Lap {lap_no}: {driver} pit stop"
        for lap_no, driver in sorted(pit_events)
    ]

    result = RaceSimulationResult(
        track_name=event,
        total_laps=int(total_laps),
        standings=standings[
            ["position", "driver", "team", "total_time_s", "gap_to_leader_s",
             "pit_stops", "best_lap_s", "completed_laps", "status"]
        ],
        lap_records=lap_records,
        events=replay_events,
        winner_probabilities=winner_probs,
    )

    return result, RealRaceInfo(season=season, event_name=event)


def _build_from_fastf1(
    season: int,
    track_name: str,
    track_profile: TrackProfile,
) -> tuple[RaceSimulationResult, RealRaceInfo]:
    """Load real race results and lap history from FastF1."""
    if fastf1 is None:
        raise RuntimeError("FastF1 is not installed; cannot build real race replay.")

    fastf1.Cache.enable_cache(str(CACHE_DIR))
    resolved = _resolve_event(season=season, track_name=track_name)
    session = fastf1.get_session(resolved.season, resolved.event_name, "R")
    session.load(laps=True, telemetry=False, weather=True, messages=False)

    if session.results is None or session.results.empty:
        raise RuntimeError("FastF1 race results are unavailable for selected event.")
    if session.laps is None or session.laps.empty:
        raise RuntimeError("FastF1 lap data is unavailable for selected event.")

    results_df = session.results.copy()
    laps_df = session.laps.copy()
    weather_temp, weather_rain = _weather_snapshot(session)

    standings_rows: list[dict] = []
    lap_records: dict[str, list[LapSnapshot]] = {}
    pit_events: list[tuple[int, str]] = []

    laps_driver_col = "Driver" if "Driver" in laps_df.columns else "DriverNumber"

    for _, row in results_df.iterrows():
        driver = str(row.get("Abbreviation", row.get("DriverNumber", "UNK")))
        team = str(row.get("TeamName", row.get("Team", "Unknown")))
        grid_pos = _safe_int(row.get("GridPosition"), default=20)
        finish_pos = _safe_int(row.get("Position"), default=99)

        if laps_driver_col == "Driver":
            driver_laps = laps_df[laps_df["Driver"] == driver].copy()
        else:
            driver_laps = laps_df[laps_df["DriverNumber"] == row.get("DriverNumber")].copy()
        driver_laps = driver_laps.sort_values("LapNumber")

        snapshots: list[LapSnapshot] = []
        cumulative = 0.0
        fallback_lap = _median_lap_time(driver_laps)
        max_tire_life = max(1.0, float(pd.to_numeric(driver_laps.get("TyreLife"), errors="coerce").max(skipna=True) or 1.0))

        for _, lap_row in driver_laps.iterrows():
            lap_no = _safe_int(lap_row.get("LapNumber"), default=0)
            if lap_no <= 0:
                continue

            lap_time = _safe_seconds(lap_row.get("LapTime"))
            if not np.isfinite(lap_time) or lap_time <= 0.0:
                lap_time = fallback_lap
            cumulative += float(lap_time)

            tire_life = pd.to_numeric(lap_row.get("TyreLife"), errors="coerce")
            if not np.isfinite(tire_life):
                tire_life = float(lap_no)
            tire_wear = float(np.clip(tire_life / max_tire_life, 0.0, 1.0))

            pit_stop = bool(pd.notna(lap_row.get("PitInTime")) or pd.notna(lap_row.get("PitOutTime")))
            if pit_stop:
                pit_events.append((lap_no, f"{driver} pit stop"))

            speed_kmh = float(track_profile.length_km / (lap_time / 3600.0)) if lap_time > 0 else 0.0
            snapshots.append(
                LapSnapshot(
                    lap=lap_no,
                    lap_time_s=float(lap_time),
                    cumulative_time_s=float(cumulative),
                    position=_safe_int(lap_row.get("Position"), default=20),
                    tire_compound=_normalize_compound(lap_row.get("Compound")),
                    tire_wear=tire_wear,
                    pit_stop=pit_stop,
                    weather_temp_c=float(weather_temp),
                    rainfall_mm=float(weather_rain),
                    safety_car_active=False,
                    speed_kmh=speed_kmh,
                )
            )

        if snapshots:
            lap_records[driver] = snapshots
            total_time = float(snapshots[-1].cumulative_time_s)
            best_lap = float(min(snap.lap_time_s for snap in snapshots))
            pit_count = int(sum(1 for snap in snapshots if snap.pit_stop))
            completed_laps = int(snapshots[-1].lap)
        else:
            total_time = float("inf")
            best_lap = float("nan")
            pit_count = 0
            completed_laps = 0

        standings_rows.append(
            {
                "position": finish_pos,
                "driver": driver,
                "team": team,
                "total_time_s": total_time,
                "gap_to_leader_s": 0.0,  # filled after sorting
                "pit_stops": pit_count,
                "best_lap_s": best_lap,
                "grid_position": grid_pos,
                "completed_laps": completed_laps,
                "status": str(row.get("Status", "") or "").strip() or "UNKNOWN",
            }
        )

    standings = pd.DataFrame(standings_rows)
    standings = standings.sort_values(["position", "total_time_s", "driver"]).reset_index(drop=True)
    standings["position"] = np.arange(1, len(standings) + 1)
    leader_time = float(standings["total_time_s"].iloc[0]) if len(standings) else 0.0
    leader_laps = int(standings["completed_laps"].max()) if len(standings) else 0
    gaps = []
    for _, row in standings.iterrows():
        if int(row["position"]) == 1:
            gaps.append(0.0)
            continue
        if int(row["completed_laps"]) < leader_laps:
            gaps.append(np.nan)
            continue
        total_time = float(row["total_time_s"])
        if np.isfinite(total_time) and total_time >= leader_time:
            gaps.append(total_time - leader_time)
        else:
            gaps.append(np.nan)
    standings["gap_to_leader_s"] = gaps

    total_laps = 0
    if lap_records:
        total_laps = int(max(snapshots[-1].lap for snapshots in lap_records.values()))
    total_laps = max(1, total_laps)

    winner_probs = _build_winner_probs_from_standings(standings)
    events = [f"Lap {lap}: {text}" for lap, text in sorted(pit_events, key=lambda row: row[0])]

    result = RaceSimulationResult(
        track_name=track_name,
        total_laps=total_laps,
        standings=standings[
            [
                "position",
                "driver",
                "team",
                "total_time_s",
                "gap_to_leader_s",
                "pit_stops",
                "best_lap_s",
                "completed_laps",
                "status",
            ]
        ],
        lap_records=lap_records,
        events=events,
        winner_probabilities=winner_probs,
    )
    return result, resolved


def _build_winner_probs_from_standings(standings: pd.DataFrame) -> pd.DataFrame:
    """Create a normalized probability table from final classification."""
    tmp = standings.copy()
    tmp["grid_position"] = tmp["position"]
    score = 1.0 / np.clip(tmp["position"].astype(float), 1.0, None)
    prob = score / score.sum()
    return pd.DataFrame(
        {
            "driver": tmp["driver"].astype(str),
            "team": tmp["team"].astype(str),
            "grid_position": tmp["grid_position"].astype(int),
            "win_probability": prob.astype(float),
        }
    )


def _resolve_event(season: int, track_name: str) -> RealRaceInfo:
    """Resolve a user track string to a FastF1 race event name."""
    try:
        schedule = fastf1.get_event_schedule(season, include_testing=False)
    except Exception as error:
        raise RuntimeError(f"Could not load FastF1 schedule for {season}: {error}") from error

    events = schedule["EventName"].dropna().astype(str).tolist()
    best = _best_event_match(events, _aliases(track_name))
    if best is None:
        raise RuntimeError(f"Could not resolve track '{track_name}' in season {season}.")
    return RealRaceInfo(season=season, event_name=best)


def _best_event_match(events: Iterable[str], aliases: list[str]) -> str | None:
    """Find best event by token overlap."""
    best_name: str | None = None
    best_score = 0.0
    alias_norm = [_normalize_text(alias) for alias in aliases]
    for event in events:
        event_norm = _normalize_text(event)
        for alias in alias_norm:
            score = _similarity(alias, event_norm)
            if score > best_score:
                best_score = score
                best_name = event
    return best_name if best_score >= 0.45 else None


def _aliases(track_name: str) -> list[str]:
    """Generate alias candidates for event matching."""
    stripped = re.sub(r"\bGrand Prix\b", "", track_name, flags=re.IGNORECASE).strip()
    items = [track_name, stripped, track_name.replace("GP", "").strip()]
    words = stripped.split()
    if words:
        items.append(words[0])
    if len(words) >= 2:
        items.append(" ".join(words[:2]))
    return [value for value in dict.fromkeys(item for item in items if item)]


def _normalize_text(text: str) -> str:
    """Normalize text for comparison."""
    normalized = re.sub(r"grandprix", "", text.lower().replace(" ", ""))
    return re.sub(r"[^a-z0-9]+", "", normalized)


def _similarity(left: str, right: str) -> float:
    """Token overlap similarity with containment boost."""
    if left == right:
        return 1.0
    if left in right or right in left:
        return 0.9
    left_tokens = set(_tokenize(left))
    right_tokens = set(_tokenize(right))
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def _tokenize(text: str) -> list[str]:
    """Split normalized text to tokens."""
    return [token for token in re.split(r"[^a-z0-9]+", text.lower()) if token]


def _safe_int(value: object, default: int) -> int:
    """Safely parse int."""
    try:
        parsed = int(value)
        return parsed if parsed > 0 else default
    except Exception:
        return default


def _safe_seconds(value: object) -> float:
    """Convert timedelta-like value to seconds."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return float("nan")
    if hasattr(value, "total_seconds"):
        try:
            return float(value.total_seconds())
        except Exception:
            return float("nan")
    try:
        return float(pd.to_timedelta(value).total_seconds())
    except Exception:
        try:
            return float(value)
        except Exception:
            return float("nan")


def _median_lap_time(driver_laps: pd.DataFrame) -> float:
    """Fallback lap time when timing sample is missing."""
    if driver_laps.empty:
        return 95.0
    values = pd.to_timedelta(driver_laps.get("LapTime"), errors="coerce").dt.total_seconds()
    values = values[values.notna() & (values > 0.0)]
    if values.empty:
        return 95.0
    return float(values.median())


def _normalize_compound(value: object) -> str:
    """Normalize tire compound labels."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "UNKNOWN"
    text = str(value).strip().upper()
    aliases = {
        "C1": "HARD",
        "C2": "HARD",
        "C3": "MEDIUM",
        "C4": "SOFT",
        "C5": "SOFT",
        "C6": "SOFT",
        "INTER": "INTERMEDIATE",
    }
    return aliases.get(text, text)


def _weather_snapshot(session: object) -> tuple[float, float]:
    """Extract average weather from FastF1 session."""
    weather_data = getattr(session, "weather_data", None)
    if weather_data is None or len(weather_data) == 0:
        return 28.0, 0.0
    temp = float(weather_data.get("AirTemp", pd.Series([28.0])).dropna().mean())
    rain = float(weather_data.get("Rainfall", pd.Series([0.0])).dropna().mean())
    return temp, rain

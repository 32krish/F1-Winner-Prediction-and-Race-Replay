"""Real FastF1 telemetry loader for track geometry."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import logging
from pathlib import Path
import re
from typing import Iterable

import numpy as np

from utils.config import CACHE_DIR
from utils.logger import get_logger

try:
    import fastf1
except Exception:  # pragma: no cover - runtime dependency
    fastf1 = None


LOGGER = get_logger("f1_prediction.track_loader")
TRACK_CACHE_DIR = CACHE_DIR / "track_geometry"
TRACK_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Keep network/proxy failures concise.
for _name in ("fastf1", "fastf1.req", "requests_cache", "urllib3", "urllib3.connectionpool"):
    logging.getLogger(_name).setLevel(logging.ERROR)


@dataclass(frozen=True)
class TelemetryTrack:
    """Fastest-lap telemetry path for one circuit."""

    requested_track: str
    source_event: str
    source_season: int
    x: np.ndarray
    y: np.ndarray
    closed_xy: np.ndarray


@dataclass(frozen=True)
class TrackLayout:
    """Backward-compatible layout wrapper for legacy imports."""

    name: str
    centerline: list[tuple[float, float]]
    pit_lane: list[tuple[float, float]] | None
    pit_window: tuple[float, float]
    track_width_px: float
    kerb_width_px: float
    drs_zones: list[tuple[float, float]]


def load_track_telemetry(
    track_name: str,
    season: int,
    force_refresh: bool = False,
    smooth_alpha: float = 0.08,
) -> TelemetryTrack:
    """Load true track geometry from FastF1 telemetry (`lap.get_pos_data()`).

    Uses cached telemetry path when available; otherwise downloads and persists.
    """
    cache_path = TRACK_CACHE_DIR / f"{_slug(track_name)}_telemetry.npz"

    # Load committed telemetry before requiring FastF1.
    if cache_path.exists() and not force_refresh:
        try:
            return _load_cached_track(cache_path, requested_track=track_name)
        except Exception as error:
            LOGGER.warning(
                "Unable to load cached telemetry for %s: %s",
                track_name,
                error,
            )

    if fastf1 is None:
        raise RuntimeError(
            f"No valid cached telemetry found for '{track_name}', "
            "and FastF1 is unavailable."
        )

    fastf1.Cache.enable_cache(str(CACHE_DIR))
    resolved_season, resolved_event = _resolve_event(track_name, season)

    session = fastf1.get_session(resolved_season, resolved_event, "R")
    try:
        session.load(laps=True, telemetry=True, weather=False, messages=False)
    except Exception as error:
        raise RuntimeError(
            "Unable to load FastF1 race telemetry. Please check internet/proxy "
            "and run once to populate cache."
        ) from error

    fastest_lap = session.laps.pick_fastest()
    if fastest_lap is None:
        raise RuntimeError(f"No fastest lap found for {resolved_event} ({resolved_season}).")

    try:
        pos_data = fastest_lap.get_pos_data()
    except Exception as error:
        raise RuntimeError(
            "FastF1 position telemetry is unavailable. Ensure `car_data` can be cached."
        ) from error

    if pos_data is None or pos_data.empty or "X" not in pos_data.columns or "Y" not in pos_data.columns:
        raise RuntimeError("Position telemetry is empty for selected event.")

    raw_xy = pos_data[["X", "Y"]].dropna().to_numpy(dtype=np.float64)
    if raw_xy.shape[0] < 150:
        raise RuntimeError(f"Insufficient telemetry points ({raw_xy.shape[0]}).")

    cleaned_xy = _remove_duplicate_points(raw_xy, min_distance=0.30)
    smoothed_xy = _light_smooth(cleaned_xy, alpha=float(np.clip(smooth_alpha, 0.0, 0.2)))
    closed_xy = _ensure_closed(smoothed_xy)

    track = TelemetryTrack(
        requested_track=track_name,
        source_event=resolved_event,
        source_season=int(resolved_season),
        x=closed_xy[:, 0].copy(),
        y=closed_xy[:, 1].copy(),
        closed_xy=closed_xy,
    )
    _save_cached_track(cache_path, track)
    LOGGER.info("Loaded telemetry track: %s (%s), points=%s", resolved_event, resolved_season, len(closed_xy))
    return track


def load_track_layout(track_name: str, season: int | None = None) -> TrackLayout:
    """Compatibility API for older replay modules."""
    selected_season = int(season or datetime.now().year)
    telemetry = load_track_telemetry(track_name=track_name, season=selected_season)
    points = telemetry.closed_xy
    return TrackLayout(
        name=track_name,
        centerline=[(float(x), float(y)) for x, y in points],
        pit_lane=None,
        pit_window=(0.84, 0.97),
        track_width_px=54.0,
        kerb_width_px=8.0,
        drs_zones=[(0.08, 0.20), (0.56, 0.68)],
    )


def _resolve_event(track_name: str, target_season: int) -> tuple[int, str]:
    """Resolve a user track string to a race event name in FastF1 schedule."""
    current_year = datetime.now().year
    start_year = min(target_season, current_year)
    min_year = max(2018, start_year - 5)
    aliases = _aliases(track_name)

    for year in range(start_year, min_year - 1, -1):
        try:
            schedule = fastf1.get_event_schedule(year, include_testing=False)
        except Exception:
            continue
        event = _best_event_match(schedule["EventName"].dropna().astype(str), aliases)
        if event is not None:
            return year, event

    raise RuntimeError(f"Could not resolve '{track_name}' to a FastF1 event.")


def _best_event_match(events: Iterable[str], aliases: list[str]) -> str | None:
    """Find best token overlap match for event name."""
    best_name: str | None = None
    best_score = 0.0
    normalized_aliases = [_normalize_text(alias) for alias in aliases]

    for event in events:
        event_norm = _normalize_text(event)
        for alias_norm in normalized_aliases:
            score = _similarity(alias_norm, event_norm)
            if score > best_score:
                best_score = score
                best_name = event
    return best_name if best_score >= 0.45 else None


def _aliases(track_name: str) -> list[str]:
    """Generate alias candidates for fuzzy matching."""
    stripped = re.sub(r"\bGrand Prix\b", "", track_name, flags=re.IGNORECASE).strip()
    items = [track_name, stripped, track_name.replace("GP", "").strip()]
    words = stripped.split()
    if words:
        items.append(words[0])
    if len(words) >= 2:
        items.append(" ".join(words[:2]))
    return [entry for entry in dict.fromkeys(value for value in items if value)]


def _similarity(left: str, right: str) -> float:
    """Token-overlap similarity with containment boost."""
    if left == right:
        return 1.0
    if left in right or right in left:
        return 0.9
    left_tokens = set(_tokenize(left))
    right_tokens = set(_tokenize(right))
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def _remove_duplicate_points(points: np.ndarray, min_distance: float) -> np.ndarray:
    """Drop consecutive points with tiny movement."""
    if len(points) < 2:
        return points.copy()
    keep = [0]
    for idx in range(1, len(points)):
        if np.linalg.norm(points[idx] - points[keep[-1]]) >= min_distance:
            keep.append(idx)
    return points[np.array(keep, dtype=np.int32)]


def _light_smooth(points: np.ndarray, alpha: float) -> np.ndarray:
    """Apply very light smoothing to reduce telemetry jitter.

    This keeps corner shape sharp and does not heavily deform geometry.
    """
    if alpha <= 1e-6 or len(points) < 5:
        return points.copy()
    smoothed = points.copy()
    for idx in range(1, len(points) - 1):
        neighborhood = 0.5 * (points[idx - 1] + points[idx + 1])
        smoothed[idx] = (1.0 - alpha) * points[idx] + alpha * neighborhood
    return smoothed


def _ensure_closed(points: np.ndarray) -> np.ndarray:
    """Ensure path is closed by repeating first point at end."""
    if len(points) == 0:
        return points.copy()
    if np.linalg.norm(points[0] - points[-1]) < 1e-6:
        return points.copy()
    return np.vstack([points, points[0]])


def _save_cached_track(path: Path, track: TelemetryTrack) -> None:
    """Persist telemetry path for offline reuse."""
    np.savez_compressed(
        path,
        requested_track=np.array(track.requested_track),
        source_event=np.array(track.source_event),
        source_season=np.array(track.source_season, dtype=np.int32),
        x=track.x.astype(np.float64),
        y=track.y.astype(np.float64),
    )


def _load_cached_track(path: Path, requested_track: str) -> TelemetryTrack:
    """Load and validate a locally cached telemetry path."""
    with np.load(path, allow_pickle=False) as data:
        x = np.asarray(data["x"], dtype=np.float64).copy()
        y = np.asarray(data["y"], dtype=np.float64).copy()
        source_event = str(data["source_event"].item())
        source_season = int(data["source_season"].item())

    if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape:
        raise ValueError("Cached telemetry coordinates have invalid dimensions.")

    if len(x) < 3 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Cached telemetry coordinates are invalid.")

    closed_xy = _ensure_closed(np.column_stack([x, y]))

    return TelemetryTrack(
        requested_track=requested_track,
        source_event=source_event,
        source_season=source_season,
        x=closed_xy[:, 0].copy(),
        y=closed_xy[:, 1].copy(),
        closed_xy=closed_xy,
    )


def _normalize_text(text: str) -> str:
    """Normalize text for matching."""
    normalized = re.sub(r"grandprix", "", text.lower().replace(" ", ""))
    return re.sub(r"[^a-z0-9]+", "", normalized)


def _tokenize(text: str) -> list[str]:
    """Split into alphanumeric tokens."""
    return [token for token in re.split(r"[^a-z0-9]+", text.lower()) if token]


def _slug(text: str) -> str:
    """Create filesystem-safe slug."""
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug or "track"

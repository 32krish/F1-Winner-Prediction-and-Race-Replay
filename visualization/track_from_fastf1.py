"""Load real F1 track geometry from FastF1 telemetry."""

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


LOGGER = get_logger("f1_prediction.track_from_fastf1")
TRACK_CACHE_DIR = CACHE_DIR / "track_geometry"
TRACK_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Reduce noisy upstream request traceback logs when offline.
for _logger_name in ("fastf1", "fastf1.req", "requests_cache", "urllib3", "urllib3.connectionpool"):
    logging.getLogger(_logger_name).setLevel(logging.ERROR)


@dataclass(frozen=True)
class FastF1TrackLayout:
    """Normalized track geometry extracted from real telemetry."""

    requested_track: str
    source_event: str
    source_season: int
    centerline: np.ndarray
    pit_window: tuple[float, float]
    drs_zones: list[tuple[float, float]]


def load_track_layout_from_fastf1(
    track_name: str,
    target_season: int,
    drs_zone_count: int = 2,
    cache_dir: Path | str = TRACK_CACHE_DIR,
    force_refresh: bool = False,
) -> FastF1TrackLayout:
    """Load telemetry-derived track layout, with local caching for speed."""
    if fastf1 is None:
        raise RuntimeError(
            "FastF1 is required for real-track rendering. Install dependencies and retry."
        )

    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_path = cache_root / f"{_slug(track_name)}.npz"

    if cache_path.exists() and not force_refresh:
        try:
            return _load_cached_layout(cache_path, requested_track=track_name)
        except Exception as error:
            LOGGER.warning("Track cache read failed (%s). Rebuilding.", error)

    fastf1.Cache.enable_cache(str(CACHE_DIR))
    season, event_name = _resolve_event_for_track(track_name, target_season=target_season)
    raw_points = _fetch_fastest_lap_xy(season=season, event_name=event_name)
    centerline = _prepare_centerline(raw_points)
    pit_window = _infer_pit_window(centerline)
    drs_zones = _infer_drs_zones(centerline, count=max(1, int(drs_zone_count)))

    layout = FastF1TrackLayout(
        requested_track=track_name,
        source_event=event_name,
        source_season=season,
        centerline=centerline,
        pit_window=pit_window,
        drs_zones=drs_zones,
    )
    _save_cached_layout(cache_path, layout)
    return layout


def _resolve_event_for_track(track_name: str, target_season: int) -> tuple[int, str]:
    """Resolve a track name to a concrete season/event available in FastF1."""
    current_year = datetime.now().year
    start_year = min(target_season, current_year)
    lower_bound = max(2018, start_year - 5)
    candidate_years = list(range(start_year, lower_bound - 1, -1))
    aliases = _event_aliases(track_name)

    for season in candidate_years:
        try:
            schedule = fastf1.get_event_schedule(season, include_testing=False)
        except Exception as error:
            LOGGER.debug("Schedule fetch failed for %s: %s", season, error)
            continue

        event_name = _match_event_name(schedule["EventName"].dropna().astype(str), aliases)
        if event_name is None:
            continue
        LOGGER.info("Resolved track '%s' to %s (%s).", track_name, event_name, season)
        return season, event_name

    raise RuntimeError(
        f"Unable to resolve FastF1 event for '{track_name}' between {lower_bound}-{start_year}."
    )


def _match_event_name(events: Iterable[str], aliases: list[str]) -> str | None:
    """Find the best matching event name from schedule entries."""
    normalized_aliases = [_normalize_name(alias) for alias in aliases]
    best_score = 0.0
    best_event: str | None = None

    for event in events:
        event_norm = _normalize_name(event)
        for alias_norm in normalized_aliases:
            score = _name_similarity(alias_norm, event_norm)
            if score > best_score:
                best_score = score
                best_event = event

    return best_event if best_score >= 0.45 else None


def _name_similarity(left: str, right: str) -> float:
    """Simple normalized token-overlap + containment score."""
    if left == right:
        return 1.0
    if left in right or right in left:
        return 0.90

    left_tokens = set(_tokenize(left))
    right_tokens = set(_tokenize(right))
    if not left_tokens or not right_tokens:
        return 0.0
    overlap = len(left_tokens & right_tokens)
    union = len(left_tokens | right_tokens)
    return overlap / max(1, union)


def _event_aliases(track_name: str) -> list[str]:
    """Generate alias candidates for schedule matching."""
    aliases = [track_name]
    aliases.append(re.sub(r"\bGrand Prix\b", "", track_name, flags=re.IGNORECASE).strip())
    aliases.append(track_name.replace("GP", "").strip())
    pieces = re.split(r"\s+", aliases[1] if len(aliases) > 1 else track_name)
    if pieces:
        aliases.append(pieces[0])
    if len(pieces) >= 2:
        aliases.append(" ".join(pieces[:2]))
    unique = [alias for alias in dict.fromkeys(a for a in aliases if a)]
    return unique


def _fetch_fastest_lap_xy(season: int, event_name: str) -> np.ndarray:
    """Download (or load cached) XY telemetry from the fastest race lap."""
    session = fastf1.get_session(season, event_name, "R")
    session.load(laps=True, telemetry=False, weather=False, messages=False)

    fastest = session.laps.pick_fastest()
    if fastest is None:
        raise RuntimeError(f"No fastest lap available for {season} {event_name}.")

    try:
        pos_data = fastest.get_pos_data()
    except Exception:
        # Retry with full telemetry loading if position data wasn't cached yet.
        try:
            session.load(laps=True, telemetry=True, weather=False, messages=False)
            fastest = session.laps.pick_fastest()
            pos_data = fastest.get_pos_data()
        except Exception as error:
            raise RuntimeError(
                "FastF1 position telemetry is unavailable for this session. "
                "This replay requires internet access once (or existing cached `car_data`) "
                "to build real track geometry."
            ) from error

    if pos_data is None or pos_data.empty or "X" not in pos_data.columns or "Y" not in pos_data.columns:
        raise RuntimeError(f"Position telemetry missing for {season} {event_name}.")

    xy = pos_data[["X", "Y"]].dropna().to_numpy(dtype=np.float64)
    if xy.shape[0] < 200:
        raise RuntimeError(
            f"Insufficient telemetry points for {season} {event_name} (points={xy.shape[0]})."
        )
    return xy


def _prepare_centerline(raw_xy: np.ndarray) -> np.ndarray:
    """Denoise, resample, smooth, and normalize telemetry coordinates."""
    cleaned = _drop_redundant_points(raw_xy, min_step=0.35)
    cleaned = _drop_spikes(cleaned)
    if np.linalg.norm(cleaned[0] - cleaned[-1]) > 5.0:
        cleaned = np.vstack([cleaned, cleaned[0]])

    resampled = _resample_closed(cleaned, count=1700)
    smoothed = _circular_smooth(resampled, passes=9)
    normalized = _normalize_preserve_aspect(smoothed)
    return normalized


def _drop_redundant_points(points: np.ndarray, min_step: float) -> np.ndarray:
    """Drop near-identical consecutive points."""
    if len(points) < 2:
        return points
    deltas = np.linalg.norm(np.diff(points, axis=0), axis=1)
    keep = np.concatenate(([True], deltas >= min_step))
    return points[keep]


def _drop_spikes(points: np.ndarray) -> np.ndarray:
    """Remove occasional telemetry spikes caused by jitter."""
    if len(points) < 8:
        return points
    segment = np.linalg.norm(np.diff(points, axis=0), axis=1)
    median = float(np.median(segment))
    if median <= 0.0:
        return points
    keep = np.ones(len(points), dtype=bool)
    spike_threshold = median * 7.5
    for idx in range(1, len(points) - 1):
        jump_prev = np.linalg.norm(points[idx] - points[idx - 1])
        jump_next = np.linalg.norm(points[idx + 1] - points[idx])
        if jump_prev > spike_threshold and jump_next > spike_threshold:
            keep[idx] = False
    return points[keep]


def _resample_closed(points: np.ndarray, count: int) -> np.ndarray:
    """Resample a closed polyline to uniform arc-length spacing."""
    if points.shape[0] < 3:
        return points.copy()
    if np.linalg.norm(points[0] - points[-1]) > 1e-6:
        points = np.vstack([points, points[0]])

    segment = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(segment)))
    total = float(cumulative[-1])
    if total <= 1e-9:
        return points.copy()

    targets = np.linspace(0.0, total, count, endpoint=False)
    x = np.interp(targets, cumulative, points[:, 0])
    y = np.interp(targets, cumulative, points[:, 1])
    out = np.column_stack([x, y])
    return np.vstack([out, out[0]])


def _circular_smooth(points: np.ndarray, passes: int) -> np.ndarray:
    """Apply circular kernel smoothing without distorting closure."""
    if points.shape[0] < 8:
        return points.copy()
    working = points[:-1].copy()
    kernel = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float64)
    kernel = kernel / kernel.sum()
    pad = len(kernel) // 2

    for _ in range(max(1, passes)):
        extended = np.vstack([working[-pad:], working, working[:pad]])
        smooth_x = np.convolve(extended[:, 0], kernel, mode="valid")
        smooth_y = np.convolve(extended[:, 1], kernel, mode="valid")
        working = np.column_stack([smooth_x, smooth_y])

    return np.vstack([working, working[0]])


def _normalize_preserve_aspect(points: np.ndarray) -> np.ndarray:
    """Normalize points to [0,1] while preserving aspect ratio."""
    minimum = points.min(axis=0)
    maximum = points.max(axis=0)
    center = (minimum + maximum) * 0.5
    span = float(max(maximum[0] - minimum[0], maximum[1] - minimum[1], 1e-6))
    normalized = (points - center) / span + 0.5
    return np.clip(normalized, 0.0, 1.0)


def _infer_pit_window(centerline: np.ndarray) -> tuple[float, float]:
    """Infer a plausible pit-lane window near start/finish from straight segments."""
    curvature = np.abs(_signed_curvature(centerline[:-1]))
    threshold = float(np.quantile(curvature, 0.35))
    flat = curvature <= threshold
    n = len(flat)
    if n == 0:
        return 0.84, 0.97

    forward = 0
    while forward < n and flat[forward]:
        forward += 1
    backward = n - 1
    while backward >= 0 and flat[backward]:
        backward -= 1

    window_len = (forward + (n - 1 - backward)) / max(1, n)
    if window_len >= 0.08:
        start = ((backward + 1) / n) % 1.0
        end = (forward / n) % 1.0
        return float(start), float(end)
    return 0.84, 0.97


def _infer_drs_zones(centerline: np.ndarray, count: int) -> list[tuple[float, float]]:
    """Infer DRS-like zones from the longest low-curvature sections."""
    curvature = np.abs(_signed_curvature(centerline[:-1]))
    threshold = float(np.quantile(curvature, 0.40))
    straight_mask = curvature <= threshold
    segments = _closed_true_segments(straight_mask)

    ranked = sorted(segments, key=lambda segment: segment[2], reverse=True)
    zones: list[tuple[float, float]] = []
    for start_idx, end_idx, length in ranked:
        if len(zones) >= count:
            break
        if length < len(straight_mask) * 0.035:
            continue
        n = max(1, len(straight_mask))
        start_f = (start_idx / n) % 1.0
        end_f = (end_idx / n) % 1.0
        zones.append((float(start_f), float(end_f)))

    if zones:
        return zones[:count]

    fallback: list[tuple[float, float]] = []
    for idx in range(count):
        start = (idx + 1) / (count + 2)
        fallback.append((float(start), float((start + 0.09) % 1.0)))
    return fallback


def _closed_true_segments(mask: np.ndarray) -> list[tuple[int, int, int]]:
    """Find contiguous true-segments on a circular boolean mask."""
    n = len(mask)
    if n == 0:
        return []
    if np.all(mask):
        return [(0, n, n)]

    visited = np.zeros(n, dtype=bool)
    segments: list[tuple[int, int, int]] = []
    for idx in range(n):
        if visited[idx] or not mask[idx]:
            continue
        start = idx
        cursor = idx
        length = 0
        while mask[cursor % n] and not visited[cursor % n]:
            visited[cursor % n] = True
            cursor += 1
            length += 1
            if length > n:
                break
        end = cursor % n
        segments.append((start, end, length))
    return segments


def _signed_curvature(points: np.ndarray) -> np.ndarray:
    """Estimate signed curvature from neighboring vectors."""
    n = len(points)
    curvature = np.zeros(n, dtype=np.float64)
    if n < 3:
        return curvature
    for idx in range(n):
        p_prev = points[(idx - 1) % n]
        p_curr = points[idx]
        p_next = points[(idx + 1) % n]
        v1 = p_curr - p_prev
        v2 = p_next - p_curr
        l1 = np.linalg.norm(v1)
        l2 = np.linalg.norm(v2)
        if l1 < 1e-9 or l2 < 1e-9:
            continue
        v1 = v1 / l1
        v2 = v2 / l2
        cross = v1[0] * v2[1] - v1[1] * v2[0]
        dot = float(np.clip(np.dot(v1, v2), -1.0, 1.0))
        curvature[idx] = cross * np.arccos(dot)
    return curvature


def _save_cached_layout(path: Path, layout: FastF1TrackLayout) -> None:
    """Persist track layout to a local compressed cache."""
    drs = np.array(layout.drs_zones, dtype=np.float64).reshape(-1, 2)
    pit = np.array(layout.pit_window, dtype=np.float64)
    np.savez_compressed(
        path,
        requested_track=np.array(layout.requested_track),
        source_event=np.array(layout.source_event),
        source_season=np.array(layout.source_season, dtype=np.int32),
        centerline=layout.centerline.astype(np.float64),
        pit_window=pit,
        drs_zones=drs,
    )


def _load_cached_layout(path: Path, requested_track: str) -> FastF1TrackLayout:
    """Read track layout from cache."""
    data = np.load(path, allow_pickle=False)
    drs = data["drs_zones"].astype(np.float64).reshape(-1, 2)
    zones = [(float(row[0]), float(row[1])) for row in drs]
    pit_window_raw = data["pit_window"].astype(np.float64).tolist()
    pit_window = (float(pit_window_raw[0]), float(pit_window_raw[1]))
    return FastF1TrackLayout(
        requested_track=requested_track,
        source_event=str(data["source_event"].item()),
        source_season=int(data["source_season"].item()),
        centerline=data["centerline"].astype(np.float64),
        pit_window=pit_window,
        drs_zones=zones,
    )


def _normalize_name(text: str) -> str:
    """Normalize event names for fuzzy matching."""
    clean = re.sub(r"grandprix", "", text.lower().replace(" ", ""))
    clean = re.sub(r"[^a-z0-9]+", "", clean)
    return clean


def _tokenize(text: str) -> list[str]:
    """Tokenize normalized names into rough words."""
    return [token for token in re.split(r"[^a-z0-9]+", text.lower()) if token]


def _slug(text: str) -> str:
    """Slugify text for cache filenames."""
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug or "track"

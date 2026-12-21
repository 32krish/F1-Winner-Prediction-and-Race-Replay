"""Track builder: scaling, boundaries, width profile, and racing-line sampling."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass
class BuiltTrack:
    """Screen-space track geometry ready for rendering and sampling."""

    centerline: np.ndarray
    racing_line: np.ndarray
    inner_boundary: np.ndarray
    outer_boundary: np.ndarray
    normals: np.ndarray
    tangents: np.ndarray
    curvature: np.ndarray
    width_profile: np.ndarray
    cumulative_distance: np.ndarray
    total_distance: float

    def sample(self, fraction: float) -> tuple[float, float, float, float, float]:
        """Sample position/heading/curvature/width by lap fraction [0,1)."""
        if len(self.centerline) < 2 or self.total_distance <= 1e-9:
            return 0.0, 0.0, 0.0, 0.0, 0.0

        fraction = float(fraction % 1.0)
        target = fraction * self.total_distance
        idx = int(np.searchsorted(self.cumulative_distance, target, side="right"))
        idx = max(1, min(idx, len(self.centerline) - 1))

        left_d = self.cumulative_distance[idx - 1]
        right_d = self.cumulative_distance[idx]
        alpha = (target - left_d) / max(1e-9, right_d - left_d)

        p0 = self.centerline[idx - 1]
        p1 = self.centerline[idx]
        point = p0 + alpha * (p1 - p0)
        tangent = self.tangents[idx]
        angle = math.atan2(tangent[1], tangent[0])
        curvature = float(self.curvature[idx])
        width = float(self.width_profile[idx])
        return float(point[0]), float(point[1]), float(angle), curvature, width


def build_track(
    raw_xy: np.ndarray,
    viewport: tuple[float, float, float, float],
    base_width_px: float = 52.0,
    width_variation: float = 0.14,
    padding_ratio: float = 0.06,
) -> BuiltTrack:
    """Build track boundaries from telemetry with realistic proportions."""
    closed_xy = _ensure_closed(raw_xy)
    centerline = _resample_uniform(closed_xy, target_points=820)
    centerline = _scale_to_viewport(centerline, viewport=viewport, padding_ratio=padding_ratio)

    tangents = _compute_tangents(centerline)
    normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])
    curvature = _compute_curvature(centerline)

    width_profile = _variable_width_profile(
        curvature=curvature,
        base_width_px=float(base_width_px),
        variation=float(np.clip(width_variation, 0.0, 0.35)),
    )
    half_width = width_profile * 0.5
    inner = centerline - normals * half_width[:, None]
    outer = centerline + normals * half_width[:, None]

    segment_length = np.linalg.norm(np.diff(centerline, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(segment_length)))
    total_distance = float(cumulative[-1])

    return BuiltTrack(
        centerline=centerline,
        racing_line=centerline.copy(),
        inner_boundary=inner,
        outer_boundary=outer,
        normals=normals,
        tangents=tangents,
        curvature=curvature,
        width_profile=width_profile,
        cumulative_distance=cumulative,
        total_distance=total_distance,
    )


def _ensure_closed(points: np.ndarray) -> np.ndarray:
    """Ensure polyline is closed."""
    if len(points) == 0:
        return points.copy()
    if np.linalg.norm(points[0] - points[-1]) < 1e-6:
        return points.copy()
    return np.vstack([points, points[0]])


def _resample_uniform(points: np.ndarray, target_points: int) -> np.ndarray:
    """Resample closed polyline by arc length without extra smoothing."""
    if len(points) < 3:
        return points.copy()
    segment = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(segment)))
    total = float(cumulative[-1])
    if total <= 1e-9:
        return points.copy()

    targets = np.linspace(0.0, total, max(220, int(target_points)), endpoint=False)
    x = np.interp(targets, cumulative, points[:, 0])
    y = np.interp(targets, cumulative, points[:, 1])
    resampled = np.column_stack([x, y])
    return np.vstack([resampled, resampled[0]])


def _scale_to_viewport(
    points: np.ndarray,
    viewport: tuple[float, float, float, float],
    padding_ratio: float,
) -> np.ndarray:
    """Scale/center track while preserving aspect ratio."""
    left, right, bottom, top = viewport
    min_xy = points.min(axis=0)
    max_xy = points.max(axis=0)
    center = 0.5 * (min_xy + max_xy)
    span = max_xy - min_xy

    view_w = float(right - left) * (1.0 - 2.0 * padding_ratio)
    view_h = float(top - bottom) * (1.0 - 2.0 * padding_ratio)
    scale = min(view_w / max(span[0], 1e-6), view_h / max(span[1], 1e-6))

    mapped = points - center
    mapped *= scale
    mapped[:, 0] += left + (right - left) * 0.5
    mapped[:, 1] += bottom + (top - bottom) * 0.5
    return mapped


def _compute_tangents(points: np.ndarray) -> np.ndarray:
    """Compute normalized tangent vector per point."""
    count = len(points)
    tangents = np.zeros((count, 2), dtype=np.float64)
    for idx in range(count):
        prev_point = points[(idx - 1) % count]
        next_point = points[(idx + 1) % count]
        direction = next_point - prev_point
        length = np.linalg.norm(direction)
        if length < 1e-9:
            tangents[idx] = np.array([1.0, 0.0], dtype=np.float64)
        else:
            tangents[idx] = direction / length
    return tangents


def _compute_curvature(points: np.ndarray) -> np.ndarray:
    """Compute signed curvature magnitude based on local angle change."""
    count = len(points)
    curvature = np.zeros(count, dtype=np.float64)
    if count < 3:
        return curvature

    for idx in range(count):
        a = points[(idx - 1) % count]
        b = points[idx]
        c = points[(idx + 1) % count]

        v1 = b - a
        v2 = c - b
        l1 = np.linalg.norm(v1)
        l2 = np.linalg.norm(v2)
        if l1 < 1e-9 or l2 < 1e-9:
            continue
        v1 /= l1
        v2 /= l2

        cross = v1[0] * v2[1] - v1[1] * v2[0]
        dot = float(np.clip(np.dot(v1, v2), -1.0, 1.0))
        curvature[idx] = cross * math.acos(dot)

    return curvature


def _variable_width_profile(curvature: np.ndarray, base_width_px: float, variation: float) -> np.ndarray:
    """Build a non-constant width profile influenced by curvature."""
    if len(curvature) == 0:
        return np.array([base_width_px], dtype=np.float64)

    abs_curv = np.abs(curvature)
    scale = max(1e-9, float(np.quantile(abs_curv, 0.95)))
    normalized = np.clip(abs_curv / scale, 0.0, 1.0)

    # Straights become slightly wider, tight corners slightly narrower.
    width_factor = 1.0 + variation * (0.5 - normalized)
    width = base_width_px * np.clip(width_factor, 0.82, 1.16)
    return width.astype(np.float64)

"""Telemetry-driven track rendering with filled asphalt and kerbs."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from visualization.track_from_fastf1 import FastF1TrackLayout

try:
    import arcade
except Exception:  # pragma: no cover - runtime dependency
    arcade = None


@dataclass
class PathSampler:
    """Closed/open polyline sampler for interpolation and heading lookup."""

    points: np.ndarray
    cumulative: np.ndarray
    cumulative_norm: np.ndarray
    total_length: float
    closed: bool

    def sample(self, fraction: float) -> tuple[float, float, float, int]:
        """Sample a point and heading at fractional path distance."""
        if len(self.points) < 2:
            return 0.0, 0.0, 0.0, 0

        if self.closed:
            fraction = float(fraction % 1.0)
        else:
            fraction = float(np.clip(fraction, 0.0, 1.0))

        target = fraction * self.total_length
        idx = int(np.searchsorted(self.cumulative, target, side="right"))
        idx = max(1, min(idx, len(self.points) - 1))

        left_len = self.cumulative[idx - 1]
        right_len = self.cumulative[idx]
        span = max(1e-9, right_len - left_len)
        alpha = (target - left_len) / span

        p0 = self.points[idx - 1]
        p1 = self.points[idx]
        x = float(p0[0] + alpha * (p1[0] - p0[0]))
        y = float(p0[1] + alpha * (p1[1] - p0[1]))
        angle = float(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
        return x, y, angle, idx


@dataclass
class TrackGeometry:
    """Renderable and simulation geometry generated from telemetry."""

    center_path: PathSampler
    pit_path: PathSampler | None
    pit_window: tuple[float, float]
    centerline: np.ndarray
    inner_boundary: np.ndarray
    outer_boundary: np.ndarray
    signed_curvature: np.ndarray
    kerb_mask: np.ndarray
    drs_segments: list[np.ndarray]
    lap_time_grid: np.ndarray
    lap_distance_grid: np.ndarray

    def distance_fraction_from_time(self, time_fraction: float) -> float:
        """Map lap-time fraction to traveled-distance fraction."""
        t = float(time_fraction % 1.0)
        return float(np.interp(t, self.lap_time_grid, self.lap_distance_grid))

    def sample_time_fraction(self, time_fraction: float) -> tuple[float, float, float, float]:
        """Sample centerline state from lap-time fraction."""
        distance_fraction = self.distance_fraction_from_time(time_fraction)
        x, y, angle, idx = self.center_path.sample(distance_fraction)
        idx = int(np.clip(idx, 0, len(self.signed_curvature) - 1))
        curvature = float(self.signed_curvature[idx])
        return x, y, angle, curvature


class TrackRenderer:
    """Build and render a realistic track surface from telemetry coordinates."""

    def __init__(
        self,
        viewport: tuple[float, float, float, float],
        track_width_px: float = 56.0,
        kerb_width_px: float = 8.5,
    ) -> None:
        self.left, self.right, self.bottom, self.top = viewport
        self.track_width_px = float(track_width_px)
        self.kerb_width_px = float(kerb_width_px)

    def build_geometry(
        self,
        layout: FastF1TrackLayout,
        resample_count: int = 640,
    ) -> TrackGeometry:
        """Generate boundaries, curvature, pit lane, and speed map."""
        mapped = self._map_to_viewport(layout.centerline)
        centerline = self._resample_closed(mapped, count=max(420, int(resample_count)))
        centerline = self._circular_smooth(centerline, passes=4)
        center_path = self._build_path_sampler(centerline, closed=True)

        normals = self._compute_normals(center_path.points)
        half_width = self.track_width_px * 0.5
        inner = center_path.points - normals * half_width
        outer = center_path.points + normals * half_width

        signed_curvature = self._signed_curvature(center_path.points[:-1])
        signed_curvature = np.append(signed_curvature, signed_curvature[0])
        kerb_threshold = float(np.quantile(np.abs(signed_curvature), 0.72))
        kerb_mask = np.abs(signed_curvature) >= kerb_threshold

        pit_path = self._build_pit_lane_path(
            center_path=center_path,
            normals=normals,
            pit_window=layout.pit_window,
        )

        drs_segments = [
            self._sample_fraction_segment(center_path, zone[0], zone[1], count=72)
            for zone in layout.drs_zones
        ]
        lap_time_grid, lap_distance_grid = self._build_speed_profile(center_path, signed_curvature)

        return TrackGeometry(
            center_path=center_path,
            pit_path=pit_path,
            pit_window=layout.pit_window,
            centerline=center_path.points,
            inner_boundary=inner,
            outer_boundary=outer,
            signed_curvature=signed_curvature,
            kerb_mask=kerb_mask,
            drs_segments=drs_segments,
            lap_time_grid=lap_time_grid,
            lap_distance_grid=lap_distance_grid,
        )

    def draw_track(
        self,
        geometry: TrackGeometry,
        transform: Callable[[tuple[float, float]], tuple[float, float]],
    ) -> None:
        """Draw asphalt, boundaries, kerbs, pit lane, DRS zones, and start line."""
        if arcade is None:
            return
        self._draw_asphalt(geometry, transform)
        self._draw_boundaries(geometry, transform)
        self._draw_kerbs(geometry, transform)
        self._draw_pit_lane(geometry, transform)
        self._draw_drs_zones(geometry, transform)
        self._draw_start_finish(geometry, transform)

    def _draw_asphalt(
        self,
        geometry: TrackGeometry,
        transform: Callable[[tuple[float, float]], tuple[float, float]],
    ) -> None:
        """Fill road surface using boundary quad strips."""
        asphalt = (48, 50, 55)
        shoulder = (32, 35, 41)
        n = len(geometry.inner_boundary)

        for idx in range(n - 1):
            outer_a = transform((float(geometry.outer_boundary[idx][0]), float(geometry.outer_boundary[idx][1])))
            outer_b = transform((float(geometry.outer_boundary[idx + 1][0]), float(geometry.outer_boundary[idx + 1][1])))
            inner_b = transform((float(geometry.inner_boundary[idx + 1][0]), float(geometry.inner_boundary[idx + 1][1])))
            inner_a = transform((float(geometry.inner_boundary[idx][0]), float(geometry.inner_boundary[idx][1])))
            arcade.draw_polygon_filled([outer_a, outer_b, inner_b, inner_a], asphalt)

        # Subtle wider shoulder tint to improve visual depth.
        mid = (geometry.inner_boundary + geometry.outer_boundary) * 0.5
        shoulder_outer = geometry.outer_boundary + (geometry.outer_boundary - mid) * 0.15
        shoulder_inner = geometry.inner_boundary + (geometry.inner_boundary - mid) * 0.15
        for idx in range(n - 1):
            outer_a = transform((float(shoulder_outer[idx][0]), float(shoulder_outer[idx][1])))
            outer_b = transform((float(shoulder_outer[idx + 1][0]), float(shoulder_outer[idx + 1][1])))
            base_b = transform((float(geometry.outer_boundary[idx + 1][0]), float(geometry.outer_boundary[idx + 1][1])))
            base_a = transform((float(geometry.outer_boundary[idx][0]), float(geometry.outer_boundary[idx][1])))
            arcade.draw_polygon_filled([outer_a, outer_b, base_b, base_a], shoulder)

            inner_a = transform((float(geometry.inner_boundary[idx][0]), float(geometry.inner_boundary[idx][1])))
            inner_b = transform((float(geometry.inner_boundary[idx + 1][0]), float(geometry.inner_boundary[idx + 1][1])))
            s_inner_b = transform((float(shoulder_inner[idx + 1][0]), float(shoulder_inner[idx + 1][1])))
            s_inner_a = transform((float(shoulder_inner[idx][0]), float(shoulder_inner[idx][1])))
            arcade.draw_polygon_filled([inner_a, inner_b, s_inner_b, s_inner_a], shoulder)

    def _draw_boundaries(
        self,
        geometry: TrackGeometry,
        transform: Callable[[tuple[float, float]], tuple[float, float]],
    ) -> None:
        """Draw white inner and outer boundary lines."""
        outer = [transform((float(x), float(y))) for x, y in geometry.outer_boundary]
        inner = [transform((float(x), float(y))) for x, y in geometry.inner_boundary]
        arcade.draw_line_strip(outer, (246, 246, 246), 2.5)
        arcade.draw_line_strip(inner, (246, 246, 246), 2.5)

    def _draw_kerbs(
        self,
        geometry: TrackGeometry,
        transform: Callable[[tuple[float, float]], tuple[float, float]],
    ) -> None:
        """Draw alternating red-white corner kerbs."""
        n = len(geometry.centerline)
        normals = self._compute_normals(geometry.centerline)
        red = (215, 42, 42)
        white = (235, 235, 235)
        kerb_width = self.kerb_width_px

        for idx in range(n - 1):
            if not geometry.kerb_mask[idx]:
                continue
            color = red if ((idx // 4) % 2 == 0) else white
            signed = geometry.signed_curvature[idx]
            boundary = geometry.inner_boundary if signed > 0 else geometry.outer_boundary
            normal = normals[idx]

            edge_a = boundary[idx]
            edge_b = boundary[idx + 1]
            if signed > 0:
                offset_a = edge_a - normal * kerb_width
                offset_b = edge_b - normal * kerb_width
            else:
                offset_a = edge_a + normal * kerb_width
                offset_b = edge_b + normal * kerb_width

            quad = [
                transform((float(edge_a[0]), float(edge_a[1]))),
                transform((float(edge_b[0]), float(edge_b[1]))),
                transform((float(offset_b[0]), float(offset_b[1]))),
                transform((float(offset_a[0]), float(offset_a[1]))),
            ]
            arcade.draw_polygon_filled(quad, color)

    def _draw_pit_lane(
        self,
        geometry: TrackGeometry,
        transform: Callable[[tuple[float, float]], tuple[float, float]],
    ) -> None:
        """Draw pit lane path as an offset lane."""
        if geometry.pit_path is None:
            return
        pit_points = [transform((float(x), float(y))) for x, y in geometry.pit_path.points]
        arcade.draw_line_strip(pit_points, (28, 30, 35), 17)
        arcade.draw_line_strip(pit_points, (182, 158, 92), 2.8)

    def _draw_drs_zones(
        self,
        geometry: TrackGeometry,
        transform: Callable[[tuple[float, float]], tuple[float, float]],
    ) -> None:
        """Draw highlighted DRS areas along straights."""
        for segment in geometry.drs_segments:
            points = [transform((float(x), float(y))) for x, y in segment]
            arcade.draw_line_strip(points, (98, 240, 255, 140), 4.2)

    def _draw_start_finish(
        self,
        geometry: TrackGeometry,
        transform: Callable[[tuple[float, float]], tuple[float, float]],
    ) -> None:
        """Draw start-finish marker."""
        x0, y0, angle, _ = geometry.center_path.sample(0.0)
        normal = np.array([-math.sin(angle), math.cos(angle)], dtype=np.float64)
        half = self.track_width_px * 0.52
        p_a = np.array([x0, y0], dtype=np.float64) + normal * half
        p_b = np.array([x0, y0], dtype=np.float64) - normal * half
        ta = transform((float(p_a[0]), float(p_a[1])))
        tb = transform((float(p_b[0]), float(p_b[1])))
        arcade.draw_line(ta[0], ta[1], tb[0], tb[1], (255, 255, 255), 4)

    def _map_to_viewport(self, normalized_points: np.ndarray) -> np.ndarray:
        """Scale normalized track points into viewport while preserving aspect."""
        points = normalized_points.astype(np.float64)
        min_xy = points.min(axis=0)
        max_xy = points.max(axis=0)
        center = (min_xy + max_xy) * 0.5
        span = max_xy - min_xy
        span_x = max(1e-6, float(span[0]))
        span_y = max(1e-6, float(span[1]))

        view_w = self.right - self.left
        view_h = self.top - self.bottom
        scale = min(view_w / span_x, view_h / span_y) * 0.91

        mapped = points - center
        mapped[:, 0] = mapped[:, 0] * scale + (self.left + view_w * 0.5)
        mapped[:, 1] = mapped[:, 1] * scale + (self.bottom + view_h * 0.5)
        if np.linalg.norm(mapped[0] - mapped[-1]) > 1e-6:
            mapped = np.vstack([mapped, mapped[0]])
        return mapped

    def _resample_closed(self, points: np.ndarray, count: int) -> np.ndarray:
        """Uniformly resample closed polyline by arc length."""
        if len(points) < 3:
            return points.copy()
        if np.linalg.norm(points[0] - points[-1]) > 1e-6:
            points = np.vstack([points, points[0]])
        segment = np.linalg.norm(np.diff(points, axis=0), axis=1)
        cumulative = np.concatenate(([0.0], np.cumsum(segment)))
        total = cumulative[-1]
        if total <= 1e-9:
            return points.copy()
        targets = np.linspace(0.0, total, count, endpoint=False)
        x = np.interp(targets, cumulative, points[:, 0])
        y = np.interp(targets, cumulative, points[:, 1])
        out = np.column_stack([x, y])
        return np.vstack([out, out[0]])

    def _circular_smooth(self, points: np.ndarray, passes: int) -> np.ndarray:
        """Apply periodic smoothing to remove jagged telemetry noise."""
        if len(points) < 8:
            return points.copy()
        working = points[:-1].copy()
        kernel = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float64)
        kernel /= kernel.sum()
        pad = len(kernel) // 2
        for _ in range(max(1, passes)):
            extended = np.vstack([working[-pad:], working, working[:pad]])
            sx = np.convolve(extended[:, 0], kernel, mode="valid")
            sy = np.convolve(extended[:, 1], kernel, mode="valid")
            working = np.column_stack([sx, sy])
        return np.vstack([working, working[0]])

    def _build_path_sampler(self, points: np.ndarray, closed: bool) -> PathSampler:
        """Create cumulative-length sampler for a path."""
        if len(points) < 2:
            return PathSampler(
                points=points,
                cumulative=np.array([0.0], dtype=np.float64),
                cumulative_norm=np.array([0.0], dtype=np.float64),
                total_length=0.0,
                closed=closed,
            )
        cumulative = [0.0]
        for idx in range(1, len(points)):
            cumulative.append(cumulative[-1] + float(np.linalg.norm(points[idx] - points[idx - 1])))
        cumulative_arr = np.array(cumulative, dtype=np.float64)
        total = float(cumulative_arr[-1])
        if total <= 1e-9:
            cumulative_norm = np.zeros_like(cumulative_arr)
        else:
            cumulative_norm = cumulative_arr / total
        return PathSampler(
            points=points,
            cumulative=cumulative_arr,
            cumulative_norm=cumulative_norm,
            total_length=total,
            closed=closed,
        )

    def _compute_normals(self, points: np.ndarray) -> np.ndarray:
        """Compute per-point unit normals from local tangent vectors."""
        n = len(points)
        normals = np.zeros((n, 2), dtype=np.float64)
        for idx in range(n):
            prev_point = points[(idx - 1) % n]
            next_point = points[(idx + 1) % n]
            tangent = next_point - prev_point
            length = np.linalg.norm(tangent)
            if length < 1e-9:
                tangent = np.array([1.0, 0.0], dtype=np.float64)
            else:
                tangent = tangent / length
            normals[idx] = np.array([-tangent[1], tangent[0]], dtype=np.float64)
        return normals

    def _signed_curvature(self, points: np.ndarray) -> np.ndarray:
        """Estimate signed curvature for each centerline point."""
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
            v1 /= l1
            v2 /= l2
            cross = v1[0] * v2[1] - v1[1] * v2[0]
            dot = float(np.clip(np.dot(v1, v2), -1.0, 1.0))
            curvature[idx] = cross * math.acos(dot)
        return curvature

    def _build_pit_lane_path(
        self,
        center_path: PathSampler,
        normals: np.ndarray,
        pit_window: tuple[float, float],
    ) -> PathSampler | None:
        """Create a pit lane path by offsetting centerline along the pit window."""
        pit_start, pit_end = pit_window
        samples = self._sample_fraction_segment(center_path, pit_start, pit_end, count=160)
        if len(samples) < 3:
            return None

        center_mass = np.mean(center_path.points[:-1], axis=0)
        pit_points: list[np.ndarray] = []

        for idx, point in enumerate(samples):
            fraction = idx / max(1, len(samples) - 1)
            taper = math.sin(math.pi * fraction) ** 0.75
            lateral = self.track_width_px * (0.7 + 0.95 * taper)

            _, _, _, normal_idx = center_path.sample((pit_start + fraction * ((pit_end - pit_start) % 1.0)) % 1.0)
            normal_idx = int(np.clip(normal_idx, 0, len(normals) - 1))
            normal = normals[normal_idx]

            candidate_a = point + normal * lateral
            candidate_b = point - normal * lateral
            dist_a = np.linalg.norm(candidate_a - center_mass)
            dist_b = np.linalg.norm(candidate_b - center_mass)
            chosen = candidate_a if dist_a >= dist_b else candidate_b
            pit_points.append(chosen)

        pit_array = np.array(pit_points, dtype=np.float64)
        pit_array = self._smooth_open_path(pit_array, passes=2)
        return self._build_path_sampler(pit_array, closed=False)

    def _sample_fraction_segment(
        self,
        path: PathSampler,
        start: float,
        end: float,
        count: int,
    ) -> np.ndarray:
        """Sample a closed-path segment between two fractional positions."""
        start = float(start % 1.0)
        end = float(end % 1.0)
        if end < start:
            end += 1.0
        fractions = np.linspace(start, end, count)
        points = [path.sample(frac)[0:2] for frac in fractions]
        return np.array(points, dtype=np.float64)

    def _build_speed_profile(
        self,
        center_path: PathSampler,
        signed_curvature: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build lap-time→distance map to emulate slow corners and fast straights."""
        curvature = np.abs(signed_curvature[:-1])
        if curvature.size == 0:
            return np.array([0.0, 1.0], dtype=np.float64), np.array([0.0, 1.0], dtype=np.float64)

        max_curv = max(1e-9, float(np.quantile(curvature, 0.98)))
        curvature_norm = np.clip(curvature / max_curv, 0.0, 1.0)
        speed_factor = np.clip(1.20 - curvature_norm * 0.62, 0.52, 1.22)

        distance_steps = np.diff(center_path.cumulative)
        local_time = distance_steps / np.maximum(0.35, speed_factor)
        cumulative_time = np.concatenate(([0.0], np.cumsum(local_time)))
        cumulative_time /= max(1e-9, cumulative_time[-1])

        distance_norm = center_path.cumulative_norm
        return cumulative_time.astype(np.float64), distance_norm.astype(np.float64)

    def _smooth_open_path(self, points: np.ndarray, passes: int) -> np.ndarray:
        """Smooth an open path while preserving entry/exit anchors."""
        if len(points) < 5:
            return points
        working = points.copy()
        kernel = np.array([1.0, 2.0, 3.0, 2.0, 1.0], dtype=np.float64)
        kernel /= kernel.sum()
        pad = len(kernel) // 2
        for _ in range(max(1, passes)):
            extended = np.vstack([working[0:1].repeat(pad, axis=0), working, working[-1:].repeat(pad, axis=0)])
            sx = np.convolve(extended[:, 0], kernel, mode="valid")
            sy = np.convolve(extended[:, 1], kernel, mode="valid")
            smoothed = np.column_stack([sx, sy])
            smoothed[0] = working[0]
            smoothed[-1] = working[-1]
            working = smoothed
        return working

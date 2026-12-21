"""Track rendering engine for high-quality circuit visuals."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from visualization.track_loader import TrackLayout

try:
    import arcade
except Exception:  # pragma: no cover - runtime dependency
    arcade = None


@dataclass
class PathSampler:
    """Polyline with cumulative lengths for interpolation."""

    points: np.ndarray
    cumulative: np.ndarray
    total_length: float
    closed: bool

    def sample(self, fraction: float) -> tuple[float, float, float]:
        """Sample x/y and heading angle."""
        if len(self.points) < 2:
            return 0.0, 0.0, 0.0
        if self.closed:
            fraction = fraction % 1.0
        else:
            fraction = float(np.clip(fraction, 0.0, 1.0))

        target = fraction * self.total_length
        idx = int(np.searchsorted(self.cumulative, target, side="right"))
        idx = max(1, min(idx, len(self.points) - 1))

        prev_len = self.cumulative[idx - 1]
        next_len = self.cumulative[idx]
        span = max(1e-9, next_len - prev_len)
        alpha = (target - prev_len) / span

        p0 = self.points[idx - 1]
        p1 = self.points[idx]
        x = float(p0[0] + alpha * (p1[0] - p0[0]))
        y = float(p0[1] + alpha * (p1[1] - p0[1]))
        angle = float(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
        return x, y, angle


@dataclass
class TrackGeometry:
    """Prepared render + simulation geometry."""

    center_path: PathSampler
    pit_path: PathSampler | None
    pit_window: tuple[float, float]
    centerline: np.ndarray
    inner_boundary: np.ndarray
    outer_boundary: np.ndarray
    signed_curvature: np.ndarray
    kerb_mask: np.ndarray
    drs_segments: list[np.ndarray]


class TrackRenderer:
    """Create and draw realistic circuit geometry."""

    def __init__(
        self,
        layout: TrackLayout,
        viewport: tuple[float, float, float, float],
    ) -> None:
        self.layout = layout
        self.left, self.right, self.bottom, self.top = viewport

    def build_geometry(self) -> TrackGeometry:
        """Generate smooth centerline, boundaries, kerbs, and pit lane."""
        mapped_center = self._map_norm_points(self.layout.centerline)
        smooth_center = self._catmull_rom(mapped_center, samples_per_segment=18, closed=True)
        center_path = self._build_path_sampler(smooth_center, closed=True)

        normals = self._compute_normals(center_path.points)
        half_w = self.layout.track_width_px * 0.5
        inner = center_path.points - normals * half_w
        outer = center_path.points + normals * half_w

        signed_curvature = self._signed_curvature(center_path.points)
        threshold = float(np.quantile(np.abs(signed_curvature), 0.70))
        kerb_mask = np.abs(signed_curvature) >= threshold

        pit_path = None
        if self.layout.pit_lane:
            mapped_pit = self._map_norm_points(self.layout.pit_lane)
            smooth_pit = self._catmull_rom(mapped_pit, samples_per_segment=22, closed=False)
            pit_path = self._build_path_sampler(smooth_pit, closed=False)

        drs_segments = []
        for zone_start, zone_end in self.layout.drs_zones:
            drs_segments.append(self._sample_fraction_segment(center_path, zone_start, zone_end, count=42))

        return TrackGeometry(
            center_path=center_path,
            pit_path=pit_path,
            pit_window=self.layout.pit_window,
            centerline=center_path.points,
            inner_boundary=inner,
            outer_boundary=outer,
            signed_curvature=signed_curvature,
            kerb_mask=kerb_mask,
            drs_segments=drs_segments,
        )

    def draw_track(
        self,
        geometry: TrackGeometry,
        transform: Callable[[tuple[float, float]], tuple[float, float]],
    ) -> None:
        """Render full circuit with asphalt, boundaries, kerbs, pit lane, and DRS."""
        if arcade is None:
            return

        self._draw_asphalt_strip(geometry, transform)
        self._draw_boundary_lines(geometry, transform)
        self._draw_kerbs(geometry, transform)
        self._draw_pit_lane(geometry, transform)
        self._draw_drs_zones(geometry, transform)
        self._draw_start_finish(geometry, transform)

    def _draw_asphalt_strip(
        self,
        geometry: TrackGeometry,
        transform: Callable[[tuple[float, float]], tuple[float, float]],
    ) -> None:
        """Draw track surface using quad-strip polygons."""
        asphalt = (40, 44, 52)
        n = len(geometry.inner_boundary)
        for i in range(n - 1):
            p0 = transform((float(geometry.outer_boundary[i][0]), float(geometry.outer_boundary[i][1])))
            p1 = transform((float(geometry.outer_boundary[i + 1][0]), float(geometry.outer_boundary[i + 1][1])))
            p2 = transform((float(geometry.inner_boundary[i + 1][0]), float(geometry.inner_boundary[i + 1][1])))
            p3 = transform((float(geometry.inner_boundary[i][0]), float(geometry.inner_boundary[i][1])))
            arcade.draw_polygon_filled([p0, p1, p2, p3], asphalt)

    def _draw_boundary_lines(
        self,
        geometry: TrackGeometry,
        transform: Callable[[tuple[float, float]], tuple[float, float]],
    ) -> None:
        """Draw white inner/outer boundary lines."""
        outer = [transform((float(x), float(y))) for x, y in geometry.outer_boundary]
        inner = [transform((float(x), float(y))) for x, y in geometry.inner_boundary]
        arcade.draw_line_strip(outer, (238, 238, 238), 2.2)
        arcade.draw_line_strip(inner, (238, 238, 238), 2.2)

    def _draw_kerbs(
        self,
        geometry: TrackGeometry,
        transform: Callable[[tuple[float, float]], tuple[float, float]],
    ) -> None:
        """Draw red/white kerbs in high-curvature corners."""
        kerb_w = self.layout.kerb_width_px
        red = (208, 30, 30)
        white = (238, 238, 238)
        n = len(geometry.centerline)
        normals = self._compute_normals(geometry.centerline)

        for i in range(n - 1):
            if not geometry.kerb_mask[i]:
                continue

            color = red if (i // 3) % 2 == 0 else white
            signed = geometry.signed_curvature[i]
            boundary = geometry.inner_boundary if signed > 0 else geometry.outer_boundary
            normal = normals[i]

            if signed > 0:
                edge_a = boundary[i]
                edge_b = boundary[i + 1]
                offset_a = edge_a - normal * kerb_w
                offset_b = edge_b - normal * kerb_w
            else:
                edge_a = boundary[i]
                edge_b = boundary[i + 1]
                offset_a = edge_a + normal * kerb_w
                offset_b = edge_b + normal * kerb_w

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
        """Draw separate pit-lane path."""
        if geometry.pit_path is None:
            return
        pit = [transform((float(x), float(y))) for x, y in geometry.pit_path.points]
        arcade.draw_line_strip(pit, (32, 34, 40), 15)
        arcade.draw_line_strip(pit, (170, 154, 92), 3.0)

    def _draw_drs_zones(
        self,
        geometry: TrackGeometry,
        transform: Callable[[tuple[float, float]], tuple[float, float]],
    ) -> None:
        """Draw DRS highlighted sections."""
        for segment in geometry.drs_segments:
            points = [transform((float(x), float(y))) for x, y in segment]
            arcade.draw_line_strip(points, (79, 226, 255, 130), 4.0)

    def _draw_start_finish(
        self,
        geometry: TrackGeometry,
        transform: Callable[[tuple[float, float]], tuple[float, float]],
    ) -> None:
        """Draw start/finish line near path origin."""
        x0, y0, _ = geometry.center_path.sample(0.0)
        x1, y1, _ = geometry.center_path.sample(0.010)
        p0 = transform((x0, y0))
        p1 = transform((x1, y1))
        arcade.draw_line(p0[0], p0[1], p1[0], p1[1], (255, 255, 255), 4)

    def _map_norm_points(self, points: list[tuple[float, float]]) -> np.ndarray:
        """Map normalized coordinates to viewport coordinates."""
        width = self.right - self.left
        height = self.top - self.bottom
        return np.array(
            [
                (self.left + px * width, self.bottom + py * height)
                for px, py in points
            ],
            dtype=np.float64,
        )

    def _catmull_rom(self, points: np.ndarray, samples_per_segment: int, closed: bool) -> np.ndarray:
        """Catmull-Rom spline interpolation."""
        if len(points) < 3:
            return points.copy()
        output: list[np.ndarray] = []
        n = len(points)
        seg_count = n if closed else n - 1

        for i in range(seg_count):
            if closed:
                p0 = points[(i - 1) % n]
                p1 = points[i % n]
                p2 = points[(i + 1) % n]
                p3 = points[(i + 2) % n]
            else:
                p0 = points[max(0, i - 1)]
                p1 = points[i]
                p2 = points[i + 1]
                p3 = points[min(n - 1, i + 2)]

            for t in np.linspace(0.0, 1.0, samples_per_segment, endpoint=False):
                t2 = t * t
                t3 = t2 * t
                point = 0.5 * (
                    2.0 * p1
                    + (-p0 + p2) * t
                    + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                    + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
                )
                output.append(point)

        if closed:
            output.append(output[0].copy())
        else:
            output.append(points[-1].copy())
        return np.array(output, dtype=np.float64)

    def _build_path_sampler(self, points: np.ndarray, closed: bool) -> PathSampler:
        """Create path sampler with cumulative distances."""
        if len(points) < 2:
            return PathSampler(points=points, cumulative=np.array([0.0]), total_length=0.0, closed=closed)
        cumulative = [0.0]
        for i in range(1, len(points)):
            cumulative.append(cumulative[-1] + float(np.linalg.norm(points[i] - points[i - 1])))
        arr = np.array(cumulative, dtype=np.float64)
        return PathSampler(points=points, cumulative=arr, total_length=float(arr[-1]), closed=closed)

    def _compute_normals(self, points: np.ndarray) -> np.ndarray:
        """Compute unit normals for each centerline point."""
        n = len(points)
        normals = np.zeros((n, 2), dtype=np.float64)
        for i in range(n):
            p_prev = points[(i - 1) % n]
            p_next = points[(i + 1) % n]
            tangent = p_next - p_prev
            length = np.linalg.norm(tangent)
            if length < 1e-9:
                tangent = np.array([1.0, 0.0], dtype=np.float64)
            else:
                tangent = tangent / length
            normals[i] = np.array([-tangent[1], tangent[0]], dtype=np.float64)
        return normals

    def _signed_curvature(self, points: np.ndarray) -> np.ndarray:
        """Estimate signed curvature from adjacent segments."""
        n = len(points)
        curvature = np.zeros(n, dtype=np.float64)
        for i in range(1, n - 1):
            v1 = points[i] - points[i - 1]
            v2 = points[i + 1] - points[i]
            l1 = np.linalg.norm(v1)
            l2 = np.linalg.norm(v2)
            if l1 < 1e-9 or l2 < 1e-9:
                continue
            v1 /= l1
            v2 /= l2
            cross = v1[0] * v2[1] - v1[1] * v2[0]
            dot = np.clip(float(np.dot(v1, v2)), -1.0, 1.0)
            angle = math.acos(dot)
            curvature[i] = cross * angle
        curvature[0] = curvature[-2]
        curvature[-1] = curvature[1]
        return curvature

    def _sample_fraction_segment(
        self,
        path: PathSampler,
        start: float,
        end: float,
        count: int,
    ) -> np.ndarray:
        """Sample a fractional segment from a closed path."""
        if end < start:
            end += 1.0
        fractions = np.linspace(start, end, count)
        points = [path.sample(f)[0:2] for f in fractions]
        return np.array(points, dtype=np.float64)


# Use the rewritten telemetry renderer as the effective public API.
from visualization.track_renderer_v2 import PathSampler as PathSampler  # noqa: E402,F401
from visualization.track_renderer_v2 import TrackGeometry as TrackGeometry  # noqa: E402,F401
from visualization.track_renderer_v2 import TrackRenderer as TrackRenderer  # noqa: E402,F401

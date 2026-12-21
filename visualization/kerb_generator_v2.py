"""Corner-aware kerb generation based on track curvature."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from visualization.track_builder_v2 import BuiltTrack


@dataclass(frozen=True)
class KerbQuad:
    """One kerb quad with display color."""

    points: tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]
    color: tuple[int, int, int]


@dataclass(frozen=True)
class KerbSet:
    """Collection of kerb quads for rendering."""

    quads: list[KerbQuad]


def generate_kerbs(
    track: BuiltTrack,
    kerb_width_px: float = 7.0,
    corner_quantile: float = 0.70,
    stripe_length_px: float = 14.0,
    min_corner_points: int = 8,
) -> KerbSet:
    """Generate red-white kerbs on corners only, aligned to inner turn edge."""
    curvature = track.curvature
    if len(curvature) < 5:
        return KerbSet(quads=[])

    threshold = float(np.quantile(np.abs(curvature), np.clip(corner_quantile, 0.4, 0.95)))
    corner_mask = np.abs(curvature) >= threshold
    segments = _corner_segments(corner_mask, min_length=max(3, min_corner_points))

    quads: list[KerbQuad] = []
    red = (210, 44, 44)
    white = (238, 238, 238)

    for start, end in segments:
        indices = _segment_indices(start, end, len(curvature))
        if len(indices) < min_corner_points:
            continue

        # Turn direction from mean curvature sign.
        mean_sign = float(np.mean(curvature[np.array(indices, dtype=np.int32)]))
        inside_boundary = track.inner_boundary if mean_sign > 0 else track.outer_boundary
        inside_normal = -track.normals if mean_sign > 0 else track.normals

        stripe_accum = 0.0
        stripe_red = True
        for idx_a, idx_b in zip(indices[:-1], indices[1:]):
            edge_a = inside_boundary[idx_a]
            edge_b = inside_boundary[idx_b]

            dir_a = inside_normal[idx_a] * kerb_width_px
            dir_b = inside_normal[idx_b] * kerb_width_px
            out_a = edge_a + dir_a
            out_b = edge_b + dir_b

            color = red if stripe_red else white
            quad = KerbQuad(
                points=(
                    (float(edge_a[0]), float(edge_a[1])),
                    (float(edge_b[0]), float(edge_b[1])),
                    (float(out_b[0]), float(out_b[1])),
                    (float(out_a[0]), float(out_a[1])),
                ),
                color=color,
            )
            quads.append(quad)

            stripe_accum += float(np.linalg.norm(edge_b - edge_a))
            if stripe_accum >= stripe_length_px:
                stripe_red = not stripe_red
                stripe_accum = 0.0

    return KerbSet(quads=quads)


def _corner_segments(mask: np.ndarray, min_length: int) -> list[tuple[int, int]]:
    """Find contiguous true segments on closed mask."""
    n = len(mask)
    if n == 0:
        return []
    if np.all(mask):
        return [(0, n - 1)] if n >= min_length else []

    segments: list[tuple[int, int]] = []
    visited = np.zeros(n, dtype=bool)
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
        end = (cursor - 1) % n
        if length >= min_length:
            segments.append((start, end))
    return segments


def _segment_indices(start: int, end: int, n: int) -> list[int]:
    """Enumerate closed-segment indices start->end inclusive."""
    if n <= 0:
        return []
    indices = [start]
    cursor = start
    while cursor != end:
        cursor = (cursor + 1) % n
        indices.append(cursor)
        if len(indices) > n + 1:
            break
    return indices

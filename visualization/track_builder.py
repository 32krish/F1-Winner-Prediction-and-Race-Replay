"""Build realistic track geometry with proper width and boundaries."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TrackGeometry:
    """Complete track geometry with realistic width."""
    
    centerline: np.ndarray  # (N, 2) - center racing line
    inner_boundary: np.ndarray  # (N, 2) - inside edge
    outer_boundary: np.ndarray  # (N, 2) - outside edge
    normals: np.ndarray  # (N, 2) - perpendicular vectors
    curvature: np.ndarray  # (N,) - signed curvature at each point
    

def build_track_geometry(
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    track_width_meters: float = 12.0,
) -> TrackGeometry:
    """Build realistic track with proper width using perpendicular offsets.
    
    This creates REAL track boundaries, not just a line.
    """
    # Stack coordinates
    centerline = np.column_stack([x_coords, y_coords])
    n_points = len(centerline)
    
    # Compute tangent vectors (direction of travel)
    tangents = np.zeros((n_points, 2))
    for i in range(n_points):
        prev_idx = (i - 1) % n_points
        next_idx = (i + 1) % n_points
        
        # Forward difference
        tangent = centerline[next_idx] - centerline[prev_idx]
        length = np.linalg.norm(tangent)
        
        if length > 1e-6:
            tangents[i] = tangent / length
        else:
            tangents[i] = np.array([1.0, 0.0])
    
    # Compute perpendicular normals (90° rotation)
    # Normal points to the LEFT of travel direction
    normals = np.zeros((n_points, 2))
    normals[:, 0] = -tangents[:, 1]  # -dy
    normals[:, 1] = tangents[:, 0]   # dx
    
    # Compute curvature (for kerb placement)
    curvature = _compute_curvature(centerline)
    
    # Create boundaries by offsetting centerline
    half_width = track_width_meters / 2.0
    
    inner_boundary = centerline - normals * half_width
    outer_boundary = centerline + normals * half_width
    
    return TrackGeometry(
        centerline=centerline,
        inner_boundary=inner_boundary,
        outer_boundary=outer_boundary,
        normals=normals,
        curvature=curvature,
    )


def _compute_curvature(points: np.ndarray) -> np.ndarray:
    """Compute signed curvature at each point.
    
    High curvature = tight corner
    Low curvature = straight
    Positive = left turn
    Negative = right turn
    """
    n = len(points)
    curvature = np.zeros(n)
    
    for i in range(n):
        prev_idx = (i - 1) % n
        next_idx = (i + 1) % n
        
        # Three consecutive points
        p0 = points[prev_idx]
        p1 = points[i]
        p2 = points[next_idx]
        
        # Vectors
        v1 = p1 - p0
        v2 = p2 - p1
        
        # Lengths
        l1 = np.linalg.norm(v1)
        l2 = np.linalg.norm(v2)
        
        if l1 < 1e-6 or l2 < 1e-6:
            continue
        
        # Normalize
        v1 = v1 / l1
        v2 = v2 / l2
        
        # Cross product (z-component) gives signed turn
        cross = v1[0] * v2[1] - v1[1] * v2[0]
        
        # Dot product gives angle
        dot = np.clip(np.dot(v1, v2), -1.0, 1.0)
        angle = np.arccos(dot)
        
        # Signed curvature
        curvature[i] = cross * angle
    
    return curvature


def normalize_to_viewport(
    geometry: TrackGeometry,
    viewport_left: float,
    viewport_right: float,
    viewport_bottom: float,
    viewport_top: float,
    padding: float = 0.05,
) -> TrackGeometry:
    """Scale track to fit viewport while preserving aspect ratio."""
    
    # Find bounding box of centerline
    all_points = geometry.centerline
    x_min, y_min = all_points.min(axis=0)
    x_max, y_max = all_points.max(axis=0)
    
    # Track dimensions
    track_width = x_max - x_min
    track_height = y_max - y_min
    
    # Viewport dimensions
    vp_width = viewport_right - viewport_left
    vp_height = viewport_top - viewport_bottom
    
    # Apply padding
    vp_width *= (1.0 - 2 * padding)
    vp_height *= (1.0 - 2 * padding)
    
    # Compute scale (preserve aspect ratio)
    scale = min(vp_width / track_width, vp_height / track_height)
    
    # Center point
    track_center_x = (x_min + x_max) / 2.0
    track_center_y = (y_min + y_max) / 2.0
    
    vp_center_x = (viewport_left + viewport_right) / 2.0
    vp_center_y = (viewport_bottom + viewport_top) / 2.0
    
    # Transform function
    def transform(points: np.ndarray) -> np.ndarray:
        # Center
        centered = points - np.array([track_center_x, track_center_y])
        # Scale
        scaled = centered * scale
        # Move to viewport center
        final = scaled + np.array([vp_center_x, vp_center_y])
        return final
    
    return TrackGeometry(
        centerline=transform(geometry.centerline),
        inner_boundary=transform(geometry.inner_boundary),
        outer_boundary=transform(geometry.outer_boundary),
        normals=geometry.normals,  # Direction vectors don't scale
        curvature=geometry.curvature,  # Curvature is scale-invariant
    )


# Re-export v2 implementation as the active API.
from visualization.track_builder_v2 import BuiltTrack as BuiltTrack  # noqa: E402,F401
from visualization.track_builder_v2 import build_track as build_track  # noqa: E402,F401

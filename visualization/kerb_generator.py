"""Generate realistic kerbs on corners only - based on curvature."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class KerbSegment:
    """A single kerb segment on a corner."""
    
    start_idx: int
    end_idx: int
    is_left_turn: bool  # True = left turn (kerb on inside-left)
    

def detect_corners_and_generate_kerbs(
    curvature: np.ndarray,
    curvature_threshold: float = 0.15,
    min_corner_length: int = 5,
) -> list[KerbSegment]:
    """Detect corners based on curvature and generate kerb segments.
    
    High curvature = corner → place kerbs
    Low curvature = straight → no kerbs
    """
    n = len(curvature)
    abs_curvature = np.abs(curvature)
    
    # Find high-curvature regions (corners)
    is_corner = abs_curvature > curvature_threshold
    
    # Find contiguous corner segments
    segments: list[KerbSegment] = []
    in_corner = False
    start_idx = 0
    
    for i in range(n + 1):  # +1 to handle wrap-around
        idx = i % n
        
        if not in_corner and is_corner[idx]:
            # Start of corner
            in_corner = True
            start_idx = idx
        
        elif in_corner and (not is_corner[idx] or i == n):
            # End of corner
            end_idx = idx
            length = (end_idx - start_idx) % n
            
            if length >= min_corner_length:
                # Determine turn direction from average curvature
                if end_idx > start_idx:
                    corner_curvature = curvature[start_idx:end_idx]
                else:
                    corner_curvature = np.concatenate([
                        curvature[start_idx:],
                        curvature[:end_idx]
                    ])
                
                avg_curvature = np.mean(corner_curvature)
                is_left = avg_curvature > 0
                
                segments.append(KerbSegment(
                    start_idx=start_idx,
                    end_idx=end_idx,
                    is_left_turn=is_left,
                ))
            
            in_corner = False
    
    return segments


def get_kerb_points(
    segment: KerbSegment,
    inner_boundary: np.ndarray,
    outer_boundary: np.ndarray,
    normals: np.ndarray,
    kerb_width: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Get kerb edge points for a corner segment.
    
    Returns:
        kerb_inner: Inner edge of kerb
        kerb_outer: Outer edge of kerb (extends beyond track boundary)
    """
    n = len(inner_boundary)
    
    # Get indices for this segment
    if segment.end_idx > segment.start_idx:
        indices = np.arange(segment.start_idx, segment.end_idx)
    else:
        # Wrap around
        indices = np.concatenate([
            np.arange(segment.start_idx, n),
            np.arange(0, segment.end_idx)
        ])
    
    # Kerbs go on the INSIDE of the turn
    if segment.is_left_turn:
        # Left turn → kerb on left (inner boundary)
        boundary = inner_boundary[indices]
        normal_dirs = -normals[indices]  # Point inward
    else:
        # Right turn → kerb on right (outer boundary)
        boundary = outer_boundary[indices]
        normal_dirs = normals[indices]  # Point outward
    
    # Kerb extends beyond track edge
    kerb_inner = boundary
    kerb_outer = boundary + normal_dirs * kerb_width
    
    return kerb_inner, kerb_outer


# Re-export v2 implementation as the active API.
from visualization.kerb_generator_v2 import KerbQuad as KerbQuad  # noqa: E402,F401
from visualization.kerb_generator_v2 import KerbSet as KerbSet  # noqa: E402,F401
from visualization.kerb_generator_v2 import generate_kerbs as generate_kerbs  # noqa: E402,F401

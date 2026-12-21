"""Professional track rendering with realistic asphalt and kerbs."""
# This is my professional_track_renderer.py file. 

from __future__ import annotations

from typing import Callable

import numpy as np

from visualization.track_builder import TrackGeometry
from visualization.kerb_generator import KerbSegment, get_kerb_points

try:
    import arcade
except Exception:
    arcade = None


class ProfessionalTrackRenderer:
    """Render track with broadcast-quality visuals."""
    
    # Colors
    ASPHALT = (46, 46, 46)
    ASPHALT_DARK = (32, 32, 32)
    TRACK_EDGE = (255, 255, 255)
    KERB_RED = (215, 35, 35)
    KERB_WHITE = (240, 240, 240)
    BACKGROUND = (12, 16, 24)
    
    def __init__(self, kerb_width: float = 0.8):
        self.kerb_width = kerb_width
    
    def draw_background(self, width: int, height: int) -> None:
        """Draw dark background."""
        if arcade is None:
            return
        arcade.draw_lrbt_rectangle_filled(
            0, width, 0, height,
            self.BACKGROUND
        )
    
    def draw_track(
        self,
        geometry: TrackGeometry,
        kerb_segments: list[KerbSegment],
        transform: Callable[[tuple[float, float]], tuple[float, float]] | None = None,
    ) -> None:
        """Draw complete track with asphalt, edges, and kerbs."""
        if arcade is None:
            return
        
        if transform is None:
            transform = lambda p: p
        
        # 1. Draw asphalt surface (filled)
        self._draw_asphalt(geometry, transform)
        
        # 2. Draw kerbs on corners
        self._draw_kerbs(geometry, kerb_segments, transform)
        
        # 3. Draw track edges (white lines)
        self._draw_edges(geometry, transform)
        
        # 4. Draw start/finish line
        self._draw_start_finish(geometry, transform)
    
    def _draw_asphalt(
        self,
        geometry: TrackGeometry,
        transform: Callable,
    ) -> None:
        """Draw track surface as filled polygon between boundaries."""
        n = len(geometry.centerline)
        
        # Draw as quad strips for smooth fill
        for i in range(n - 1):
            # Outer edge points
            outer_a = transform(tuple(geometry.outer_boundary[i]))
            outer_b = transform(tuple(geometry.outer_boundary[i + 1]))
            
            # Inner edge points
            inner_a = transform(tuple(geometry.inner_boundary[i]))
            inner_b = transform(tuple(geometry.inner_boundary[i + 1]))
            
            # Draw quad
            quad = [outer_a, outer_b, inner_b, inner_a]
            
            # Alternate slightly for texture effect
            color = self.ASPHALT if i % 2 == 0 else self.ASPHALT_DARK
            arcade.draw_polygon_filled(quad, color)
        
        # Close the loop
        outer_a = transform(tuple(geometry.outer_boundary[-1]))
        outer_b = transform(tuple(geometry.outer_boundary[0]))
        inner_a = transform(tuple(geometry.inner_boundary[-1]))
        inner_b = transform(tuple(geometry.inner_boundary[0]))
        quad = [outer_a, outer_b, inner_b, inner_a]
        arcade.draw_polygon_filled(quad, self.ASPHALT)
    
    def _draw_kerbs(
        self,
        geometry: TrackGeometry,
        kerb_segments: list[KerbSegment],
        transform: Callable,
    ) -> None:
        """Draw red/white kerbs on corners only."""
        for segment in kerb_segments:
            kerb_inner, kerb_outer = get_kerb_points(
                segment,
                geometry.inner_boundary,
                geometry.outer_boundary,
                geometry.normals,
                self.kerb_width,
            )
            
            # Draw kerb as alternating red/white segments
            n_kerb = len(kerb_inner)
            segment_size = 4  # Points per color segment
            
            for i in range(0, n_kerb - 1, segment_size):
                end_i = min(i + segment_size, n_kerb - 1)
                
                # Alternate colors
                color = self.KERB_RED if (i // segment_size) % 2 == 0 else self.KERB_WHITE
                
                # Draw this segment
                for j in range(i, end_i):
                    inner_a = transform(tuple(kerb_inner[j]))
                    inner_b = transform(tuple(kerb_inner[j + 1]))
                    outer_a = transform(tuple(kerb_outer[j]))
                    outer_b = transform(tuple(kerb_outer[j + 1]))
                    
                    quad = [inner_a, inner_b, outer_b, outer_a]
                    arcade.draw_polygon_filled(quad, color)
    
    def _draw_edges(
        self,
        geometry: TrackGeometry,
        transform: Callable,
    ) -> None:
        """Draw white lines on track edges."""
        # Inner edge
        inner_points = [
            transform(tuple(p)) for p in geometry.inner_boundary
        ]
        arcade.draw_line_strip(inner_points + [inner_points[0]], self.TRACK_EDGE, 3.0)
        
        # Outer edge
        outer_points = [
            transform(tuple(p)) for p in geometry.outer_boundary
        ]
        arcade.draw_line_strip(outer_points + [outer_points[0]], self.TRACK_EDGE, 3.0)
    
    def _draw_start_finish(
        self,
        geometry: TrackGeometry,
        transform: Callable,
    ) -> None:
        """Draw start/finish line."""
        # Line across track at start point
        inner_start = transform(tuple(geometry.inner_boundary[0]))
        outer_start = transform(tuple(geometry.outer_boundary[0]))
        
        # Draw thick white line
        arcade.draw_line(
            inner_start[0], inner_start[1],
            outer_start[0], outer_start[1],
            (255, 255, 255),
            5.0
        )
        
        # Draw checkered pattern
        n_checks = 8
        for i in range(n_checks):
            t1 = i / n_checks
            t2 = (i + 1) / n_checks
            
            p1 = (
                inner_start[0] + t1 * (outer_start[0] - inner_start[0]),
                inner_start[1] + t1 * (outer_start[1] - inner_start[1]),
            )
            p2 = (
                inner_start[0] + t2 * (outer_start[0] - inner_start[0]),
                inner_start[1] + t2 * (outer_start[1] - inner_start[1]),
            )
            
            color = (255, 255, 255) if i % 2 == 0 else (0, 0, 0)
            arcade.draw_line(p1[0], p1[1], p2[0], p2[1], color, 5.0)

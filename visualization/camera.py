"""Camera utilities for smooth follow/static replay views."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass
class CameraConfig:
    """Configuration values for replay camera motion."""

    anchor_x_ratio: float = 0.35
    anchor_y_ratio: float = 0.50
    follow_zoom: float = 1.10
    static_zoom: float = 1.00
    follow_lerp: float = 9.0
    release_lerp: float = 7.0
    zoom_lerp: float = 8.0


class ReplayCamera:
    """Simple 2D camera with optional smooth follow behavior."""

    def __init__(self, width: int, height: int, config: CameraConfig | None = None) -> None:
        self.width = float(width)
        self.height = float(height)
        self.config = config or CameraConfig()
        self.follow_enabled = False
        self.offset = np.array([0.0, 0.0], dtype=np.float64)
        self.zoom = float(self.config.static_zoom)
        self.target_zoom = float(self.config.static_zoom)

    def reset(self) -> None:
        """Reset camera state to defaults."""
        self.offset[:] = 0.0
        self.zoom = float(self.config.static_zoom)
        self.target_zoom = float(self.config.static_zoom)

    def resize(self, width: int, height: int) -> None:
        """Update camera viewport dimensions."""
        self.width = float(width)
        self.height = float(height)

    def set_follow(self, enabled: bool) -> None:
        """Enable or disable leader-follow mode."""
        self.follow_enabled = bool(enabled)

    def toggle_follow(self) -> bool:
        """Toggle follow mode and return new state."""
        self.follow_enabled = not self.follow_enabled
        return self.follow_enabled

    def update(self, leader_position: tuple[float, float] | None, delta_time: float) -> None:
        """Advance camera smoothing for the current frame."""
        dt = float(max(1e-4, delta_time))
        if self.follow_enabled and leader_position is not None:
            target = np.array(
                [
                    self.width * self.config.anchor_x_ratio - leader_position[0],
                    self.height * self.config.anchor_y_ratio - leader_position[1],
                ],
                dtype=np.float64,
            )
            alpha = 1.0 - math.exp(-self.config.follow_lerp * dt)
            self.offset += (target - self.offset) * alpha
            self.target_zoom = self.config.follow_zoom
        else:
            alpha = 1.0 - math.exp(-self.config.release_lerp * dt)
            self.offset += (np.array([0.0, 0.0], dtype=np.float64) - self.offset) * alpha
            self.target_zoom = self.config.static_zoom

        zoom_alpha = 1.0 - math.exp(-self.config.zoom_lerp * dt)
        self.zoom += (self.target_zoom - self.zoom) * zoom_alpha

    def apply(self, point: tuple[float, float]) -> tuple[float, float]:
        """Transform a world point into camera-adjusted screen space."""
        x = point[0] + float(self.offset[0])
        y = point[1] + float(self.offset[1])
        if abs(self.zoom - 1.0) < 1e-4:
            return x, y
        anchor_x = self.width * self.config.anchor_x_ratio
        anchor_y = self.height * self.config.anchor_y_ratio
        zx = anchor_x + (x - anchor_x) * self.zoom
        zy = anchor_y + (y - anchor_y) * self.zoom
        return zx, zy


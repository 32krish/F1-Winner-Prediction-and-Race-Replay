"""Professional F1 car rendering with rotation, shadows, and effects."""
# This is my ProfessionalCarRenderer.py file.

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

try:
    import arcade
except Exception:
    arcade = None


# Broadcast team colors
TEAM_COLORS = {
    "Red Bull Racing": (16, 34, 128),
    "Ferrari": (220, 12, 28),
    "Mercedes": (192, 192, 192),
    "McLaren": (255, 132, 0),
    "Aston Martin": (0, 112, 72),
    "Alpine": (0, 146, 255),
    "Williams": (32, 98, 255),
    "RB": (70, 86, 255),
    "Sauber": (0, 200, 80),
    "Haas F1 Team": (175, 175, 175),
    "Unknown": (245, 245, 245),
}


@dataclass
class CarState:
    """Complete car state for rendering."""
    
    driver: str
    team: str
    x: float
    y: float
    angle_rad: float  # Heading angle
    speed_kmh: float
    rank: int
    gap_s: float
    in_pit: bool
    finished: bool
    lap_number: int = 0
    progress_laps: float = 0.0


class ProfessionalCarRenderer:
    """Render F1 cars with realistic rotation and effects."""
    
    def __init__(self):
        self.car_length = 28.0
        self.car_width = 13.0
        self.trails: dict[str, deque] = {}
    
    def draw_car(
        self,
        state: CarState,
        flash_intensity: float = 0.0,
    ) -> None:
        """Draw a single car with all effects."""
        if arcade is None:
            return
        
        color = self._get_team_color(state.team)
        
        # 1. Shadow (drawn first, behind car)
        self._draw_shadow(state.x, state.y, state.angle_rad)
        
        # 2. Speed glow
        self._draw_speed_glow(state.x, state.y, state.speed_kmh, color)
        
        # 3. Car body (rotated rectangle)
        self._draw_car_body(state.x, state.y, state.angle_rad, color, state.in_pit)
        
        # 4. Nose indicator (shows direction clearly)
        self._draw_nose(state.x, state.y, state.angle_rad)
        
        # 5. Overtake flash
        if flash_intensity > 0:
            self._draw_overtake_flash(state.x, state.y, flash_intensity)
        
        # 6. Pit indicator
        if state.in_pit:
            self._draw_pit_indicator(state.x, state.y)
        
        # 7. Driver code
        self._draw_driver_code(state.x, state.y, state.driver, state.angle_rad)
    
    def draw_trail(
        self,
        driver: str,
        x: float,
        y: float,
        color: tuple[int, int, int],
    ) -> None:
        """Draw fading trail behind car."""
        if arcade is None:
            return
        
        # Initialize trail if needed
        if driver not in self.trails:
            self.trails[driver] = deque(maxlen=25)
        
        # Add current position
        self.trails[driver].append((x, y))
        
        # Draw trail points
        trail = list(self.trails[driver])
        for i, (tx, ty) in enumerate(trail):
            alpha = int(30 + (i / len(trail)) * 100)
            radius = 2.5 + (i / len(trail)) * 1.5
            arcade.draw_circle_filled(tx, ty, radius, (*color, alpha))
    
    def _draw_shadow(self, x: float, y: float, angle: float) -> None:
        """Draw subtle shadow under car."""
        shadow_offset_x = 2.5
        shadow_offset_y = -2.5
        
        shadow_x = x + shadow_offset_x
        shadow_y = y + shadow_offset_y
        
        points = self._get_rotated_rect_points(
            shadow_x, shadow_y,
            self.car_length + 2,
            self.car_width + 2,
            angle
        )
        arcade.draw_polygon_filled(points, (0, 0, 0, 80))
    
    def _draw_speed_glow(
        self,
        x: float,
        y: float,
        speed_kmh: float,
        color: tuple[int, int, int],
    ) -> None:
        """Draw glow that intensifies with speed."""
        # Normalize speed (150-350 km/h range)
        speed_norm = np.clip((speed_kmh - 150) / 200, 0.0, 1.0)
        
        glow_radius = 12.0 + speed_norm * 8.0
        glow_alpha = int(40 + speed_norm * 40)
        
        arcade.draw_circle_filled(x, y, glow_radius, (*color, glow_alpha))
    
    def _draw_car_body(
        self,
        x: float,
        y: float,
        angle: float,
        color: tuple[int, int, int],
        in_pit: bool,
    ) -> None:
        """Draw main car body as rotated rectangle."""
        length = self.car_length * (0.85 if in_pit else 1.0)
        width = self.car_width * (0.85 if in_pit else 1.0)
        
        points = self._get_rotated_rect_points(x, y, length, width, angle)
        
        # Fill
        arcade.draw_polygon_filled(points, color)
        
        # Outline (white, high contrast)
        arcade.draw_polygon_outline(points, (255, 255, 255), 2.5)
    
    def _draw_nose(self, x: float, y: float, angle: float) -> None:
        """Draw triangular nose to show direction clearly."""
        # Nose points forward
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        
        # Tip of nose
        tip_dist = self.car_length * 0.6
        tip_x = x + cos_a * tip_dist
        tip_y = y + sin_a * tip_dist
        
        # Base of nose (sides)
        base_dist = self.car_length * 0.25
        side_dist = self.car_width * 0.25
        
        # Perpendicular vector
        perp_x = -sin_a
        perp_y = cos_a
        
        left_x = x + cos_a * base_dist + perp_x * side_dist
        left_y = y + sin_a * base_dist + perp_y * side_dist
        
        right_x = x + cos_a * base_dist - perp_x * side_dist
        right_y = y + sin_a * base_dist - perp_y * side_dist
        
        points = [(tip_x, tip_y), (left_x, left_y), (right_x, right_y)]
        arcade.draw_polygon_filled(points, (255, 255, 255, 200))
    
    def _draw_overtake_flash(self, x: float, y: float, intensity: float) -> None:
        """Draw pulsing ring for overtakes."""
        radius = 16.0 + intensity * 12.0
        alpha = int(intensity * 200)
        arcade.draw_circle_outline(x, y, radius, (255, 248, 100, alpha), 3.0)
    
    def _draw_pit_indicator(self, x: float, y: float) -> None:
        """Draw indicator when car is in pit."""
        arcade.draw_circle_outline(x, y, 18.0, (255, 200, 50), 2.8)
    
    def _draw_driver_code(
        self,
        x: float,
        y: float,
        driver: str,
        angle: float,
    ) -> None:
        """Draw 3-letter driver code next to car."""
        code = driver[:3].upper()
        
        # Offset text to side of car
        offset_dist = 16.0
        cos_a = math.cos(angle + math.pi / 2)  # Perpendicular
        sin_a = math.sin(angle + math.pi / 2)
        
        text_x = x + cos_a * offset_dist
        text_y = y + sin_a * offset_dist
        
        arcade.draw_text(
            code,
            text_x,
            text_y,
            (255, 255, 255),
            12,
            bold=True,
            anchor_x="center",
            anchor_y="center",
        )
    
    def _get_rotated_rect_points(
        self,
        cx: float,
        cy: float,
        length: float,
        width: float,
        angle: float,
    ) -> list[tuple[float, float]]:
        """Get corner points of rotated rectangle."""
        half_l = length / 2
        half_w = width / 2
        
        # Corners in local space
        corners = np.array([
            [half_l, half_w],
            [half_l, -half_w],
            [-half_l, -half_w],
            [-half_l, half_w],
        ])
        
        # Rotation matrix
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        rotation = np.array([
            [cos_a, -sin_a],
            [sin_a, cos_a]
        ])
        
        # Rotate and translate
        rotated = corners @ rotation.T
        rotated[:, 0] += cx
        rotated[:, 1] += cy
        
        return [(float(x), float(y)) for x, y in rotated]
    
    def _get_team_color(self, team: str) -> tuple[int, int, int]:
        """Get team color."""
        return TEAM_COLORS.get(team, TEAM_COLORS["Unknown"])

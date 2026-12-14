from __future__ import annotations

from dataclasses import dataclass
import math

from .config import CONFIG, AppConfig
from .gestures import Vec2


@dataclass
class Viewport:
    """Map a fixed logical canvas into a resizable display viewport."""

    view_width: float
    view_height: float
    logical_width: float = CONFIG.logical_width
    logical_height: float = CONFIG.logical_height
    padding: float = CONFIG.canvas_padding
    zoom: float = 1.0
    pan_x: float = 0.0
    pan_y: float = 0.0

    @property
    def base_scale(self) -> float:
        available_w = max(1.0, self.view_width - 2 * self.padding)
        available_h = max(1.0, self.view_height - 2 * self.padding)
        return min(available_w / self.logical_width, available_h / self.logical_height)

    @property
    def scale(self) -> float:
        return self.base_scale * self.zoom

    @property
    def origin(self) -> Vec2:
        scale = self.scale
        x = (self.view_width - self.logical_width * scale) / 2.0 + self.pan_x
        y = (self.view_height - self.logical_height * scale) / 2.0 + self.pan_y
        return x, y

    def logical_to_screen(self, point: Vec2) -> Vec2:
        scale = self.scale
        ox, oy = self.origin
        return ox + point[0] * scale, oy + point[1] * scale

    def screen_to_logical(self, point: Vec2) -> Vec2:
        scale = self.scale
        ox, oy = self.origin
        return (point[0] - ox) / scale, (point[1] - oy) / scale

    @staticmethod
    def logical_from_normalized(nx: float, ny: float, width: float, height: float) -> Vec2:
        return max(0.0, min(1.0, nx)) * width, max(0.0, min(1.0, ny)) * height

    def reset_view(self) -> None:
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
OUTPUT_DIR = PROJECT_ROOT / "output"


@dataclass(frozen=True)
class AppConfig:
    logical_width: int = 1600
    logical_height: int = 1000
    canvas_padding: int = 14
    canvas_background: str = "#FFFFFF"

    pinch_down_ratio: float = 0.34
    pinch_up_ratio: float = 0.50
    pinch_confirm_frames: int = 2
    pinch_release_confirm_frames: int = 4
    finger_extend_angle: float = 158.0
    finger_curl_angle: float = 132.0

    palm_hold_seconds: float = 0.60
    wheel_lost_grace_seconds: float = 0.15
    wheel_timeout_seconds: float = 10.0
    wheel_dead_zone_scale: float = 0.38
    wheel_confirm_scale: float = 1.05

    pen_min_cutoff: float = 1.0
    pen_speed_coefficient: float = 0.015
    pen_derivative_cutoff: float = 0.8
    pen_min_output_step: float = 0.75
    stroke_min_point_distance: float = 2.2
    drawing_lost_grace_seconds: float = 0.18


CONFIG = AppConfig()

# Palette used by the M1 interface. Tool positions are clockwise from 12 o'clock.
UI_COLORS = {
    "window": "#EEF1EF",
    "surface": "#FFFFFF",
    "surface_alt": "#F6F8F7",
    "border": "#D9E0DC",
    "ink": "#17211D",
    "muted": "#65736D",
    "accent": "#0F766E",
    "accent_hover": "#0B5D57",
    "accent_soft": "#DDF2EC",
    "warm": "#D97706",
    "danger": "#B45309",
    "camera_panel": "#202622",
    "camera_muted": "#AAB8B1",
    "canvas_surround": "#DDE4E0",
    "wheel_idle": "#35403A",
    "wheel_outline": "#607169",
}

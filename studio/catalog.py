from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from studio.paths import ACCESSORIES_DIR, BACKGROUNDS_DIR


@dataclass(frozen=True)
class BackgroundOption:
    id: str
    name: str
    caption: str
    path: Path


@dataclass(frozen=True)
class AccessoryOption:
    id: str
    name: str
    caption: str
    path: Path
    width_to_eye_distance: float = 2.2
    offset_x_eye_ratio: float = 0.0
    offset_y_eye_ratio: float = 0.0
    decoration_path: Path | None = None
    decoration_width_to_eye_distance: float = 1.0
    decoration_offset_x_eye_ratio: float = 0.0
    decoration_offset_y_eye_ratio: float = 0.0

    def overlay_options(self) -> dict[str, object]:
        options: dict[str, object] = {
            "width_to_eye_distance": self.width_to_eye_distance,
            "offset_x_eye_ratio": self.offset_x_eye_ratio,
            "offset_y_eye_ratio": self.offset_y_eye_ratio,
        }
        if self.decoration_path is not None:
            options.update(
                {
                    "decoration_path": self.decoration_path,
                    "decoration_width_to_eye_distance": (
                        self.decoration_width_to_eye_distance
                    ),
                    "decoration_offset_x_eye_ratio": (
                        self.decoration_offset_x_eye_ratio
                    ),
                    "decoration_offset_y_eye_ratio": (
                        self.decoration_offset_y_eye_ratio
                    ),
                }
            )
        return options


BACKGROUNDS: tuple[BackgroundOption, ...] = (
    BackgroundOption(
        id="studio_room",
        name="摄影棚",
        caption="明亮室内",
        path=BACKGROUNDS_DIR / "studio_room.png",
    ),
    BackgroundOption(
        id="sunset_coast",
        name="海岸日落",
        caption="暖色海景",
        path=BACKGROUNDS_DIR / "sunset_coast.png",
    ),
    BackgroundOption(
        id="garden_cafe",
        name="花园咖啡",
        caption="自然窗景",
        path=BACKGROUNDS_DIR / "garden_cafe.png",
    ),
)

ACCESSORIES: tuple[AccessoryOption, ...] = (
    AccessoryOption(
        id="round",
        name="圆框金属",
        caption="日常清爽",
        path=ACCESSORIES_DIR / "round_glasses.png",
        width_to_eye_distance=2.58,
        offset_y_eye_ratio=0.028,
    ),
    AccessoryOption(
        id="sunglasses",
        name="复古墨镜",
        caption="深色镜片",
        path=ACCESSORIES_DIR / "sun_glasses.png",
        width_to_eye_distance=2.58,
        offset_y_eye_ratio=0.012,
    ),
    AccessoryOption(
        id="cat_eye",
        name="猫系玳瑁",
        caption="手绘猫耳 · 玳瑁大框",
        path=ACCESSORIES_DIR / "cat_eye_glasses.png",
        width_to_eye_distance=2.58,
        offset_y_eye_ratio=0.020,
        decoration_path=ACCESSORIES_DIR / "cat_face_stickers.png",
        decoration_width_to_eye_distance=4.2,
    ),
)

DEFAULT_BACKGROUND_ID = BACKGROUNDS[0].id
DEFAULT_ACCESSORY_ID = ACCESSORIES[0].id
BACKGROUND_IDS = tuple(option.id for option in BACKGROUNDS)
ACCESSORY_IDS = tuple(option.id for option in ACCESSORIES)

if len(set(BACKGROUND_IDS)) != len(BACKGROUND_IDS):
    raise RuntimeError("Background option IDs must be unique")
if len(set(ACCESSORY_IDS)) != len(ACCESSORY_IDS):
    raise RuntimeError("Accessory option IDs must be unique")


def get_background(option_id: str) -> BackgroundOption:
    for option in BACKGROUNDS:
        if option.id == option_id:
            return option
    raise KeyError(f"Unknown background option: {option_id}")


def get_accessory(option_id: str) -> AccessoryOption:
    for option in ACCESSORIES:
        if option.id == option_id:
            return option
    raise KeyError(f"Unknown accessory option: {option_id}")

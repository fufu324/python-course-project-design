from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Iterable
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
    category: str = "glasses"
    width_to_eye_distance: float = 2.2
    offset_x_eye_ratio: float = 0.0
    offset_y_eye_ratio: float = 0.0
    decoration_path: Path | None = None
    decoration_width_to_eye_distance: float = 1.0
    decoration_offset_x_eye_ratio: float = 0.0
    decoration_offset_y_eye_ratio: float = 0.0

    def overlay_options(self) -> dict[str, object]:
        options: dict[str, object] = {
            "category": self.category,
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
    BackgroundOption(
        id="floral_studio",
        name="花艺棚拍",
        caption="暖调花艺布景",
        path=BACKGROUNDS_DIR / "floral_studio.png",
    ),
    BackgroundOption(
        id="pastel_bedroom",
        name="奶油卧室",
        caption="粉蓝手账卧室",
        path=BACKGROUNDS_DIR / "pastel_bedroom.png",
    ),
    BackgroundOption(
        id="coffee_shop",
        name="巷口咖啡",
        caption="绿藤街角小店",
        path=BACKGROUNDS_DIR / "coffee_shop.png",
    ),
    BackgroundOption(
        id="cozy_livingroom",
        name="暖阳客厅",
        caption="绘本风窗边沙发",
        path=BACKGROUNDS_DIR / "cozy_livingroom.png",
    ),
    BackgroundOption(
        id="animal_livingroom",
        name="萌宠客厅",
        caption="一起看书的午后",
        path=BACKGROUNDS_DIR / "animal_livingroom.png",
    ),
    BackgroundOption(
        id="cream_backdrop",
        name="奶油棚景",
        caption="极简柔光背景板",
        path=BACKGROUNDS_DIR / "cream_backdrop.png",
    ),
)

ACCESSORY_CATEGORIES = ("glasses", "hat", "sticker")
ACCESSORY_DRAW_ORDER = ("hat", "sticker", "glasses")
ACCESSORY_CATEGORY_LABELS: dict[str, str] = {
    "glasses": "眼镜",
    "hat": "帽子",
    "sticker": "贴纸",
}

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
    AccessoryOption(
        id="aviator",
        category="glasses",
        name="金丝飞行员",
        caption="双梁 · 茶色渐变镜片",
        path=ACCESSORIES_DIR / "aviator_glasses.png",
        width_to_eye_distance=2.58,
        offset_y_eye_ratio=0.014,
    ),
    AccessoryOption(
        id="party_hat",
        category="hat",
        name="派对尖帽",
        caption="珊瑚条纹 · 绒球",
        path=ACCESSORIES_DIR / "party_hat.png",
        width_to_eye_distance=5.0,
        offset_y_eye_ratio=-2.72,
    ),
    AccessoryOption(
        id="beret",
        category="hat",
        name="画家贝雷",
        caption="青绿帽身 · 暖色帽边",
        path=ACCESSORIES_DIR / "beret_hat.png",
        width_to_eye_distance=5.0,
        offset_y_eye_ratio=-1.98,
    ),
    AccessoryOption(
        id="sparkle",
        category="sticker",
        name="星芒花环",
        caption="环绕脸部的星点贴纸",
        path=ACCESSORIES_DIR / "sparkle_sticker.png",
        width_to_eye_distance=4.7,
        offset_y_eye_ratio=0.08,
    ),
    AccessoryOption(
        id="floral",
        category="sticker",
        name="春日花环",
        caption="原创花叶头饰贴纸",
        path=ACCESSORIES_DIR / "floral_sticker.png",
        width_to_eye_distance=4.5,
        offset_y_eye_ratio=-0.02,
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


def accessories_for_category(category: str) -> tuple[AccessoryOption, ...]:
    if category not in ACCESSORY_CATEGORY_LABELS:
        raise KeyError(f"Unknown accessory category: {category}")
    return tuple(option for option in ACCESSORIES if option.category == category)


def order_accessory_ids_for_draw(option_ids: Iterable[str]) -> tuple[str, ...]:
    """Draw hats first, stickers second, and glasses last within each person."""
    unique_ids = tuple(dict.fromkeys(option_ids))
    priority = {
        category: index for index, category in enumerate(ACCESSORY_DRAW_ORDER)
    }
    fallback_priority = len(priority)

    def sort_key(option_id: str) -> int:
        try:
            category = get_accessory(option_id).category
        except KeyError:
            return fallback_priority
        return priority.get(category, fallback_priority)

    return tuple(sorted(unique_ids, key=sort_key))

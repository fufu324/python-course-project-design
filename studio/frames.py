from __future__ import annotations

import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from studio.paths import COLLAGES_DIR, FRAMES_DIR

MIN_OPENING_ALPHA = 24
MIN_OPENING_AREA_RATIO = 0.02
DEFAULT_OUTPUT_LONG_EDGE = 1600
EMPTY_OPENING_COLOR = (255, 241, 245, 255)


class FrameAssetError(RuntimeError):
    """Raised when a frame asset or its transparent openings are invalid."""


class FramedPhotoSaveError(RuntimeError):
    """Raised when a finished framed photo cannot be saved."""


@dataclass(frozen=True)
class FrameType:
    id: str
    name_cn: str
    name_en: str
    cols: int
    rows: int

    @property
    def slot_count(self) -> int:
        return self.cols * self.rows


@dataclass(frozen=True)
class FrameStyle:
    id: str
    type_id: str
    name_cn: str
    name_en: str
    path: Path


@dataclass(frozen=True)
class FrameOpening:
    """One transparent photo window in source-image pixels."""

    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True)
class FrameArt:
    image: Image.Image
    openings: tuple[FrameOpening, ...]
    hole_mask: Image.Image


FRAME_TYPES: tuple[FrameType, ...] = (
    FrameType("solo", "单格", "SOLO", 1, 1),
    FrameType("duo", "双格", "DUO", 2, 1),
    FrameType("trio", "三格", "TRIO", 1, 3),
    FrameType("quad", "四格", "QUAD", 2, 2),
    FrameType("multi", "八格", "MULTI", 2, 4),
)

FRAME_STYLES: tuple[FrameStyle, ...] = (
    FrameStyle("pals", "solo", "萌宠", "PALS", FRAMES_DIR / "solo" / "pals.png"),
    FrameStyle("sweet", "solo", "甜心", "SWEET", FRAMES_DIR / "solo" / "sweet.png"),
    FrameStyle("snap", "solo", "简拍", "SNAP", FRAMES_DIR / "solo" / "snap.png"),
    FrameStyle("post", "solo", "动态", "POST", FRAMES_DIR / "solo" / "post.png"),
    FrameStyle("bunny", "solo", "兔兔", "BUNNY", FRAMES_DIR / "solo" / "bunny.png"),
    FrameStyle("starry", "solo", "星愿", "STARRY", FRAMES_DIR / "solo" / "starry.png"),
    FrameStyle("moba", "solo", "手账", "MOBA", FRAMES_DIR / "solo" / "moba.png"),
    FrameStyle("tape", "duo", "拍立得", "TAPE", FRAMES_DIR / "duo" / "tape.png"),
    FrameStyle("cherry", "duo", "樱桃", "CHERRY", FRAMES_DIR / "duo" / "cherry.png"),
    FrameStyle("soda", "duo", "汽水", "SODA", FRAMES_DIR / "duo" / "soda.png"),
    FrameStyle("sky", "trio", "晴空", "SKY", FRAMES_DIR / "trio" / "sky.png"),
    FrameStyle("lace", "trio", "蕾丝", "LACE", FRAMES_DIR / "trio" / "lace.png"),
    FrameStyle("doodle", "trio", "手绘", "DOODLE", FRAMES_DIR / "trio" / "doodle.png"),
    FrameStyle("lover", "trio", "情书", "LOVER", FRAMES_DIR / "trio" / "lover.png"),
    FrameStyle("denim", "trio", "牛仔", "DENIM", FRAMES_DIR / "trio" / "denim.png"),
    FrameStyle("collage", "trio", "拼贴", "COLLAGE", FRAMES_DIR / "trio" / "collage.png"),
    FrameStyle("film", "quad", "胶片", "FILM", FRAMES_DIR / "quad" / "film.png"),
    FrameStyle("bow", "quad", "蝴蝶结", "BOW", FRAMES_DIR / "quad" / "bow.png"),
    FrameStyle("garden", "quad", "花园", "GARDEN", FRAMES_DIR / "quad" / "garden.png"),
    FrameStyle("happy", "multi", "晴日", "HAPPY", FRAMES_DIR / "multi" / "happy.png"),
    FrameStyle("berry", "multi", "草莓", "BERRY", FRAMES_DIR / "multi" / "berry.png"),
    FrameStyle("cloud", "multi", "云朵", "CLOUD", FRAMES_DIR / "multi" / "cloud.png"),
)

_FRAME_TYPES_BY_ID = {item.id: item for item in FRAME_TYPES}
_FRAME_STYLES_BY_ID = {item.id: item for item in FRAME_STYLES}


def get_frame_type(type_id: str) -> FrameType:
    try:
        return _FRAME_TYPES_BY_ID[type_id]
    except KeyError as exc:
        raise KeyError(f"Unknown frame type: {type_id}") from exc


def get_frame_style(style_id: str) -> FrameStyle:
    try:
        return _FRAME_STYLES_BY_ID[style_id]
    except KeyError as exc:
        raise KeyError(f"Unknown frame style: {style_id}") from exc


def styles_for_type(type_id: str) -> tuple[FrameStyle, ...]:
    get_frame_type(type_id)
    return tuple(style for style in FRAME_STYLES if style.type_id == type_id)


def _detect_openings(
    image: Image.Image,
    expected_count: int,
) -> tuple[tuple[FrameOpening, ...], Image.Image]:
    alpha = np.asarray(image.getchannel("A"), dtype=np.uint8)
    height, width = alpha.shape
    candidate_mask = (alpha < MIN_OPENING_ALPHA).astype(np.uint8)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        candidate_mask,
        connectivity=8,
    )
    minimum_area = max(64, int(alpha.size * MIN_OPENING_AREA_RATIO))
    components: list[tuple[int, FrameOpening]] = []
    for label in range(1, count):
        x, y, component_width, component_height, area = (
            int(value) for value in stats[label]
        )
        if area < minimum_area:
            continue
        if component_width < width * 0.04 or component_height < height * 0.04:
            continue
        if x <= 1 or y <= 1 or x + component_width >= width - 1:
            continue
        if y + component_height >= height - 1:
            continue
        components.append(
            (
                label,
                FrameOpening(x, y, component_width, component_height),
            )
        )

    components.sort(
        key=lambda item: (
            item[1].y + item[1].height / 2,
            item[1].x + item[1].width / 2,
        )
    )
    if len(components) != expected_count:
        raise FrameAssetError(
            f"Frame has {len(components)} photo openings; expected {expected_count}."
        )

    hole_pixels = np.zeros_like(alpha, dtype=np.uint8)
    openings: list[FrameOpening] = []
    for label, opening in components:
        hole_pixels[labels == label] = 255
        openings.append(opening)
    return tuple(openings), Image.fromarray(hole_pixels, mode="L")


@lru_cache(maxsize=None)
def load_frame_art(style_id: str) -> FrameArt:
    style = get_frame_style(style_id)
    frame_type = get_frame_type(style.type_id)
    try:
        with Image.open(style.path) as source:
            image = source.convert("RGBA")
    except (OSError, ValueError) as exc:
        raise FrameAssetError(f"Cannot read frame asset: {style.path}") from exc
    if image.width <= 0 or image.height <= 0:
        raise FrameAssetError(f"Frame asset is empty: {style.path}")
    openings, hole_mask = _detect_openings(image, frame_type.slot_count)
    return FrameArt(image=image, openings=openings, hole_mask=hole_mask)


@lru_cache(maxsize=None)
def frame_content_box(style_id: str) -> tuple[int, int, int, int]:
    """Return the alpha bounding box of a frame, trimming outer padding."""
    art = load_frame_art(style_id)
    box = art.image.getchannel("A").getbbox()
    if box is None:
        return (0, 0, art.image.width, art.image.height)
    return box


@lru_cache(maxsize=64)
def trimmed_frame_art(style_id: str) -> Image.Image:
    """Return frame artwork cropped to visible content for previews and output."""
    art = load_frame_art(style_id)
    return art.image.crop(frame_content_box(style_id))


@lru_cache(maxsize=128)
def resized_frame_art(
    style_id: str,
    size: tuple[int, int],
) -> tuple[Image.Image, Image.Image]:
    width, height = int(size[0]), int(size[1])
    if width <= 0 or height <= 0:
        raise ValueError("Frame display size must be positive.")
    art = load_frame_art(style_id)
    frame = art.image.resize((width, height), Image.Resampling.LANCZOS)
    hole_mask = art.hole_mask.resize((width, height), Image.Resampling.LANCZOS)
    return frame, hole_mask


def cover_image(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    width, height = int(size[0]), int(size[1])
    if width <= 0 or height <= 0:
        raise ValueError("Image size must be positive.")
    return ImageOpsFit.fit(
        image.convert("RGBA"),
        (width, height),
        method=Image.Resampling.LANCZOS,
    )


class ImageOpsFit:
    """Small local wrapper so frame compositing has one resampling policy."""

    @staticmethod
    def fit(
        image: Image.Image,
        size: tuple[int, int],
        *,
        method: Image.Resampling = Image.Resampling.LANCZOS,
    ) -> Image.Image:
        target_width, target_height = size
        scale = max(target_width / image.width, target_height / image.height)
        resized_width = max(target_width, int(round(image.width * scale)))
        resized_height = max(target_height, int(round(image.height * scale)))
        resized = image.resize((resized_width, resized_height), method)
        left = max(0, (resized_width - target_width) // 2)
        top = max(0, (resized_height - target_height) // 2)
        return resized.crop(
            (left, top, left + target_width, top + target_height)
        )


def scaled_opening_box(
    opening: FrameOpening,
    source_size: tuple[int, int],
    target_size: tuple[int, int],
) -> tuple[int, int, int, int]:
    source_width, source_height = source_size
    target_width, target_height = target_size
    x0 = int(round(opening.x * target_width / source_width))
    y0 = int(round(opening.y * target_height / source_height))
    x1 = int(round((opening.x + opening.width) * target_width / source_width))
    y1 = int(round((opening.y + opening.height) * target_height / source_height))
    return x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)


@lru_cache(maxsize=256)
def _resized_trimmed_frame(style_id: str, target_size: tuple[int, int]) -> Image.Image:
    return trimmed_frame_art(style_id).resize(
        target_size, Image.Resampling.LANCZOS
    )


def render_framed_photo(
    style_id: str,
    photos: Sequence[Image.Image | None],
    *,
    target_long_edge: int | None = DEFAULT_OUTPUT_LONG_EDGE,
) -> Image.Image:
    """Return the frame over slot photos, with transparency outside the frame.

    Each photo is independently center-cropped to fill its transparent opening.
    The frame artwork is always drawn on top, so borders and decorations stay
    pixel-aligned with the selected style.
    """
    art = load_frame_art(style_id)
    style = get_frame_style(style_id)
    expected = get_frame_type(style.type_id).slot_count
    photo_list = list(photos)
    if len(photo_list) != expected:
        raise ValueError(
            f"Frame {style_id} needs {expected} photos; received {len(photo_list)}."
        )
    if target_long_edge is not None:
        if (
            isinstance(target_long_edge, bool)
            or not isinstance(target_long_edge, int)
            or target_long_edge <= 0
        ):
            raise ValueError("target_long_edge must be a positive integer or None.")
        content_box = frame_content_box(style_id)
        content_width = content_box[2] - content_box[0]
        content_height = content_box[3] - content_box[1]
        scale = target_long_edge / max(content_width, content_height)
        target_size = (
            max(1, int(round(content_width * scale))),
            max(1, int(round(content_height * scale))),
        )
    else:
        content_box = frame_content_box(style_id)
        target_size = (
            content_box[2] - content_box[0],
            content_box[3] - content_box[1],
        )
    content_size = (
        content_box[2] - content_box[0],
        content_box[3] - content_box[1],
    )
    frame = _resized_trimmed_frame(style_id, target_size)
    canvas = Image.new("RGBA", target_size, (0, 0, 0, 0))
    for opening, photo in zip(art.openings, photo_list):
        shifted = FrameOpening(
            opening.x - content_box[0],
            opening.y - content_box[1],
            opening.width,
            opening.height,
        )
        left, top, right, bottom = scaled_opening_box(
            shifted,
            content_size,
            target_size,
        )
        size = (right - left, bottom - top)
        if photo is None:
            tile = Image.new("RGBA", size, EMPTY_OPENING_COLOR)
        else:
            if not isinstance(photo, Image.Image) or photo.width <= 0 or photo.height <= 0:
                raise ValueError("Every frame photo must be a non-empty PIL image.")
            tile = cover_image(photo, size)
        canvas.paste(tile, (left, top))
    canvas.alpha_composite(frame, (0, 0))
    return canvas


def flatten_framed_photo(
    image: Image.Image,
    *,
    matte_color: tuple[int, int, int, int] = (255, 247, 243, 255),
) -> Image.Image:
    matte = Image.new("RGBA", image.size, matte_color)
    matte.alpha_composite(image.convert("RGBA"), (0, 0))
    return matte.convert("RGB")


class FramedPhotoStore:
    """Atomically save finished framed photos as uniquely named PNG files."""

    def __init__(self, directory: Path = COLLAGES_DIR) -> None:
        self.directory = Path(directory)

    def ensure_directory(self) -> Path:
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise FramedPhotoSaveError(f"Cannot create framed photo directory: {exc}") from exc
        return self.directory

    def save(
        self,
        image: Image.Image,
        *,
        created_at: datetime | None = None,
    ) -> Path:
        if not isinstance(image, Image.Image) or image.width <= 0 or image.height <= 0:
            raise FramedPhotoSaveError("Framed photo image is empty.")
        directory = self.ensure_directory()
        timestamp = created_at or datetime.now()
        base_name = timestamp.strftime("framed_%Y%m%d_%H%M%S_%f")
        target = directory / f"{base_name}.png"
        suffix = 2
        while target.exists():
            target = directory / f"{base_name}_{suffix}.png"
            suffix += 1
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=".framed-",
                suffix=".tmp",
                dir=directory,
                delete=False,
            ) as handle:
                image.convert("RGB").save(handle, format="PNG", optimize=True)
                temp_path = Path(handle.name)
            os.replace(temp_path, target)
            temp_path = None
            return target
        except (OSError, ValueError) as exc:
            raise FramedPhotoSaveError(f"Framed photo save failed: {exc}") from exc
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink(missing_ok=True)

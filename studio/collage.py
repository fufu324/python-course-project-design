from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from PIL import Image

from studio.paths import COLLAGE_TEMPLATES_DIR, COLLAGES_DIR

MIN_ZOOM = 1.0
MAX_ZOOM = 4.0
ZOOM_STEP = 0.1
COLLAGE_OUTPUT_SCALE = 3
EMPTY_SLOT_COLOR = (232, 238, 234)


@dataclass(frozen=True)
class CollageOpening:
    """A transparent photo window inside a collage template, in template pixels."""

    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True)
class CollageTemplate:
    id: str
    name: str
    caption: str
    path: Path
    size: tuple[int, int]
    openings: tuple[CollageOpening, ...]


@dataclass(frozen=True)
class CollageView:
    """Framing state for one photo inside one opening of a template."""

    zoom: float = MIN_ZOOM
    pan_x: float = 0.0
    pan_y: float = 0.0


COLLAGE_TEMPLATES: tuple[CollageTemplate, ...] = (
    CollageTemplate(
        id="quad_2x2",
        name="四格拼贴",
        caption="2×2 方形四格",
        path=COLLAGE_TEMPLATES_DIR / "quad_2x2.png",
        size=(562, 838),
        openings=(
            CollageOpening(40, 93, 234, 322),
            CollageOpening(282, 93, 234, 322),
            CollageOpening(40, 464, 234, 323),
            CollageOpening(282, 464, 234, 323),
        ),
    ),
    CollageTemplate(
        id="strip_4",
        name="竖条四格",
        caption="纵向条漫四格",
        path=COLLAGE_TEMPLATES_DIR / "strip_4.png",
        size=(281, 838),
        openings=(
            CollageOpening(30, 50, 224, 181),
            CollageOpening(30, 238, 224, 180),
            CollageOpening(30, 425, 224, 180),
            CollageOpening(30, 613, 224, 180),
        ),
    ),
    CollageTemplate(
        id="duo_landscape",
        name="双格横版",
        caption="横向并排两格",
        path=COLLAGE_TEMPLATES_DIR / "duo_landscape.png",
        size=(463, 297),
        openings=(
            CollageOpening(27, 48, 201, 214),
            CollageOpening(235, 48, 201, 214),
        ),
    ),
)

_TEMPLATES_BY_ID = {template.id: template for template in COLLAGE_TEMPLATES}
MAX_COLLAGE_SLOTS = max(len(template.openings) for template in COLLAGE_TEMPLATES)


class CollageSaveError(RuntimeError):
    """Raised when a rendered collage cannot be written as a PNG."""


def get_collage_template(template_id: str) -> CollageTemplate:
    try:
        return _TEMPLATES_BY_ID[template_id]
    except KeyError as exc:
        raise KeyError(f"Unknown collage template: {template_id}") from exc


def _finite_number(value: object, fallback: float) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return fallback
    return number if math.isfinite(number) else fallback


def _cover_scale(opening: CollageOpening, photo_size: tuple[int, int]) -> float:
    photo_width, photo_height = photo_size
    if photo_width <= 0 or photo_height <= 0:
        raise ValueError("照片尺寸必须为正数")
    return max(opening.width / photo_width, opening.height / photo_height)


def _clamped_zoom(zoom: object) -> float:
    value = _finite_number(zoom, MIN_ZOOM)
    return min(MAX_ZOOM, max(MIN_ZOOM, value))


def opening_pan_limits(
    opening: CollageOpening,
    photo_size: tuple[int, int],
    zoom: float,
) -> tuple[float, float]:
    """Return pan limits for one opening in template pixels."""
    photo_width, photo_height = int(photo_size[0]), int(photo_size[1])
    if photo_width <= 0 or photo_height <= 0:
        raise ValueError("照片尺寸必须为正数")
    if opening.width <= 0 or opening.height <= 0:
        raise ValueError("拼贴开窗尺寸必须为正数")
    clamped_zoom = _clamped_zoom(zoom)
    scale = _cover_scale(opening, (photo_width, photo_height)) * clamped_zoom
    return (
        max(0.0, (photo_width * scale - opening.width) / 2.0),
        max(0.0, (photo_height * scale - opening.height) / 2.0),
    )


def pan_limits(
    photo_size: tuple[int, int],
    template: CollageTemplate,
    zoom: float,
) -> tuple[float, float]:
    """Return the maximum horizontal and vertical pan in template pixels.

    Every opening uses the same pan offset, so the tightest opening limits the
    shared range. The photo always covers every opening for zoom >= 1.
    """
    photo_width, photo_height = int(photo_size[0]), int(photo_size[1])
    if photo_width <= 0 or photo_height <= 0:
        raise ValueError("照片尺寸必须为正数")
    if not template.openings:
        return (0.0, 0.0)
    clamped_zoom = min(MAX_ZOOM, max(MIN_ZOOM, _finite_number(zoom, MIN_ZOOM)))
    limit_x = math.inf
    limit_y = math.inf
    for opening in template.openings:
        scale = _cover_scale(opening, (photo_width, photo_height)) * clamped_zoom
        limit_x = min(
            limit_x,
            max(0.0, (photo_width * scale - opening.width) / 2.0),
        )
        limit_y = min(
            limit_y,
            max(0.0, (photo_height * scale - opening.height) / 2.0),
        )
    return (max(0.0, float(limit_x)), max(0.0, float(limit_y)))


def clamp_view(
    view: CollageView,
    photo_size: tuple[int, int],
    template: CollageTemplate,
) -> CollageView:
    """Clamp zoom and pan so no opening ever shows an empty gap."""
    zoom = _finite_number(view.zoom, MIN_ZOOM)
    zoom = min(MAX_ZOOM, max(MIN_ZOOM, zoom))
    limit_x, limit_y = pan_limits(photo_size, template, zoom)
    pan_x = min(limit_x, max(-limit_x, _finite_number(view.pan_x, 0.0)))
    pan_y = min(limit_y, max(-limit_y, _finite_number(view.pan_y, 0.0)))
    return CollageView(zoom=zoom, pan_x=pan_x, pan_y=pan_y)


def clamp_opening_view(
    view: CollageView,
    photo_size: tuple[int, int],
    opening: CollageOpening,
) -> CollageView:
    """Clamp zoom and pan so one photo never leaves its opening exposed."""
    zoom = _clamped_zoom(view.zoom)
    limit_x, limit_y = opening_pan_limits(opening, photo_size, zoom)
    pan_x = min(limit_x, max(-limit_x, _finite_number(view.pan_x, 0.0)))
    pan_y = min(limit_y, max(-limit_y, _finite_number(view.pan_y, 0.0)))
    return CollageView(zoom=zoom, pan_x=pan_x, pan_y=pan_y)


def collage_slot_at_point(
    template: CollageTemplate,
    x: float,
    y: float,
) -> int | None:
    """Return the opening index containing a template-space point."""
    if not math.isfinite(x) or not math.isfinite(y):
        return None
    for index, opening in enumerate(template.openings):
        if (
            opening.x <= x < opening.x + opening.width
            and opening.y <= y < opening.y + opening.height
        ):
            return index
    return None


@lru_cache(maxsize=None)
def _load_template_image(template: CollageTemplate) -> Image.Image:
    try:
        with Image.open(template.path) as source:
            return source.convert("RGBA")
    except (OSError, ValueError) as exc:
        raise OSError(f"无法读取拼贴模板 {template.path.name}：{exc}") from exc


@lru_cache(maxsize=None)
def _load_render_template_image(
    template: CollageTemplate,
    output_scale: int,
) -> Image.Image:
    template_image = _load_template_image(template)
    if output_scale == 1:
        return template_image
    return template_image.resize(
        (
            template_image.width * output_scale,
            template_image.height * output_scale,
        ),
        Image.Resampling.LANCZOS,
    )


def _validate_openings(
    template: CollageTemplate,
    width: int,
    height: int,
) -> None:
    for opening in template.openings:
        if (
            opening.width <= 0
            or opening.height <= 0
            or opening.x < 0
            or opening.y < 0
            or opening.x + opening.width > width
            or opening.y + opening.height > height
        ):
            raise ValueError(f"拼贴模板 {template.id} 的开窗超出模板范围")


def _render_opening_tile(
    source: Image.Image,
    opening: CollageOpening,
    view: CollageView,
    output_scale: int,
) -> Image.Image:
    clamped = clamp_opening_view(view, source.size, opening)
    scale = _cover_scale(opening, source.size) * clamped.zoom
    crop_width = opening.width / scale
    crop_height = opening.height / scale
    left = (source.width - crop_width) / 2.0 - clamped.pan_x / scale
    top = (source.height - crop_height) / 2.0 - clamped.pan_y / scale
    left = min(max(0.0, left), max(0.0, source.width - crop_width))
    top = min(max(0.0, top), max(0.0, source.height - crop_height))
    return source.transform(
        (opening.width * output_scale, opening.height * output_scale),
        Image.Transform.AFFINE,
        (
            1.0 / (scale * output_scale),
            0.0,
            left,
            0.0,
            1.0 / (scale * output_scale),
            top,
        ),
        resample=Image.Resampling.BICUBIC,
    )


def render_collage_slots(
    photos: Sequence[Image.Image | None],
    template: CollageTemplate,
    views: Sequence[CollageView],
    *,
    output_scale: int = 1,
) -> Image.Image:
    """Compose independent photos and views into every opening of a template."""
    photo_list = list(photos)
    view_list = list(views)
    if len(photo_list) != len(template.openings):
        raise ValueError("拼贴照片数量与模板槽位数量不一致")
    if len(view_list) != len(template.openings):
        raise ValueError("拼贴取景数量与模板槽位数量不一致")
    if (
        isinstance(output_scale, bool)
        or not isinstance(output_scale, int)
        or output_scale <= 0
    ):
        raise ValueError("拼贴输出倍率必须为正整数")

    template_image = _load_template_image(template)
    width, height = template_image.size
    if (width, height) != template.size:
        raise ValueError(f"拼贴模板 {template.id} 的尺寸与配置不一致")
    _validate_openings(template, width, height)

    render_width = width * output_scale
    render_height = height * output_scale
    canvas = Image.new(
        "RGBA",
        (render_width, render_height),
        (*EMPTY_SLOT_COLOR, 255),
    )
    for opening, photo, view in zip(template.openings, photo_list, view_list):
        if photo is None:
            continue
        if not isinstance(photo, Image.Image) or photo.width <= 0 or photo.height <= 0:
            raise ValueError("照片无效，无法生成拼贴")
        source = photo if photo.mode == "RGB" else photo.convert("RGB")
        tile = _render_opening_tile(source, opening, view, output_scale)
        canvas.paste(
            tile,
            (opening.x * output_scale, opening.y * output_scale),
        )

    render_template = _load_render_template_image(template, output_scale)
    return Image.alpha_composite(canvas, render_template).convert("RGB")


def render_collage(
    photo: Image.Image,
    template: CollageTemplate,
    view: CollageView,
    *,
    output_scale: int = 1,
) -> Image.Image:
    """Compose one photo into every opening, preserving the legacy API."""
    if not isinstance(photo, Image.Image) or photo.width <= 0 or photo.height <= 0:
        raise ValueError("照片无效，无法生成拼贴")
    slot_count = len(template.openings)
    return render_collage_slots(
        [photo] * slot_count,
        template,
        [view] * slot_count,
        output_scale=output_scale,
    )


class CollageStore:
    """Save rendered collages as uniquely named PNG files."""

    def __init__(self, directory: Path = COLLAGES_DIR) -> None:
        self.directory = Path(directory)

    def ensure_directory(self) -> Path:
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise CollageSaveError(f"无法创建拼贴保存目录：{exc}") from exc
        return self.directory

    def list_collages(self, *, limit: int | None = 24) -> list[Path]:
        if limit is not None:
            limit = int(limit)
            if limit <= 0:
                return []
        try:
            collages = [
                path
                for path in self.directory.glob("collage_*.png")
                if path.is_file() and path.suffix.lower() == ".png"
            ]
        except OSError:
            return []
        collages.sort(key=lambda path: path.name, reverse=True)
        return collages if limit is None else collages[:limit]

    def save(
        self,
        image: Image.Image,
        *,
        created_at: datetime | None = None,
    ) -> Path:
        if not isinstance(image, Image.Image) or image.width <= 0 or image.height <= 0:
            raise CollageSaveError("拼贴图片无效，无法保存。")
        directory = self.ensure_directory()
        timestamp = created_at or datetime.now()
        base_name = timestamp.strftime("collage_%Y%m%d_%H%M%S_%f")
        rgb = image.convert("RGB")

        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=".collage-",
                suffix=".tmp",
                dir=directory,
                delete=False,
            ) as temp_file:
                rgb.save(temp_file, format="PNG", optimize=True)
                temp_path = Path(temp_file.name)

            target = directory / f"{base_name}.png"
            suffix = 2
            while target.exists():
                target = directory / f"{base_name}_{suffix}.png"
                suffix += 1
            os.replace(temp_path, target)
            temp_path = None
            return target
        except (OSError, ValueError) as exc:
            raise CollageSaveError(f"拼贴保存失败：{exc}") from exc
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink(missing_ok=True)

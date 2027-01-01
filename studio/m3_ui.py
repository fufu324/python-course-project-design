from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Sequence

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

import cv2
import numpy as np

from studio.catalog import ACCESSORIES, BACKGROUNDS, get_accessory, get_background
from studio.collage import COLLAGE_TEMPLATES, MAX_ZOOM, MIN_ZOOM, CollageTemplate
from studio.frames import (
    FRAME_TYPES,
    FrameOpening,
    FrameStyle,
    FrameType,
    cover_image,
    frame_content_box,
    get_frame_style,
    get_frame_type,
    load_frame_art,
    render_framed_photo,
    scaled_opening_box,
    styles_for_type,
    trimmed_frame_art,
)
from studio.m3_collage import CollageDraft
from studio.paths import ACCESSORIES_DIR, BACKGROUNDS_DIR, UI_ASSETS_DIR
from studio.settings import AppSettings, active_accessory_ids

WIDTH = 1280
HEIGHT = 902

# Palette shared with the approved visual mockups.
DEEP_ROSE = (167, 71, 96, 255)
TITLE_ROSE = (173, 77, 98, 255)
INK = (131, 83, 94, 255)
INK_DARK = (116, 52, 73, 255)
MUTED = (166, 119, 131, 255)
SOFT_ROSE = (216, 143, 161, 255)
BUTTON_PINK = (237, 147, 164, 255)
BUTTON_HOVER = (247, 169, 184, 255)
BUTTON_PRESSED = (213, 124, 144, 255)
BUTTON_DISABLED = (247, 222, 228, 255)
BUTTON_DISABLED_TEXT = (190, 148, 158, 255)
CARD_BG = (255, 250, 247, 255)
CARD_BORDER = (246, 210, 220, 255)
CARD_HOVER = (234, 158, 178, 255)
PANEL = (255, 218, 226, 205)
PANEL_BORDER = (255, 255, 255, 170)
WHITE = (255, 255, 255, 255)
OK_GREEN = (74, 142, 119, 232)

FONT_SANS = r"C:\Windows\Fonts\msyh.ttc"
FONT_SANS_B = r"C:\Windows\Fonts\msyhbd.ttc"
FONT_SERIF = r"C:\Windows\Fonts\georgiab.ttf"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREVIEW_BOX = (260, 110, 1020, 642)
PREVIEW_SIZE = (760, 532)
GLOBAL_BUTTONS = (("help", 1082), ("sound", 1134), ("close", 1186))
GLOBAL_BUTTON_CY = 70
# Center of back_button.png on the design canvas.
BACK_CENTER = (86, 69)

TYPE_VIEW = (96, 252, 1182, 590)
TYPE_CARD_X = 100
TYPE_CARD_STEP = 288
TYPE_CARD_SIZE = (260, 286)
TYPE_CARD_Y = 276

STYLE_VIEW = (96, 240, 1182, 584)
STYLE_CARD_X = 100
STYLE_CARD_STEP = 314
STYLE_CARD_SIZE = (284, 308)
STYLE_CARD_Y = 256

FADE_X0 = 1110
FADE_X1 = 1182
CARD_PADDING = 22


@dataclass(frozen=True)
class Hotspot:
    id: str
    box: tuple[int, int, int, int]
    enabled: bool = True

    def contains(self, x: int, y: int) -> bool:
        left, top, right, bottom = self.box
        return left <= x <= right and top <= y <= bottom


@dataclass(frozen=True)
class Scene:
    image: Image.Image
    hotspots: tuple[Hotspot, ...]


# ---------------------------------------------------------------------------
# Shared drawing helpers


@lru_cache(maxsize=64)
def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(path, max(8, int(round(size))))
    except OSError:
        try:
            return ImageFont.truetype(FONT_SANS, max(8, int(round(size))))
        except OSError:
            return ImageFont.load_default()


def _sfont(path: str, size: float) -> ImageFont.FreeTypeFont:
    return _font(path, int(round(size)))


def draw_centered_top(
    draw: ImageDraw.ImageDraw,
    text: str,
    cx: float,
    y: float,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int, int],
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    width = bbox[2] - bbox[0]
    draw.text((cx - width / 2 - bbox[0], y - bbox[1]), text, font=font, fill=fill)


def _fit_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_width: int,
    font: ImageFont.FreeTypeFont,
) -> str:
    if draw.textlength(text, font=font) <= max_width:
        return text
    trimmed = text
    while len(trimmed) > 1 and draw.textlength(trimmed + "…", font=font) > max_width:
        trimmed = trimmed[:-1]
    return trimmed + "…"


@lru_cache(maxsize=256)
def rounded_mask(size: tuple[int, int], radius: int) -> Image.Image:
    width, height = int(size[0]), int(size[1])
    radius = max(0, min(int(radius), width // 2, height // 2))
    scale = 2
    mask = Image.new("L", (width * scale, height * scale), 0)
    draw = ImageDraw.Draw(mask)
    if radius <= 0:
        draw.rectangle((0, 0, width * scale - 1, height * scale - 1), fill=255)
    else:
        draw.rounded_rectangle(
            (0, 0, width * scale - 1, height * scale - 1),
            radius=radius * scale,
            fill=255,
        )
    return mask.resize((width, height), Image.Resampling.LANCZOS)


def _alpha_composite_clipped(
    target: Image.Image,
    source: Image.Image,
    xy: tuple[int, int],
) -> None:
    dx, dy = int(xy[0]), int(xy[1])
    sx = sy = 0
    if dx < 0:
        sx = -dx
        dx = 0
    if dy < 0:
        sy = -dy
        dy = 0
    width = min(source.width - sx, target.width - dx)
    height = min(source.height - sy, target.height - dy)
    if width <= 0 or height <= 0:
        return
    target.alpha_composite(source.crop((sx, sy, sx + width, sy + height)), (dx, dy))


def composite_rounded(
    target: Image.Image,
    image: Image.Image,
    xy: tuple[int, int],
    radius: int,
) -> None:
    rounded = image.convert("RGBA")
    alpha = ImageChops.multiply(
        rounded.getchannel("A"),
        rounded_mask(rounded.size, radius),
    )
    rounded.putalpha(alpha)
    _alpha_composite_clipped(target, rounded, xy)


def _soft_shadow(
    target: Image.Image,
    box: tuple[float, float, float, float],
    radius: float,
    *,
    blur: float = 10.0,
    offset: float = 6.0,
    alpha: int = 50,
    color: tuple[int, int, int] = (98, 43, 61),
) -> None:
    left, top, right, bottom = (int(round(value)) for value in box)
    pad = int(round(blur * 3)) + max(0, int(round(offset))) + 2
    width = max(1, right - left)
    height = max(1, bottom - top)
    patch = Image.new("L", (width + pad * 2, height + pad * 2 + max(0, int(round(offset)))), 0)
    draw = ImageDraw.Draw(patch)
    draw.rounded_rectangle(
        (pad, pad + offset, pad + width, pad + height + offset),
        radius=max(0, int(round(radius))),
        fill=max(0, min(255, int(alpha))),
    )
    patch = patch.filter(ImageFilter.GaussianBlur(blur))
    shadow = Image.new("RGBA", patch.size, (*color, 0))
    shadow.putalpha(patch)
    _alpha_composite_clipped(target, shadow, (left - pad, top - pad))


@lru_cache(maxsize=128)
def _asset(path_str: str, size: tuple[int, int] | None = None) -> Image.Image:
    with Image.open(path_str) as source:
        image = source.convert("RGBA")
    if size is not None:
        image = image.resize(size, Image.Resampling.LANCZOS)
    return image


@lru_cache(maxsize=64)
def _photo_thumb(path_str: str, mtime_ns: int, size: tuple[int, int]) -> Image.Image:
    with Image.open(path_str) as source:
        image = source.convert("RGBA")
    return cover_image(image, size)


@lru_cache(maxsize=256)
def _gradient_placeholder(size: tuple[int, int], seed: int = 0) -> Image.Image:
    width, height = size
    image = Image.new("RGB", size)
    pixels = image.load()
    for y in range(height):
        for x in range(width):
            pixels[x, y] = (
                242 + (x * 10 // max(1, width)),
                190 + (y * 26 // max(1, height)),
                205 + (x * 20 // max(1, width)),
            )
    return image.convert("RGBA")


def _fade_mask(size: tuple[int, int]) -> Image.Image:
    width, height = size
    mask = Image.new("L", (width, 1))
    mask.putdata([int(255 * (index / max(1, width - 1)) ** 1.25) for index in range(width)])
    return mask.resize((width, height))


def _apply_right_fade(
    page: Image.Image,
    clean_panel: Image.Image,
    view_y0: int,
    view_y1: int,
    fade_x0: int = FADE_X0,
    fade_x1: int = FADE_X1,
) -> None:
    width = fade_x1 - fade_x0
    height = view_y1 - view_y0
    strip = clean_panel.crop((fade_x0, view_y0, fade_x1, view_y1))
    page.paste(strip, (fade_x0, view_y0), _fade_mask((width, height)))


def _draw_back_hover(page: Image.Image) -> None:
    layer = Image.new("RGBA", page.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    cx, cy = BACK_CENTER
    radius = 43
    draw.ellipse(
        (cx - radius, cy - radius, cx + radius, cy + radius),
        outline=(255, 255, 255, 245), width=4,
    )
    page.alpha_composite(layer)


@lru_cache(maxsize=32)
def _global_button_asset(kind: str, hover: bool, muted: bool = False) -> Image.Image:
    size = 60
    cx = cy = 30
    radius = 22
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    shadow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    sd.ellipse((cx - radius, cy - radius + 4, cx + radius, cy + radius + 4), fill=(108, 47, 65, 48))
    shadow = shadow.filter(ImageFilter.GaussianBlur(5))
    canvas.alpha_composite(shadow)

    layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    fill = (255, 252, 250, 255) if hover else (255, 250, 247, 255)
    outline = DEEP_ROSE if hover else (239, 190, 202, 200)
    draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=fill, outline=outline, width=3 if hover else 2)

    icon_color = (179, 66, 91, 255)
    if kind == "help":
        draw.text((cx, cy + 1), "?", font=_sfont(FONT_SERIF, radius * 1.35), fill=icon_color, anchor="mm")
    elif kind == "sound":
        points = [
            (cx - 10, cy - 4),
            (cx - 4, cy - 4),
            (cx + 3, cy - 10),
            (cx + 3, cy + 10),
            (cx - 4, cy + 4),
            (cx - 10, cy + 4),
        ]
        draw.polygon(points, fill=icon_color)
        draw.arc((cx + 2, cy - 8, cx + 14, cy + 8), start=-46, end=46, fill=icon_color, width=2)
        draw.arc((cx + 3, cy - 12, cx + 20, cy + 12), start=-42, end=42, fill=icon_color, width=2)
        if muted:
            draw.line((cx - 9, cy + 9, cx + 10, cy - 9), fill=(255, 250, 247, 255), width=5)
            draw.line((cx - 9, cy + 9, cx + 10, cy - 9), fill=icon_color, width=3)
    else:
        draw.line((cx - 7, cy - 7, cx + 7, cy + 7), fill=icon_color, width=3)
        draw.line((cx + 7, cy - 7, cx - 7, cy + 7), fill=icon_color, width=3)
    canvas.alpha_composite(layer)
    return canvas


def _draw_global_buttons(page: Image.Image, hover: str | None, sound_enabled: bool) -> None:
    for kind, cx in GLOBAL_BUTTONS:
        hotspot_id = f"global_{kind}"
        asset = _global_button_asset(kind, hover == hotspot_id, not sound_enabled)
        _alpha_composite_clipped(page, asset, (cx - 30, GLOBAL_BUTTON_CY - 30))


def _global_hotspots() -> list[Hotspot]:
    return [
        Hotspot(f"global_{kind}", (cx - 27, GLOBAL_BUTTON_CY - 27, cx + 27, GLOBAL_BUTTON_CY + 27))
        for kind, cx in GLOBAL_BUTTONS
    ]


def _back_hotspot() -> Hotspot:
    cx, cy = BACK_CENTER
    return Hotspot("global_back", (cx - 40, cy - 40, cx + 40, cy + 40))


# ---------------------------------------------------------------------------
# Home and guide


@lru_cache(maxsize=1)
def _home_base() -> Image.Image:
    return _asset(str(UI_ASSETS_DIR / "home.jpg"), (WIDTH, HEIGHT))


@lru_cache(maxsize=1)
def _guide_base() -> Image.Image:
    page = _asset(str(UI_ASSETS_DIR / "guide.png"), (WIDTH, HEIGHT)).copy()
    # Keep the artwork and draw the current instructions as editable text.
    draw = ImageDraw.Draw(page)
    for y, lines in (
        (295, ("选相框 → 拍照 → 查看成品 → 趣味拼贴（可选）",)),
        (650, ("单张重拍只替换选中的照片，整组重拍会清空所有拍摄格。",
               "拼贴时先点格子，再选照片。拖动取景，滚轮或滑杆缩放。",
               "填满后保存拼贴，按 Esc 返回。")),
    ):
        draw.rectangle((362, y - 13, 950, y + 25 * len(lines) - 12), fill=page.getpixel((364, y)))
        for i, line in enumerate(lines):
            draw.text((656, y + 25 * i), line, font=_font(FONT_SANS, 16), fill=INK_DARK, anchor="mm")
    return page


def build_home_scene(
    *,
    hover: str | None = None,
    sound_enabled: bool = True,
) -> Scene:
    page = _home_base().copy()
    _draw_global_buttons(page, hover, sound_enabled)
    if hover == "home_start":
        layer = Image.new("RGBA", page.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        draw.rounded_rectangle(
            (414, 733, 854, 857),
            radius=62,
            outline=(255, 255, 255, 235),
            width=4,
        )
        page.alpha_composite(layer)
    hotspots = [
        Hotspot("home_start", (405, 725, 865, 865)),
        *_global_hotspots(),
    ]
    return Scene(page, tuple(hotspots))


def build_guide_scene(*, hover: str | None = None) -> Scene:
    page = _guide_base().copy()
    if hover == "guide_back":
        layer = Image.new("RGBA", page.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        draw.ellipse((34, 26, 122, 114), outline=(255, 255, 255, 245), width=4)
        page.alpha_composite(layer)
    elif hover == "guide_ack":
        layer = Image.new("RGBA", page.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        draw.rounded_rectangle(
            (1034, 552, 1188, 788),
            radius=30,
            fill=(255, 255, 255, 42),
            outline=(255, 255, 255, 225),
            width=3,
        )
        page.alpha_composite(layer)
    hotspots = [
        Hotspot("guide_back", (26, 18, 130, 122)),
        Hotspot("guide_ack", (1034, 548, 1188, 792)),
    ]
    return Scene(page, tuple(hotspots))


# ---------------------------------------------------------------------------
# Frame selection pages


@lru_cache(maxsize=8)
def _frame_page_shell(title: str) -> Image.Image:
    page = _asset(str(UI_ASSETS_DIR / "page_base.png"), (WIDTH, HEIGHT)).copy()
    back = _asset(str(UI_ASSETS_DIR / "back_button.png"), (WIDTH, HEIGHT))
    page.alpha_composite(back)

    panel = Image.new("RGBA", page.size, (0, 0, 0, 0))
    pd = ImageDraw.Draw(panel)
    pd.rounded_rectangle((78, 156, 1202, 794), radius=28, fill=PANEL, outline=PANEL_BORDER, width=2)
    page.alpha_composite(panel)

    draw = ImageDraw.Draw(page)
    draw_centered_top(draw, title, 640, 50, _sfont(FONT_SERIF, 50), TITLE_ROSE)
    return page


def _draw_grid_icon(
    draw: ImageDraw.ImageDraw,
    cx: float,
    top: float,
    cols: int,
    rows: int,
    scale: float = 1.0,
) -> None:
    iw = 150 * scale
    if cols == 1 and rows == 3:
        iw = 74 * scale
    ih = 122 * scale
    ix = cx - iw / 2
    iy = top
    radius = 14 * scale
    draw.rounded_rectangle(
        (ix, iy, ix + iw, iy + ih),
        radius=radius,
        fill=(255, 243, 246, 255),
        outline=SOFT_ROSE,
        width=max(2, int(round(3 * scale))),
    )
    margin = 12 * scale
    gap = 7 * scale
    cell_w = (iw - margin * 2 - gap * (cols - 1)) / cols
    cell_h = (ih - margin * 2 - gap * (rows - 1)) / rows
    cell_radius = max(3, 5 * scale)
    for row in range(rows):
        for col in range(cols):
            left = ix + margin + col * (cell_w + gap)
            top_y = iy + margin + row * (cell_h + gap)
            draw.rounded_rectangle(
                (left, top_y, left + cell_w, top_y + cell_h),
                radius=cell_radius,
                fill=(255, 255, 255, 255),
                outline=(226, 165, 180, 255),
                width=max(1, int(round(2 * scale))),
            )


def _draw_check_badge(draw: ImageDraw.ImageDraw, cx: float, cy: float, radius: float) -> None:
    draw.ellipse(
        (cx - radius, cy - radius, cx + radius, cy + radius),
        fill=DEEP_ROSE,
        outline=(255, 255, 255, 255),
        width=3,
    )
    draw.line(
        (
            cx - radius * 0.42,
            cy + radius * 0.04,
            cx - radius * 0.12,
            cy + radius * 0.34,
            cx + radius * 0.46,
            cy - radius * 0.34,
        ),
        fill=(255, 255, 255, 255),
        width=max(2, int(round(3))),
        joint="curve",
    )


@lru_cache(maxsize=32)
def _type_card_asset(type_id: str, state: str) -> Image.Image:
    frame_type = get_frame_type(type_id)
    width, height = TYPE_CARD_SIZE
    pad = CARD_PADDING
    top = pad - (5 if state == "hover" else 0)
    canvas = Image.new("RGBA", (width + pad * 2, height + pad * 2 + 16), (0, 0, 0, 0))
    shadow_alpha = 62 if state == "hover" else (44 if state == "selected" else 34)
    _soft_shadow(canvas, (pad + 1, top + 1, pad + width + 1, top + height + 1), 24, blur=9, offset=8, alpha=shadow_alpha)

    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    if state == "selected":
        outline, outline_width = DEEP_ROSE, 4
    elif state == "hover":
        outline, outline_width = CARD_HOVER, 3
    else:
        outline, outline_width = CARD_BORDER, 2
    draw.rounded_rectangle((pad, top, pad + width, top + height), radius=24, fill=CARD_BG, outline=outline, width=outline_width)
    if state == "selected":
        draw.rounded_rectangle((pad + 6, top + 6, pad + width - 6, top + height - 6), radius=20, outline=(255, 255, 255, 210), width=2)

    _draw_grid_icon(draw, pad + width / 2, top + 30, frame_type.cols, frame_type.rows)
    draw.text((pad + width / 2, top + 192), frame_type.name_cn, font=_sfont(FONT_SANS_B, 22), fill=INK_DARK, anchor="mm")
    draw.text((pad + width / 2, top + 228), frame_type.name_en, font=_sfont(FONT_SANS_B, 12), fill=MUTED, anchor="mm")
    if state == "selected":
        _draw_check_badge(draw, pad + width - 22, top + 22, 16)
    canvas.alpha_composite(layer)
    return canvas


@lru_cache(maxsize=256)
def _fit_frame_preview(style_id: str, max_w: int, max_h: int) -> Image.Image:
    art = trimmed_frame_art(style_id)
    scale = min(max_w / art.width, max_h / art.height)
    size = (max(1, round(art.width * scale)), max(1, round(art.height * scale)))
    return art.resize(size, Image.Resampling.LANCZOS)


@lru_cache(maxsize=256)
def _style_card_asset(style_id: str, state: str) -> Image.Image:
    style = get_frame_style(style_id)
    width, height = STYLE_CARD_SIZE
    pad = CARD_PADDING
    top = pad - (5 if state == "hover" else 0)
    canvas = Image.new("RGBA", (width + pad * 2, height + pad * 2 + 16), (0, 0, 0, 0))
    shadow_alpha = 62 if state == "hover" else (44 if state == "selected" else 34)
    _soft_shadow(canvas, (pad + 1, top + 1, pad + width + 1, top + height + 1), 24, blur=9, offset=8, alpha=shadow_alpha)

    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    if state == "selected":
        outline, outline_width = DEEP_ROSE, 4
    elif state == "hover":
        outline, outline_width = CARD_HOVER, 3
    else:
        outline, outline_width = CARD_BORDER, 2
    draw.rounded_rectangle((pad, top, pad + width, top + height), radius=24, fill=CARD_BG, outline=outline, width=outline_width)
    if state == "selected":
        draw.rounded_rectangle((pad + 6, top + 6, pad + width - 6, top + height - 6), radius=20, outline=(255, 255, 255, 210), width=2)

    well_w, well_h = 210, 172
    wx = pad + (width - well_w) / 2
    wy = top + 22
    draw.rounded_rectangle((wx, wy, wx + well_w, wy + well_h), radius=18, fill=(255, 241, 245, 255), outline=(255, 255, 255, 210), width=2)
    frame = _fit_frame_preview(style_id, 190, 156)
    px = int(round(wx + (well_w - frame.width) / 2))
    py = int(round(wy + (well_h - frame.height) / 2))
    frame_shadow = Image.new("RGBA", frame.size, (89, 42, 58, 255))
    frame_shadow.putalpha(frame.getchannel("A").point(lambda a: int(a * 0.28)))
    frame_shadow = frame_shadow.filter(ImageFilter.GaussianBlur(5))
    layer.alpha_composite(frame_shadow, (px + 2, py + 4))
    layer.alpha_composite(frame, (px, py))

    draw.text((pad + width / 2, top + 230), style.name_cn, font=_sfont(FONT_SANS_B, 22), fill=INK_DARK, anchor="mm")
    draw.text((pad + width / 2, top + 264), style.name_en, font=_sfont(FONT_SANS_B, 12), fill=MUTED, anchor="mm")
    if state == "selected":
        _draw_check_badge(draw, pad + width - 20, top + 20, 14)
    canvas.alpha_composite(layer)
    return canvas


def draw_pill_button(
    target: Image.Image,
    cx: float,
    cy: float,
    label: str,
    *,
    state: str = "enabled",
    width: int = 230,
    height: int = 58,
    font_size: float = 25,
    show_camera: bool = False,
) -> None:
    if state == "pressed":
        cy += 2
    x0 = cx - width / 2
    y0 = cy - height / 2
    x1 = x0 + width
    y1 = y0 + height
    if state != "disabled":
        _soft_shadow(target, (x0, y0, x1, y1), height / 2, blur=8, offset=5, alpha=52 if state == "hover" else 42)

    layer = Image.new("RGBA", target.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    if state == "disabled":
        fill, outline, text_fill = BUTTON_DISABLED, (255, 255, 255, 155), BUTTON_DISABLED_TEXT
    elif state == "hover":
        fill, outline, text_fill = BUTTON_HOVER, WHITE, WHITE
    elif state == "pressed":
        fill, outline, text_fill = BUTTON_PRESSED, (255, 255, 255, 225), (255, 250, 250, 255)
    else:
        fill, outline, text_fill = BUTTON_PINK, (255, 255, 255, 200), (255, 252, 252, 255)
    draw.rounded_rectangle((x0, y0, x1, y1), radius=height / 2, fill=fill, outline=outline, width=3 if state == "hover" else 2)

    font = _sfont(FONT_SANS_B, font_size)
    text_x = cx + (18 if show_camera else 0)
    draw.text((text_x, cy - 1), label, font=font, fill=text_fill, anchor="mm")
    if show_camera:
        ix = x0 + 39
        draw.rounded_rectangle((ix - 16, cy - 10, ix + 16, cy + 12), radius=5, outline=text_fill, width=2)
        draw.rounded_rectangle((ix - 8, cy - 15, ix + 8, cy - 9), radius=3, outline=text_fill, width=2)
        draw.ellipse((ix - 7, cy - 5, ix + 7, cy + 9), outline=text_fill, width=2)
    target.alpha_composite(layer)


def draw_secondary_button(
    target: Image.Image,
    cx: float,
    cy: float,
    label: str,
    *,
    state: str = "enabled",
    width: int = 280,
    height: int = 52,
    font_size: float = 17,
) -> None:
    if state == "pressed":
        cy += 2
    x0 = cx - width / 2
    y0 = cy - height / 2
    x1 = x0 + width
    y1 = y0 + height
    if state != "disabled":
        _soft_shadow(target, (x0, y0, x1, y1), height / 2, blur=8, offset=4, alpha=38 if state == "hover" else 26)
    layer = Image.new("RGBA", target.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    if state == "disabled":
        fill, outline, text_fill = (250, 229, 235, 185), (255, 255, 255, 150), BUTTON_DISABLED_TEXT
    elif state == "hover":
        fill, outline, text_fill = (255, 252, 250, 238), WHITE, DEEP_ROSE
    elif state == "pressed":
        fill, outline, text_fill = (247, 218, 227, 230), (255, 255, 255, 220), DEEP_ROSE
    else:
        fill, outline, text_fill = (255, 250, 247, 198), (255, 255, 255, 205), INK_DARK
    draw.rounded_rectangle((x0, y0, x1, y1), radius=height / 2, fill=fill, outline=outline, width=3 if state == "hover" else 2)
    draw.text((cx, cy - 1), label, font=_sfont(FONT_SANS_B, font_size), fill=text_fill, anchor="mm")
    target.alpha_composite(layer)


def max_type_scroll(count: int) -> int:
    if count <= 0:
        return 0
    total_right = TYPE_CARD_X + (count - 1) * TYPE_CARD_STEP + TYPE_CARD_SIZE[0]
    return max(0, total_right - (FADE_X0 - 6))


def max_style_scroll(count: int) -> int:
    if count <= 0:
        return 0
    total_right = STYLE_CARD_X + (count - 1) * STYLE_CARD_STEP + STYLE_CARD_SIZE[0]
    return max(0, total_right - (FADE_X0 - 6))


def type_card_rect(index: int, scroll: int) -> tuple[int, int, int, int]:
    x = TYPE_CARD_X + index * TYPE_CARD_STEP - scroll
    return x, TYPE_CARD_Y, x + TYPE_CARD_SIZE[0], TYPE_CARD_Y + TYPE_CARD_SIZE[1]


def style_card_rect(index: int, scroll: int) -> tuple[int, int, int, int]:
    x = STYLE_CARD_X + index * STYLE_CARD_STEP - scroll
    return x, STYLE_CARD_Y, x + STYLE_CARD_SIZE[0], STYLE_CARD_Y + STYLE_CARD_SIZE[1]


def _draw_carousel_controls(
    page: Image.Image,
    *,
    cy: int,
    scroll: int,
    max_scroll: int,
    prev_id: str,
    next_id: str,
    hover: str | None,
) -> list[Hotspot]:
    if max_scroll <= 0:
        return []
    layer = Image.new("RGBA", page.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    controls = (
        (236, -1, prev_id, scroll > 0),
        (1044, 1, next_id, scroll < max_scroll),
    )
    hotspots: list[Hotspot] = []
    for cx, direction, hotspot_id, enabled in controls:
        _draw_chevron_circle(
            draw,
            cx,
            cy,
            direction,
            enabled,
            hovered=hover == hotspot_id and enabled,
        )
        hotspots.append(
            Hotspot(hotspot_id, (cx - 22, cy - 22, cx + 22, cy + 22), enabled)
        )
    page.alpha_composite(layer)
    return hotspots

def build_frame_type_scene(
    *,
    selected_type_id: str | None,
    scroll: int = 0,
    hover: str | None = None,
    pressed: str | None = None,
    sound_enabled: bool = True,
) -> Scene:
    page = _frame_page_shell("Choose a Frame").copy()
    _draw_global_buttons(page, hover, sound_enabled)
    if hover == "global_back":
        _draw_back_hover(page)
    clean_panel = page.copy()

    scroll = max(0, min(int(scroll), max_type_scroll(len(FRAME_TYPES))))
    view_x0, view_y0, view_x1, view_y1 = TYPE_VIEW
    view_layer = Image.new("RGBA", (view_x1 - view_x0, view_y1 - view_y0), (0, 0, 0, 0))
    hotspots: list[Hotspot] = [_back_hotspot(), *_global_hotspots()]

    for index, frame_type in enumerate(FRAME_TYPES):
        card_x, card_y, card_right, card_bottom = type_card_rect(index, scroll)
        if card_right <= view_x0 or card_x >= view_x1:
            continue
        hotspot_id = f"type:{frame_type.id}"
        state = "selected" if frame_type.id == selected_type_id else ("hover" if hover == hotspot_id else "default")
        asset = _type_card_asset(frame_type.id, state)
        _alpha_composite_clipped(view_layer, asset, (card_x - CARD_PADDING - view_x0, card_y - CARD_PADDING - view_y0))
        clipped = (max(card_x, view_x0), card_y, min(card_right, view_x1), card_bottom)
        if clipped[2] > clipped[0]:
            hotspots.append(Hotspot(hotspot_id, clipped))

    page.alpha_composite(view_layer, (view_x0, view_y0))
    _apply_right_fade(page, clean_panel, view_y0, view_y1)

    hotspots.extend(
        _draw_carousel_controls(
            page,
            cy=672,
            scroll=scroll,
            max_scroll=max_type_scroll(len(FRAME_TYPES)),
            prev_id="type_prev",
            next_id="type_next",
            hover=hover,
        )
    )
    enabled = selected_type_id is not None
    if not enabled:
        button_state = "disabled"
    elif pressed == "select":
        button_state = "pressed"
    elif hover == "select":
        button_state = "hover"
    else:
        button_state = "enabled"
    draw_pill_button(page, 640, 672, "Select", state=button_state)
    hotspots.append(Hotspot("select", (525, 643, 755, 701), enabled))

    return Scene(page, tuple(hotspots))


def build_frame_style_scene(
    *,
    type_id: str,
    selected_style_id: str | None,
    scroll: int = 0,
    hover: str | None = None,
    pressed: str | None = None,
    sound_enabled: bool = True,
) -> Scene:
    frame_type = get_frame_type(type_id)
    styles = styles_for_type(type_id)
    page = _frame_page_shell("Choose a Frame").copy()
    _draw_global_buttons(page, hover, sound_enabled)
    if hover == "global_back":
        _draw_back_hover(page)

    tag_layer = Image.new("RGBA", page.size, (0, 0, 0, 0))
    td = ImageDraw.Draw(tag_layer)
    tag_text = f"{frame_type.name_cn} · {frame_type.name_en}"
    tag_font = _sfont(FONT_SANS_B, 15)
    tag_w = int(td.textlength(tag_text, font=tag_font) + 34)
    td.rounded_rectangle((104, 174, 104 + tag_w, 208), radius=17, fill=(255, 255, 255, 112))
    td.text((104 + tag_w / 2, 191), tag_text, font=tag_font, fill=INK_DARK, anchor="mm")
    page.alpha_composite(tag_layer)
    clean_panel = page.copy()

    scroll = max(0, min(int(scroll), max_style_scroll(len(styles))))
    view_x0, view_y0, view_x1, view_y1 = STYLE_VIEW
    view_layer = Image.new("RGBA", (view_x1 - view_x0, view_y1 - view_y0), (0, 0, 0, 0))
    hotspots: list[Hotspot] = [_back_hotspot(), *_global_hotspots()]

    for index, style in enumerate(styles):
        card_x, card_y, card_right, card_bottom = style_card_rect(index, scroll)
        if card_right <= view_x0 or card_x >= view_x1:
            continue
        hotspot_id = f"style:{style.id}"
        state = "selected" if style.id == selected_style_id else ("hover" if hover == hotspot_id else "default")
        asset = _style_card_asset(style.id, state)
        _alpha_composite_clipped(view_layer, asset, (card_x - CARD_PADDING - view_x0, card_y - CARD_PADDING - view_y0))
        clipped = (max(card_x, view_x0), card_y, min(card_right, view_x1), card_bottom)
        if clipped[2] > clipped[0]:
            hotspots.append(Hotspot(hotspot_id, clipped))

    page.alpha_composite(view_layer, (view_x0, view_y0))
    _apply_right_fade(page, clean_panel, view_y0, view_y1)

    hotspots.extend(
        _draw_carousel_controls(
            page,
            cy=676,
            scroll=scroll,
            max_scroll=max_style_scroll(len(styles)),
            prev_id="style_prev",
            next_id="style_next",
            hover=hover,
        )
    )
    enabled = selected_style_id is not None
    if not enabled:
        button_state = "disabled"
    elif pressed == "enter":
        button_state = "pressed"
    elif hover == "enter":
        button_state = "hover"
    else:
        button_state = "enabled"
    draw_pill_button(page, 640, 676, "Enter", state=button_state)
    hotspots.append(Hotspot("enter", (525, 647, 755, 705), enabled))
    return Scene(page, tuple(hotspots))


# ---------------------------------------------------------------------------
# Capture page


@lru_cache(maxsize=1)
def _capture_shell() -> Image.Image:
    page = _asset(str(UI_ASSETS_DIR / "page_base.png"), (WIDTH, HEIGHT)).copy()
    page.alpha_composite(_asset(str(UI_ASSETS_DIR / "back_button.png"), (WIDTH, HEIGHT)))
    draw = ImageDraw.Draw(page)
    draw_centered_top(draw, "Capture the Moment", 640, 44, _sfont(FONT_SERIF, 50), TITLE_ROSE)

    for cn, en, x in (("最近照片", "RECENT", 62), ("拍摄设置", "CAPTURE", 1062)):
        draw.text((x, 140), cn, font=_sfont(FONT_SANS_B, 18), fill=INK_DARK)
        draw.text((x, 167), en, font=_sfont(FONT_SANS_B, 10), fill=MUTED)

    _soft_shadow(page, PREVIEW_BOX, 24, blur=14, offset=8, alpha=65)
    return page


@lru_cache(maxsize=64)
def _deck_thumb(source_key: str, recent_path: str | None, recent_mtime: int) -> Image.Image:
    size = (126, 58)
    if source_key in {"mode:original", "mode:blur"}:
        base: Image.Image | None = None
        if recent_path:
            try:
                with Image.open(recent_path) as source:
                    base = cover_image(source.convert("RGBA"), size)
            except (OSError, ValueError):
                base = None
        if base is None:
            base = _gradient_placeholder(size, 1)
        if source_key == "mode:blur":
            base = base.filter(ImageFilter.GaussianBlur(8))
        return base
    background_id = source_key.split(":", 1)[1]
    option = get_background(background_id)
    return cover_image(_asset(str(option.path)), size)


def _recent_stat(path: Path) -> tuple[str, int]:
    try:
        return str(path), path.stat().st_mtime_ns
    except OSError:
        return str(path), 0


def _draw_recent_rail(
    page: Image.Image,
    recent_paths: Sequence[Path],
    photo_count: int,
    hover: str | None,
) -> list[Hotspot]:
    hotspots: list[Hotspot] = []
    layer = Image.new("RGBA", page.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for index, y in enumerate((199, 303, 407)):
        path = recent_paths[index] if index < len(recent_paths) else None
        thumb: Image.Image | None = None
        if path is not None:
            path_str, mtime = _recent_stat(path)
            try:
                thumb = _photo_thumb(path_str, mtime, (148, 92))
            except (OSError, ValueError):
                thumb = None
        if thumb is not None and path is not None:
            _soft_shadow(page, (62, y, 210, y + 92), 17, blur=8, offset=5, alpha=35)
            composite_rounded(page, thumb, (62, y), 17)
            outline = DEEP_ROSE if index == 0 else (255, 255, 255, 230)
            draw.rounded_rectangle((62, y, 210, y + 92), radius=17, outline=outline, width=4 if index == 0 else 3)
            if index == 0:
                badge_font = _sfont(FONT_SANS_B, 10)
                badge_w = int(draw.textlength("最新", font=badge_font)) + 20
                draw.rounded_rectangle((71, y + 9, 71 + badge_w, y + 31), radius=11, fill=DEEP_ROSE)
                draw.text((71 + badge_w / 2, y + 20), "最新", font=badge_font, fill=WHITE, anchor="mm")
            hotspots.append(Hotspot(f"recent:{index}", (62, y, 210, y + 92)))
        else:
            draw.rounded_rectangle(
                (62, y, 210, y + 92),
                radius=17,
                fill=(255, 255, 255, 86),
                outline=(255, 255, 255, 184),
                width=2,
            )
            if index == 0:
                draw.text((136, y + 46), "还没有照片", font=_sfont(FONT_SANS, 13), fill=MUTED, anchor="mm")

    draw.text((62, 524), "点击查看大图", font=_sfont(FONT_SANS, 13), fill=MUTED)
    draw.rounded_rectangle((62, 554, 210, 587), radius=16, fill=(255, 255, 255, 124), outline=(255, 255, 255, 176), width=2)
    draw.text((136, 570), f"全部照片  ·  {photo_count}", font=_sfont(FONT_SANS_B, 12), fill=INK, anchor="mm")
    page.alpha_composite(layer)
    hotspots.append(Hotspot("all_photos", (62, 554, 210, 587)))
    return hotspots


def _draw_switch(target: Image.Image, x: int, y: int, enabled: bool, dimmed: bool = False) -> None:
    layer = Image.new("RGBA", target.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    if enabled and not dimmed:
        fill = DEEP_ROSE
    elif enabled:
        fill = (206, 150, 166, 255)
    else:
        fill = (225, 193, 201, 255)
    draw.rounded_rectangle((x, y, x + 44, y + 24), radius=12, fill=fill)
    knob_x = x + 31 if enabled else x + 13
    draw.ellipse((knob_x - 9, y + 3, knob_x + 9, y + 21), fill=WHITE)
    target.alpha_composite(layer)


def _draw_victory_icon(draw: ImageDraw.ImageDraw, cx: float, cy: float, color: tuple[int, int, int, int]) -> None:
    draw.line((cx - 2, cy + 9, cx - 12, cy - 13), fill=color, width=5)
    draw.line((cx + 3, cy + 9, cx + 13, cy - 13), fill=color, width=5)
    draw.line((cx - 12, cy - 13, cx - 14, cy - 9), fill=color, width=5)
    draw.line((cx + 13, cy - 13, cx + 15, cy - 9), fill=color, width=5)
    draw.rounded_rectangle((cx - 12, cy + 3, cx + 14, cy + 18), radius=6, fill=color)
    draw.ellipse((cx - 12, cy - 20, cx - 5, cy - 8), fill=color)
    draw.ellipse((cx + 8, cy - 20, cx + 15, cy - 8), fill=color)


def _draw_right_rail(
    page: Image.Image,
    settings: AppSettings,
    *,
    worker_state: str,
    countdown_remaining: int | None,
    burst_active: bool,
    hover: str | None,
) -> list[Hotspot]:
    hotspots: list[Hotspot] = []
    locked = countdown_remaining is not None or burst_active or worker_state != "running"
    layer = Image.new("RGBA", page.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    draw.rounded_rectangle((1055, 199, 1238, 346), radius=22, fill=(255, 250, 247, 238), outline=(255, 255, 255, 210), width=2)
    draw.text((1074, 217), "倒计时", font=_sfont(FONT_SANS_B, 15), fill=INK_DARK)
    options = ((0, "OFF"), (3, "3s"), (5, "5s"))
    for index, (seconds, label) in enumerate(options):
        x = 1068 + index * 53
        selected = settings.countdown_seconds == seconds
        if selected:
            fill, text_fill = DEEP_ROSE, WHITE
        elif locked:
            fill, text_fill = (249, 233, 238, 190), (190, 151, 161, 255)
        else:
            fill, text_fill = (255, 239, 243, 255), INK
        if hover == f"countdown:{seconds}" and not locked and not selected:
            fill, text_fill = (255, 227, 235, 255), DEEP_ROSE
        draw.rounded_rectangle((x, 255, x + 46, 296), radius=15, fill=fill, outline=(255, 255, 255, 205), width=2)
        draw.text((x + 23, 275), label, font=_sfont(FONT_SANS_B, 12), fill=text_fill, anchor="mm")
        hotspots.append(Hotspot(f"countdown:{seconds}", (x, 255, x + 46, 296), not locked))
    if countdown_remaining is not None or burst_active:
        draw.rounded_rectangle((1070, 309, 1223, 334), radius=12, fill=(255, 225, 233, 210))
        draw.text((1146, 322), "拍摄中已锁定", font=_sfont(FONT_SANS, 11), fill=DEEP_ROSE, anchor="mm")
    else:
        note = {
            "starting": "正在加载识别模型…",
            "error": "预览不可用，请重试",
        }.get(worker_state, "短按：单拍  长按：连拍")
        draw.text((1074, 319), note, font=_sfont(FONT_SANS, 10), fill=MUTED)

    gesture_on = bool(settings.gesture_enabled)
    gesture_fill = CARD_BG
    if hover == "gesture_toggle" and not locked:
        gesture_fill = (255, 252, 250, 255)
    draw.rounded_rectangle((1055, 362, 1238, 489), radius=22, fill=gesture_fill, outline=(255, 255, 255, 210), width=2)
    draw.text((1074, 380), "手势互动", font=_sfont(FONT_SANS_B, 15), fill=INK_DARK)
    icon_color = MUTED if (locked or not gesture_on) else DEEP_ROSE
    _draw_victory_icon(draw, 1091, 431, icon_color)
    draw.text((1115, 447), "ON" if gesture_on else "OFF", font=_sfont(FONT_SANS_B, 11), fill=icon_color)
    hotspots.append(Hotspot("gesture_toggle", (1055, 362, 1238, 489), not locked))

    draw.rounded_rectangle((1055, 505, 1238, 578), radius=22, fill=(255, 255, 255, 126), outline=(255, 255, 255, 180), width=2)
    person_title = "多人同框" if settings.glasses_mode == "multi" else "单人出镜"
    if hover == "person_toggle" and not locked:
        person_title_fill = DEEP_ROSE
    else:
        person_title_fill = INK_DARK
    draw.text((1146, 529), person_title, font=_sfont(FONT_SANS_B, 14), fill=person_title_fill, anchor="mm")
    draw.text((1146, 554), "人物模式", font=_sfont(FONT_SANS, 11), fill=MUTED, anchor="mm")
    hotspots.append(Hotspot("person_toggle", (1055, 505, 1238, 578), not locked))

    page.alpha_composite(layer)
    _draw_switch(page, 1174, 428, gesture_on, dimmed=locked)
    return hotspots


def _draw_chevron_circle(
    draw: ImageDraw.ImageDraw,
    cx: int,
    cy: int,
    direction: int,
    enabled: bool,
    *,
    hovered: bool = False,
) -> None:
    if enabled and hovered:
        fill, outline, icon = (255, 252, 250, 255), DEEP_ROSE, DEEP_ROSE
    elif enabled:
        fill, outline, icon = (255, 252, 250, 232), WHITE, DEEP_ROSE
    else:
        fill, outline, icon = (255, 244, 247, 120), (255, 255, 255, 140), (205, 165, 175, 255)
    draw.ellipse((cx - 17, cy - 17, cx + 17, cy + 17), fill=fill, outline=outline, width=2)
    dx = 4 if direction > 0 else -4
    draw.line((cx - dx, cy - 6, cx + dx, cy, cx - dx, cy + 6), fill=icon, width=2, joint="curve")


def _draw_bg_card(
    target: Image.Image,
    x: int,
    y: int,
    *,
    source_key: str,
    label: str,
    selected: bool,
    locked: bool,
    recent_path: Path | None,
) -> None:
    width, height = 126, 58
    card = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    font = _sfont(FONT_SANS_B, 12)
    if locked:
        draw = ImageDraw.Draw(card)
        draw.rounded_rectangle((0, 0, width, height), radius=14, fill=(250, 232, 238, 192), outline=(255, 255, 255, 170), width=2)
        draw.text((13, height / 2), _fit_text(draw, label, 100, font), font=font, fill=(190, 151, 161, 255), anchor="lm")
        target.alpha_composite(card, (x, y))
        return

    recent_str, recent_mtime = _recent_stat(recent_path) if recent_path is not None else (None, 0)
    thumb = _deck_thumb(source_key, recent_str, recent_mtime)
    card.paste(thumb, (0, 0), rounded_mask((width, height), 14))
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rounded_rectangle((0, 0, width, height), radius=14, fill=(104, 42, 61, 38), outline=DEEP_ROSE if selected else (255, 255, 255, 226), width=4 if selected else 2)
    chip_w = min(104, int(draw.textlength(label, font=font)) + 18)
    draw.rounded_rectangle((6, height - 27, 6 + chip_w, height - 6), radius=10, fill=(255, 250, 247, 222))
    draw.text((15, height - 17), _fit_text(draw, label, 88, font), font=font, fill=INK_DARK, anchor="lm")
    if selected:
        cx, cy, radius = width - 15, 15, 12
        draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=DEEP_ROSE, outline=WHITE, width=2)
        draw.line((cx - 5, cy, cx - 1, cy + 4, cx + 6, cy - 5), fill=WHITE, width=2)
    card.alpha_composite(overlay)
    target.alpha_composite(card, (x, y))


@lru_cache(maxsize=32)
def _accessory_icon(accessory_id: str, size: tuple[int, int]) -> Image.Image:
    option = get_accessory(accessory_id)
    art = _asset(str(option.path))
    scale = min(size[0] / art.width, size[1] / art.height)
    resized = art.resize((max(1, round(art.width * scale)), max(1, round(art.height * scale))), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", size, (0, 0, 0, 0))
    canvas.alpha_composite(resized, ((size[0] - resized.width) // 2, (size[1] - resized.height) // 2))
    return canvas


def _draw_accessory_card(
    target: Image.Image,
    x: int,
    y: int,
    *,
    accessory_id: str,
    selected: bool,
    locked: bool,
) -> None:
    width, height = 126, 58
    option = get_accessory(accessory_id)
    card = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(card)
    if locked:
        fill, outline, text_fill = (250, 232, 238, 192), (255, 255, 255, 170), (190, 151, 161, 255)
    elif selected:
        fill, outline, text_fill = (255, 244, 247, 255), DEEP_ROSE, DEEP_ROSE
    else:
        fill, outline, text_fill = (255, 250, 247, 228), (255, 255, 255, 226), INK_DARK
    draw.rounded_rectangle((0, 0, width, height), radius=14, fill=fill, outline=outline, width=4 if selected and not locked else 2)
    icon = _accessory_icon(accessory_id, (38, 38))
    if locked:
        icon = icon.copy()
        icon.putalpha(icon.getchannel("A").point(lambda a: int(a * 0.35)))
    card.alpha_composite(icon, (8, (height - 38) // 2))
    label_font = _sfont(FONT_SANS_B, 12)
    draw.text((52, height / 2), _fit_text(draw, option.name, 66, label_font), font=label_font, fill=text_fill, anchor="lm")
    if selected and not locked:
        cx, cy = width - 13, 13
        draw.ellipse((cx - 9, cy - 9, cx + 9, cy + 9), fill=DEEP_ROSE, outline=WHITE, width=2)
        draw.line((cx - 4, cy, cx - 1, cy + 3, cx + 4, cy - 3), fill=WHITE, width=2)
    target.alpha_composite(card, (x, y))


def _deck_items(tab: str) -> list[tuple[str, str]]:
    if tab == "background":
        items = [("mode:original", "原始画面"), ("mode:blur", "背景虚化")]
        items.extend((f"bg:{option.id}", option.name) for option in BACKGROUNDS)
        return items
    if tab == "effects":
        return [(f"acc:{option.id}", option.name) for option in ACCESSORIES]
    return [("person:single", "单人出镜"), ("person:multi", "多人同框")]


def _selected_deck_key(settings: AppSettings, tab: str) -> str:
    if tab == "background":
        if settings.background_mode in {"original", "blur"}:
            return f"mode:{settings.background_mode}"
        return f"bg:{settings.background_id}"
    if tab == "effects":
        active = active_accessory_ids(settings) if settings.glasses_enabled else ()
        if settings.accessory_id in active:
            return f"acc:{settings.accessory_id}"
        return ""
    return f"person:{settings.glasses_mode}"


def _draw_bottom_deck(
    page: Image.Image,
    settings: AppSettings,
    *,
    deck_tab: str,
    deck_scroll: int,
    complete: bool,
    countdown_remaining: int | None,
    burst_active: bool,
    capture_pending: bool,
    hover: str | None,
    recent_paths: Sequence[Path],
) -> tuple[list[Hotspot], int]:
    hotspots: list[Hotspot] = []
    locked = complete or countdown_remaining is not None or burst_active
    _soft_shadow(page, (58, 744, 1222, 878), 26, blur=12, offset=6, alpha=34)
    layer = Image.new("RGBA", page.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    draw.rounded_rectangle((58, 744, 1222, 878), radius=26, fill=(255, 218, 227, 216), outline=(255, 255, 255, 188), width=2)

    for index, (tab, label) in enumerate((("background", "背景"), ("effects", "特效"), ("person", "人物"))):
        x = 80 + index * 146
        y = 756
        w, h = 136, 40
        selected = tab == deck_tab
        disabled = locked and not selected
        if selected:
            fill, text_fill, outline = DEEP_ROSE, WHITE, WHITE
        elif disabled:
            fill, text_fill, outline = (255, 244, 247, 150), (194, 156, 166, 255), (255, 255, 255, 150)
        elif hover == f"deck_tab:{tab}":
            fill, text_fill, outline = (255, 252, 250, 220), DEEP_ROSE, WHITE
        else:
            fill, text_fill, outline = (255, 255, 255, 145), INK, (255, 255, 255, 184)
        draw.rounded_rectangle((x, y, x + w, y + h), radius=h // 2, fill=fill, outline=outline, width=2)
        draw.text((x + w / 2, y + h / 2 - 1), label, font=_sfont(FONT_SANS_B, 16), fill=text_fill, anchor="mm")
        hotspots.append(Hotspot(f"deck_tab:{tab}", (x, y, x + w, y + h), not (locked and not selected)))

    collage_enabled = not (countdown_remaining is not None or burst_active or capture_pending)
    collage_disabled = not collage_enabled
    cfill = (255, 245, 248, 158) if collage_disabled else ((255, 255, 255, 232) if hover == "collage" else (255, 255, 255, 188))
    ctext = (193, 154, 164, 255) if collage_disabled else INK_DARK
    draw.rounded_rectangle((1024, 755, 1194, 797), radius=21, fill=cfill, outline=(255, 255, 255, 205), width=2)
    ix, iy = 1051, 776
    for dx, dy in ((-8, -8), (2, -8), (-8, 2), (2, 2)):
        draw.rounded_rectangle((ix + dx, iy + dy, ix + dx + 7, iy + dy + 7), radius=2, fill=ctext)
    draw.text((1072, 775), "趣味拼贴", font=_sfont(FONT_SANS_B, 15), fill=ctext, anchor="lm")
    hotspots.append(Hotspot("collage", (1024, 755, 1194, 797), collage_enabled))

    items = _deck_items(deck_tab)
    selected_key = _selected_deck_key(settings, deck_tab)
    if deck_tab == "person":
        for index, (key, label) in enumerate(items):
            x = 80 + index * 274
            y = 804
            w, h = 260, 62
            selected = key == selected_key
            if selected:
                fill, outline, text_fill = (255, 246, 249, 242), DEEP_ROSE, DEEP_ROSE
            elif locked:
                fill, outline, text_fill = (250, 232, 238, 192), (255, 255, 255, 170), (190, 151, 161, 255)
            elif hover == f"person:{key.split(':', 1)[1]}":
                fill, outline, text_fill = (255, 252, 250, 238), CARD_HOVER, DEEP_ROSE
            else:
                fill, outline, text_fill = (255, 250, 247, 216), (255, 255, 255, 210), INK_DARK
            draw.rounded_rectangle((x, y, x + w, y + h), radius=16, fill=fill, outline=outline, width=4 if selected else 2)
            title = label
            subtitle = "仅保留距离镜头最近的一人主体" if key.endswith("single") else "为画面内每个人分别叠加 AR 特效"
            draw.text((x + 20, y + 20), title, font=_sfont(FONT_SANS_B, 15), fill=text_fill, anchor="lm")
            draw.text((x + 20, y + 43), subtitle, font=_sfont(FONT_SANS, 11), fill=MUTED, anchor="lm")
            hotspots.append(Hotspot(f"person:{key.split(':', 1)[1]}", (x, y, x + w, y + h), not locked))
        page.alpha_composite(layer)
        if complete:
            _draw_deck_note(page, countdown_remaining, burst_active, complete)
        return hotspots, 0

    visible_count = 4 if locked else 6
    max_scroll = max(0, len(items) - visible_count)
    start = 0 if locked else max(0, min(int(deck_scroll), max_scroll))
    recent = recent_paths[0] if recent_paths else None
    for visible_index in range(visible_count):
        item_index = start + visible_index
        if item_index >= len(items):
            break
        key, label = items[item_index]
        x = 80 + visible_index * 136
        y = 805
        selected = key == selected_key and not locked
        if deck_tab == "background":
            _draw_bg_card(layer, x, y, source_key=key, label=label, selected=selected, locked=locked, recent_path=recent)
        else:
            _draw_accessory_card(layer, x, y, accessory_id=key.split(":", 1)[1], selected=selected, locked=locked)
        hotspots.append(Hotspot(key, (x, y, x + 126, y + 58), not locked))

    if not locked and len(items) > visible_count:
        _draw_chevron_circle(
            draw, 924, 834, -1, start > 0, hovered=hover == "deck_prev"
        )
        _draw_chevron_circle(
            draw, 964, 834, 1, start < max_scroll, hovered=hover == "deck_next"
        )
        hotspots.append(Hotspot("deck_prev", (906, 816, 942, 852), start > 0))
        hotspots.append(Hotspot("deck_next", (946, 816, 982, 852), start < max_scroll))

    page.alpha_composite(layer)
    if complete:
        _draw_deck_note(page, countdown_remaining, burst_active, complete)
    return hotspots, start


def _draw_deck_note(
    page: Image.Image,
    countdown_remaining: int | None,
    burst_active: bool,
    complete: bool,
) -> None:
    if not complete and countdown_remaining is None and not burst_active:
        return
    layer = Image.new("RGBA", page.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    if complete:
        note = "拍摄完成，可继续拼贴"
    elif countdown_remaining is not None:
        note = "倒计时进行中，设置已锁定"
    else:
        note = "连拍进行中，设置已锁定"
    draw.text((996, 828), note, font=_sfont(FONT_SANS, 12), fill=MUTED, anchor="ra")
    draw.text((996, 850), "素材将在下一轮恢复可选", font=_sfont(FONT_SANS, 10), fill=MUTED, anchor="ra")
    page.alpha_composite(layer)


def _draw_capture_info_and_primary(
    page: Image.Image,
    *,
    style: FrameStyle,
    frame_type: FrameType,
    filled: int,
    total: int,
    complete: bool,
    countdown_remaining: int | None,
    burst_active: bool,
    burst_count: int,
    capture_pending: bool,
    worker_state: str,
    hint_text: str,
    hover: str | None,
    pressed: str | None,
    selected_slot: int | None = None,
    replacement_slot: int | None = None,
) -> list[Hotspot]:
    hotspots: list[Hotspot] = []
    activity_locked = countdown_remaining is not None or burst_active or capture_pending
    selection_active = selected_slot is not None or replacement_slot is not None
    layer = Image.new("RGBA", page.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    if not selection_active:
        if countdown_remaining is not None:
            left_label, left_value = "当前状态", f"倒计时 · {countdown_remaining} 秒"
        elif burst_active:
            left_label, left_value = "当前状态", f"连拍中 · {burst_count} 张"
        else:
            left_label, left_value = "当前相框", f"{frame_type.name_cn} · {style.name_cn}"
        draw.text((260, 661), left_label, font=_sfont(FONT_SANS, 11), fill=MUTED)
        draw.text((260, 680), left_value, font=_sfont(FONT_SANS_B, 17), fill=INK_DARK)

        if countdown_remaining is None and not burst_active:
            draw.text((1020, 661), "拍摄进度", font=_sfont(FONT_SANS, 11), fill=MUTED, anchor="ra")
            progress = f"{total} / {total} 已完成" if complete else f"已保存 {filled} / {total}"
            draw.text((1020, 680), progress, font=_sfont(FONT_SANS_B, 17), fill=INK_DARK, anchor="ra")
    page.alpha_composite(layer)

    if complete and replacement_slot is None:
        label, enabled, show_camera, pressed_visual = "Continue", True, False, True
    elif worker_state == "error":
        label, enabled, show_camera, pressed_visual = "Retry", True, False, True
    elif worker_state == "starting":
        label, enabled, show_camera, pressed_visual = "Starting...", False, False, True
    elif countdown_remaining is not None:
        label, enabled, show_camera, pressed_visual = "Cancel Timer", True, False, True
    elif burst_active:
        label, enabled, show_camera, pressed_visual = "Release to Stop", True, False, True
    elif capture_pending:
        label, enabled, show_camera, pressed_visual = "Saving...", False, False, True
    elif replacement_slot is not None:
        label, enabled, show_camera, pressed_visual = "Replace Shot", True, True, True
    else:
        label, enabled, show_camera, pressed_visual = "Click to Shoot", True, True, True

    if not enabled:
        button_state = "disabled"
    elif pressed == "capture_primary" and pressed_visual:
        button_state = "pressed"
    elif hover == "capture_primary":
        button_state = "hover"
    else:
        button_state = "enabled"
    draw_pill_button(
        page,
        640,
        685,
        label,
        state=button_state,
        width=286,
        height=62,
        font_size=25,
        show_camera=show_camera,
    )
    hotspots.append(Hotspot("capture_primary", (497, 654, 783, 716), enabled))

    if selection_active:
        armed = replacement_slot is not None
        left_id = "cancel_replacement" if armed else "retake_selected"
        left_label = "取消重拍" if armed else "重拍此张"
        left_enabled = not activity_locked if armed else worker_state == "running" and not activity_locked
        secondary_buttons = (
            (left_id, 350, left_label, left_enabled),
            ("clear_selection", 930, "取消选中", not activity_locked),
        )
        for button_id, cx, button_label, button_enabled in secondary_buttons:
            if not button_enabled:
                secondary_state = "disabled"
            elif pressed == button_id:
                secondary_state = "pressed"
            elif hover == button_id:
                secondary_state = "hover"
            else:
                secondary_state = "enabled"
            draw_secondary_button(
                page,
                cx,
                685,
                button_label,
                state=secondary_state,
                width=166,
                height=48,
                font_size=16,
            )
            hotspots.append(Hotspot(button_id, (cx - 84, 660, cx + 84, 711), button_enabled))

    hint_layer = Image.new("RGBA", page.size, (0, 0, 0, 0))
    hint_draw = ImageDraw.Draw(hint_layer)
    hint_font = _sfont(FONT_SANS, 12)
    display_hint = _fit_text(hint_draw, hint_text, 760, hint_font)
    hint_draw.text((640, 735), display_hint, font=hint_font, fill=MUTED, anchor="mm")
    page.alpha_composite(hint_layer)
    return hotspots


def build_capture_scene(
    *,
    style_id: str,
    slot_paths: Sequence[Path | None],
    filled: int,
    worker_state: str,
    countdown_remaining: int | None,
    burst_active: bool,
    burst_count: int,
    capture_pending: bool,
    settings: AppSettings,
    deck_tab: str,
    deck_scroll: int,
    recent_paths: Sequence[Path],
    photo_count: int,
    hint_text: str,
    hover: str | None = None,
    pressed: str | None = None,
    sound_enabled: bool = True,
    selected_slot: int | None = None,
    replacement_slot: int | None = None,
) -> tuple[Scene, int]:
    style = get_frame_style(style_id)
    frame_type = get_frame_type(style.type_id)
    total = frame_type.slot_count
    complete = filled >= total
    page = _capture_shell().copy()
    _draw_global_buttons(page, hover, sound_enabled)
    if hover == "global_back":
        _draw_back_hover(page)

    hotspots: list[Hotspot] = [_back_hotspot(), *_global_hotspots()]
    hotspots.extend(_draw_recent_rail(page, recent_paths, photo_count, hover))
    activity_locked = (
        countdown_remaining is not None or burst_active or capture_pending
    )
    slot_list = list(slot_paths[:total])
    if len(slot_list) < total:
        slot_list.extend([None] * (total - len(slot_list)))
    slots_selectable = (
        worker_state == "running" and not activity_locked and replacement_slot is None
    )
    for index, slot_box in enumerate(capture_slot_boxes(style_id)[:total]):
        if slot_list[index] is not None:
            hotspots.append(Hotspot(f"slot:{index}", slot_box, slots_selectable))
    hotspots.extend(
        _draw_right_rail(
            page,
            settings,
            worker_state=worker_state,
            countdown_remaining=countdown_remaining,
            burst_active=burst_active,
            hover=hover,
        )
    )
    hotspots.extend(
        _draw_capture_info_and_primary(
            page,
            style=style,
            frame_type=frame_type,
            filled=filled,
            total=total,
            complete=complete,
            countdown_remaining=countdown_remaining,
            burst_active=burst_active,
            burst_count=burst_count,
            capture_pending=capture_pending,
            worker_state=worker_state,
            hint_text=hint_text,
            hover=hover,
            pressed=pressed,
            selected_slot=selected_slot,
            replacement_slot=replacement_slot,
        )
    )
    deck_hotspots, resolved_scroll = _draw_bottom_deck(
        page,
        settings,
        deck_tab=deck_tab,
        deck_scroll=deck_scroll,
        capture_pending=capture_pending,
        complete=complete,
        countdown_remaining=countdown_remaining,
        burst_active=burst_active,
        hover=hover,
        recent_paths=recent_paths,
    )
    hotspots.extend(deck_hotspots)
    return Scene(page, tuple(hotspots)), resolved_scroll


def _live_badge(draw: ImageDraw.ImageDraw, x: int, y: int) -> None:
    font = _sfont(FONT_SANS_B, 12)
    width = int(draw.textlength("LIVE", font=font) + 39)
    draw.rounded_rectangle((x, y, x + width, y + 28), radius=14, fill=(104, 42, 62, 190))
    draw.ellipse((x + 12, y + 10, x + 20, y + 18), fill=(255, 111, 139, 255))
    draw.text((x + 27, y + 14), "LIVE", font=font, fill=WHITE, anchor="lm")


def _status_badge(draw: ImageDraw.ImageDraw, x_right: int, y: int, label: str, *, ok: bool) -> None:
    font = _sfont(FONT_SANS_B, 15)
    text_width = int(draw.textlength(label, font=font))
    width = text_width + 38
    x0 = x_right - width
    fill = OK_GREEN if ok else (121, 45, 68, 228)
    draw.rounded_rectangle((x0, y, x0 + width, y + 34), radius=17, fill=fill)
    if ok:
        draw.line((x0 + 12, y + 17, x0 + 17, y + 22, x0 + 27, y + 11), fill=WHITE, width=3)
        draw.text((x0 + 34, y + 17), label, font=font, fill=WHITE, anchor="lm")
    else:
        draw.ellipse((x0 + 12, y + 12, x0 + 22, y + 22), fill=(255, 111, 139, 255))
        draw.text((x0 + 29, y + 17), label, font=font, fill=WHITE, anchor="lm")


def _fast_cover(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Fast OpenCV cover crop for RGB frames; final exports stay LANCZOS."""
    target_w, target_h = int(size[0]), int(size[1])
    if isinstance(image, np.ndarray):
        array = image[:, :, :3]
    else:
        rgb = image if image.mode == "RGB" else image.convert("RGB")
        array = np.asarray(rgb)
    source_h, source_w = array.shape[:2]
    if source_w == target_w and source_h == target_h:
        return Image.fromarray(array, "RGB").copy()
    scale = max(target_w / source_w, target_h / source_h)
    resized_w = max(target_w, int(round(source_w * scale)))
    resized_h = max(target_h, int(round(source_h * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(array, (resized_w, resized_h), interpolation=interpolation)
    left = max(0, (resized_w - target_w) // 2)
    top = max(0, (resized_h - target_h) // 2)
    return Image.fromarray(resized[top : top + target_h, left : left + target_w], "RGB")


@lru_cache(maxsize=128)
def _preview_frame_overlay(style_id: str, size: tuple[int, int]) -> Image.Image:
    return trimmed_frame_art(style_id).resize(size, Image.Resampling.LANCZOS)


@lru_cache(maxsize=128)
def _preview_openings(style_id: str, frame_size: tuple[int, int]) -> tuple[tuple[int, int, int, int], ...]:
    art = load_frame_art(style_id)
    box = frame_content_box(style_id)
    content_size = (box[2] - box[0], box[3] - box[1])
    boxes: list[tuple[int, int, int, int]] = []
    for opening in art.openings:
        shifted = FrameOpening(
            opening.x - box[0],
            opening.y - box[1],
            opening.width,
            opening.height,
        )
        boxes.append(scaled_opening_box(shifted, content_size, frame_size))
    return tuple(boxes)


def _compose_live_frame(style_id: str, photos: Sequence[Image.Image], frame_size: tuple[int, int]) -> Image.Image:
    canvas = Image.new("RGBA", frame_size, (0, 0, 0, 0))
    for opening_box, photo in zip(_preview_openings(style_id, frame_size), photos):
        left, top, right, bottom = opening_box
        tile = _fast_cover(photo, (right - left, bottom - top))
        canvas.paste(tile, (left, top))
    canvas.alpha_composite(_preview_frame_overlay(style_id, frame_size))
    return canvas


def build_preview_image(
    *,
    style_id: str,
    live_image: Image.Image | np.ndarray | None,
    slot_images: Sequence[Image.Image | np.ndarray | None],
    countdown_remaining: int | None,
    burst_active: bool,
    burst_count: int,
    complete: bool,
    flash_alpha: float = 0.0,
    placeholder_text: str | None = None,
    selected_slot: int | None = None,
    replacement_slot: int | None = None,
    hover_slot: int | None = None,
) -> Image.Image:
    box_w, box_h = PREVIEW_SIZE
    canvas = Image.new("RGBA", (box_w, box_h), (0, 0, 0, 0))
    if live_image is None and placeholder_text:
        body = Image.new("RGBA", (box_w, box_h), (250, 224, 232, 255))
        draw = ImageDraw.Draw(body)
        lines = [line for line in placeholder_text.splitlines() if line.strip()]
        font = _sfont(FONT_SANS_B, 24 if len(lines) <= 2 else 19)
        line_height = 44 if len(lines) <= 2 else 34
        total_height = line_height * len(lines)
        y = (box_h - total_height) / 2 + line_height / 2
        for line in lines:
            draw.text((box_w / 2, y), _fit_text(draw, line, box_w - 100, font), font=font, fill=INK_DARK, anchor="mm")
            y += line_height
        canvas.alpha_composite(body)
    else:
        if live_image is None:
            live_image = _gradient_placeholder((960, 540), 0)
        backdrop = _fast_cover(live_image, (box_w, box_h))
        body = backdrop
        (frame_w, frame_h), offset, opening_boxes = _preview_layout(style_id)

        if not (frame_w >= box_w - 1 and frame_h >= box_h - 1):
            body = Image.blend(backdrop, Image.new("RGB", (box_w, box_h), (255, 236, 242)), 0.30)

        # Only the next empty opening (or the retake target) is live.
        active = replacement_slot
        if active is None:
            active = next((i for i, slot in enumerate(slot_images) if slot is None), None)
        for index, (opening_box, slot) in enumerate(zip(opening_boxes, slot_images)):
            left, top, right, bottom = opening_box
            size = (right - left, bottom - top)
            if index == active:
                tile = _fast_cover(live_image, size)
            elif slot is not None:
                tile = _fast_cover(slot, size)
            else:
                tile = Image.new("RGB", size, (255, 239, 243))
                ImageDraw.Draw(tile).text(
                    (size[0] // 2, size[1] // 2), str(index + 1),
                    font=_sfont(FONT_SANS_B, 18), fill=MUTED, anchor="mm",
                )
            body.paste(tile, (left, top))
        frame_overlay = _preview_frame_overlay(style_id, (frame_w, frame_h))
        body.paste(frame_overlay, offset, frame_overlay)
        canvas = body.convert("RGBA")

        overlay = Image.new("RGBA", (box_w, box_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        slot_total = len(slot_images)
        selected_index = (
            selected_slot
            if selected_slot is not None
            and 0 <= selected_slot < len(opening_boxes)
            and slot_images[selected_slot] is not None
            else None
        )
        replace_index = (
            replacement_slot
            if replacement_slot is not None
            and 0 <= replacement_slot < len(opening_boxes)
            and slot_images[replacement_slot] is not None
            else None
        )
        if (
            hover_slot is not None
            and 0 <= hover_slot < len(opening_boxes)
            and slot_images[hover_slot] is not None
            and hover_slot != selected_index
            and hover_slot != replace_index
        ):
            _draw_slot_hover(draw, opening_boxes[hover_slot])
        if replace_index is not None:
            _draw_slot_highlight(draw, opening_boxes[replace_index], label="待替换", armed=True)
            _status_badge(draw, box_w - 58, 90, f"待替换 · 第 {replace_index + 1} 张", ok=False)
        elif selected_index is not None:
            _draw_slot_highlight(draw, opening_boxes[selected_index], label="已选中", armed=False)
            _status_badge(draw, box_w - 58, 90, f"已选中 · 第 {selected_index + 1} 张", ok=False)
        elif complete:
            _status_badge(draw, box_w - 58, 91, f"{slot_total} / {slot_total} 已完成", ok=True)
        else:
            if burst_active:
                _status_badge(draw, box_w - 58, 90, f"连拍中 · {max(1, burst_count)} 张", ok=False)
        if active is not None and replacement_slot is None and active < len(opening_boxes):
            left, top, right, bottom = opening_boxes[active]
            _live_badge(draw, (left + right) // 2 - 34, top + 6)
        if countdown_remaining is not None:
            draw.rectangle((0, 0, box_w, box_h), fill=(79, 28, 45, 86))
            cx, cy = box_w // 2, box_h // 2 - 8
            draw.ellipse((cx - 76, cy - 76, cx + 76, cy + 76), fill=(118, 45, 68, 200), outline=WHITE, width=5)
            draw.text((cx, cy - 5), str(countdown_remaining), font=_sfont(FONT_SERIF, 92), fill=WHITE, anchor="mm")
            draw.text((cx, cy + 106), "保持姿势，准备微笑", font=_sfont(FONT_SANS_B, 16), fill=WHITE, anchor="mm")
        if flash_alpha > 0:
            white = int(255 * max(0.0, min(1.0, flash_alpha)))
            draw.rectangle((0, 0, box_w, box_h), fill=(255, 255, 255, white))
        canvas.alpha_composite(overlay)

    mask = rounded_mask((box_w, box_h), 24)
    alpha = ImageChops.multiply(canvas.getchannel("A"), mask)
    canvas.putalpha(alpha)
    border = Image.new("RGBA", (box_w, box_h), (0, 0, 0, 0))
    bd = ImageDraw.Draw(border)
    bd.rounded_rectangle((1.5, 1.5, box_w - 2.5, box_h - 2.5), radius=23, outline=(255, 255, 255, 214), width=3)
    canvas.alpha_composite(border)
    return canvas


# ---------------------------------------------------------------------------
# Result page


def _fit_contain_rgba(image: Image.Image, max_size: tuple[int, int]) -> Image.Image:
    scale = min(max_size[0] / image.width, max_size[1] / image.height)
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    return image.resize(size, Image.Resampling.LANCZOS)


def build_result_scene(
    *,
    result_image: Image.Image | None,
    frame_label: str,
    saved_name: str,
    hover: str | None = None,
    pressed: str | None = None,
    sound_enabled: bool = True,
) -> Scene:
    page = _frame_page_shell("Your Masterpiece").copy()
    _draw_global_buttons(page, hover, sound_enabled)
    if hover == "global_back":
        _draw_back_hover(page)

    panel_layer = Image.new("RGBA", page.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(panel_layer)
    draw.rounded_rectangle((118, 212, 760, 742), radius=28, fill=(255, 250, 247, 150), outline=(255, 255, 255, 200), width=2)
    page.alpha_composite(panel_layer)

    if result_image is not None:
        fitted = _fit_contain_rgba(result_image.convert("RGBA"), (590, 470))
        x = 439 - fitted.width // 2
        y = 477 - fitted.height // 2
        _soft_shadow(page, (x, y, x + fitted.width, y + fitted.height), 16, blur=14, offset=8, alpha=62)
        composite_rounded(page, fitted, (x, y), 14)
        border = Image.new("RGBA", page.size, (0, 0, 0, 0))
        bd = ImageDraw.Draw(border)
        bd.rounded_rectangle((x, y, x + fitted.width, y + fitted.height), radius=14, outline=(255, 255, 255, 220), width=3)
        page.alpha_composite(border)
    else:
        layer = Image.new("RGBA", page.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        draw.text((439, 477), "成品生成中…", font=_sfont(FONT_SANS_B, 22), fill=MUTED, anchor="mm")
        page.alpha_composite(layer)

    info_layer = Image.new("RGBA", page.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(info_layer)
    draw.text((965, 250), frame_label, font=_sfont(FONT_SANS_B, 24), fill=INK_DARK, anchor="mm")
    draw.text((965, 282), "FRAMED PHOTO", font=_sfont(FONT_SANS_B, 11), fill=MUTED, anchor="mm")
    draw.text((965, 330), "成品已自动保存", font=_sfont(FONT_SANS_B, 13), fill=DEEP_ROSE, anchor="mm")
    name_font = _sfont(FONT_SANS, 11)
    draw.text((965, 354), _fit_text(draw, saved_name, 320, name_font), font=name_font, fill=MUTED, anchor="mm")
    draw.text((965, 374), "output / collages", font=name_font, fill=MUTED, anchor="mm")
    page.alpha_composite(info_layer)

    buttons = (
        ("result_collage", 965, 456, "进入趣味拼贴", "primary", 280, 56, 20),
        ("result_folder", 965, 524, "打开成品文件夹", "secondary", 280, 48, 16),
        ("result_retake_single", 894, 588, "单张重拍", "secondary", 134, 48, 16),
        ("result_retake", 1036, 588, "整组重拍", "secondary", 134, 48, 16),
        ("result_home", 965, 652, "返回首页", "secondary", 280, 48, 16),
    )
    hotspots: list[Hotspot] = [_back_hotspot(), *_global_hotspots()]
    for button_id, cx, cy, label, kind, width, height, font_size in buttons:
        if pressed == button_id:
            state = "pressed"
        elif hover == button_id:
            state = "hover"
        else:
            state = "enabled"
        box = (
            cx - width // 2,
            cy - height // 2,
            cx + width // 2,
            cy + height // 2,
        )
        if kind == "primary":
            draw_pill_button(
                page,
                cx,
                cy,
                label,
                state=state,
                width=width,
                height=height,
                font_size=font_size,
            )
            hotspots.append(Hotspot(button_id, box))
        else:
            draw_secondary_button(
                page,
                cx,
                cy,
                label,
                state=state,
                width=width,
                height=height,
                font_size=font_size,
            )
            hotspots.append(Hotspot(button_id, box))
    return Scene(page, tuple(hotspots))


# ---------------------------------------------------------------------------
# Capture slot selection helpers


@lru_cache(maxsize=64)
def _preview_layout(
    style_id: str,
) -> tuple[
    tuple[int, int],
    tuple[int, int],
    tuple[tuple[int, int, int, int], ...],
]:
    box_w, box_h = PREVIEW_SIZE
    box = frame_content_box(style_id)
    content_w, content_h = box[2] - box[0], box[3] - box[1]
    scale = min(box_w / content_w, box_h / content_h)
    frame_w = max(1, int(round(content_w * scale)))
    frame_h = max(1, int(round(content_h * scale)))
    offset = ((box_w - frame_w) // 2, (box_h - frame_h) // 2)
    openings = _preview_openings(style_id, (frame_w, frame_h))
    # Use preview coordinates for pixels, highlights and mouse hit boxes alike.
    dx, dy = offset
    return (frame_w, frame_h), offset, tuple(
        (l + dx, t + dy, r + dx, b + dy) for l, t, r, b in openings
    )


def capture_slot_boxes(style_id: str) -> tuple[tuple[int, int, int, int], ...]:
    """Return slot hit rectangles in capture-page canvas coordinates."""
    _frame_size, _, openings = _preview_layout(style_id)
    left, top = PREVIEW_BOX[:2]
    return tuple(
        (
            left + box[0],
            top + box[1],
            left + box[2],
            top + box[3],
        )
        for box in openings
    )


def _draw_slot_hover(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int]) -> None:
    left, top, right, bottom = box
    if right - left < 12 or bottom - top < 12:
        return
    inset = 3
    radius = max(6, min(16, min(right - left, bottom - top) // 10))
    draw.rounded_rectangle(
        (left + inset, top + inset, right - inset, bottom - inset),
        radius=radius,
        fill=(255, 255, 255, 38),
        outline=(255, 255, 255, 236),
        width=3,
    )


def _draw_slot_highlight(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    *,
    label: str,
    armed: bool,
) -> None:
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    if width < 16 or height < 16:
        return
    inset = max(2, min(5, min(width, height) // 20))
    x0, y0, x1, y1 = left + inset, top + inset, right - inset, bottom - inset
    inner_w, inner_h = x1 - x0, y1 - y0
    radius = max(6, min(18, inner_w // 10, inner_h // 10))
    tint = (183, 71, 103, 72) if armed else (255, 244, 248, 48)
    draw.rounded_rectangle(
        (x0, y0, x1, y1),
        radius=radius,
        fill=tint,
        outline=DEEP_ROSE,
        width=6 if armed else 5,
    )
    stroke = 4 if armed else 3
    if inner_w > stroke * 2 + 10 and inner_h > stroke * 2 + 10:
        draw.rounded_rectangle(
            (x0 + stroke, y0 + stroke, x1 - stroke, y1 - stroke),
            radius=max(3, radius - stroke),
            outline=(255, 255, 255, 246),
            width=3 if armed else 2,
        )

    font_size = 12 if inner_w >= 112 else 11
    pad_x = 9 if inner_w >= 112 else 7
    font = _sfont(FONT_SANS_B, font_size)
    badge_w = int(draw.textlength(label, font=font)) + pad_x * 2
    while badge_w > inner_w - 14 and font_size > 9:
        font_size -= 1
        pad_x = max(5, pad_x - 1)
        font = _sfont(FONT_SANS_B, font_size)
        badge_w = int(draw.textlength(label, font=font)) + pad_x * 2
    badge_h = font_size + 12
    bx0 = x0 + 8
    by0 = y0 + 8
    badge_box = (bx0, by0, bx0 + badge_w, by0 + badge_h)
    if armed:
        fill, text_fill, outline = (255, 250, 247, 246), DEEP_ROSE, DEEP_ROSE
    else:
        fill, text_fill, outline = DEEP_ROSE, WHITE, (255, 255, 255, 240)
    draw.rounded_rectangle(
        badge_box,
        radius=badge_h / 2,
        fill=fill,
        outline=outline,
        width=2,
    )
    draw.text(
        (bx0 + badge_w / 2, by0 + badge_h / 2 - 1),
        label,
        font=font,
        fill=text_fill,
        anchor="mm",
    )


@dataclass(frozen=True)
class Dialog:
    title: str
    message: str
    confirm: str | None = None


def _button_state(key: str, hover: str | None, pressed: str | None, enabled: bool = True) -> str:
    if not enabled:
        return "disabled"
    if pressed == key:
        return "pressed"
    return "hover" if hover == key else "enabled"


def build_dialog_scene(
    base: Image.Image, dialog: Dialog, *, hover: str | None = None, pressed: str | None = None,
) -> Scene:
    """Only the modal controls receive input while the original page is dimmed."""
    page = Image.alpha_composite(base.convert("RGBA"), Image.new("RGBA", base.size, (70, 30, 48, 105)))
    box = (356, 298, 924, 604)
    _soft_shadow(page, box, 30, blur=18, alpha=90)
    draw = ImageDraw.Draw(page)
    draw.rounded_rectangle(box, radius=30, fill=CARD_BG, outline=WHITE, width=4)
    draw.rounded_rectangle((570, 289, 710, 311), radius=3, fill=BUTTON_PINK)
    draw.text((640, 358), dialog.title, font=_font(FONT_SANS_B, 26), fill=DEEP_ROSE, anchor="mm")
    font = _font(FONT_SANS, 17)
    lines = [""]
    for char in dialog.message.strip()[:240]:
        if char == "\n" or draw.textlength(lines[-1] + char, font=font) > 476:
            lines.append("")
        if char != "\n":
            lines[-1] += char
    if len(lines) > 4:
        lines = lines[:4]
        lines[-1] = _fit_text(draw, lines[-1] + "…", 476, font)
    for i, line in enumerate(lines):
        draw.text((640, 442 + (i - (len(lines) - 1) / 2) * 26), line, font=font, fill=INK, anchor="mm")
    controls = []
    if dialog.confirm:
        draw_secondary_button(page, 536, 548, "取消", width=184, height=50,
                              state=_button_state("dialog_cancel", hover, pressed))
        controls.append(Hotspot("dialog_cancel", (444, 523, 628, 573)))
    x = 744 if dialog.confirm else 640
    draw_pill_button(page, x, 548, dialog.confirm or "我知道了", width=184, height=50,
                     font_size=18, state=_button_state("dialog_ok", hover, pressed))
    controls.append(Hotspot("dialog_ok", (x - 92, 523, x + 92, 573)))
    return Scene(page, tuple(controls))

# ---------------------------------------------------------------------------
# M3 collage editor

ZOOM_TRACK = (710, 574, 1034, 610)


def collage_layout(template: CollageTemplate) -> tuple[int, int, float]:
    width, height = template.size
    scale = min(508 / width, 502 / height)
    return 378 - round(width * scale / 2), 455 - round(height * scale / 2), scale


def _draw_collage_preview(
    page: Image.Image, draft: CollageDraft, hover: str | None, pressed: str | None,
) -> list[Hotspot]:
    draw = ImageDraw.Draw(page)
    draw.rounded_rectangle((105, 182, 651, 768), 24, fill=CARD_BG, outline=WHITE, width=2)
    x, y, scale = collage_layout(draft.template)
    image = draft.preview()
    size = (round(image.width * scale), round(image.height * scale))
    _soft_shadow(page, (x, y, x + size[0], y + size[1]), 8, blur=10, alpha=50)
    page.paste(image.resize(size, Image.Resampling.LANCZOS), (x, y))
    hotspots = []
    for i, opening in enumerate(draft.template.openings):
        left = x + round(opening.x * scale)
        top = y + round(opening.y * scale)
        right = x + round((opening.x + opening.width) * scale)
        bottom = y + round((opening.y + opening.height) * scale)
        box = (left, top, right, bottom)
        key = f"collage_slot:{i}"
        hotspots.append(Hotspot(key, box))
        active = i == draft.selected
        if draft.images[i] is None:
            cx, cy = (left + right) // 2, (top + bottom) // 2
            draw.rectangle(box, fill="#FFE4EB" if active or key == hover else "#FFF4F6")
            draw.ellipse((cx - 17, cy - 25, cx + 17, cy + 9), fill=WHITE, outline=CARD_BORDER)
            draw.line((cx - 8, cy - 8, cx + 8, cy - 8), fill=DEEP_ROSE, width=2)
            draw.line((cx, cy - 16, cx, cy), fill=DEEP_ROSE, width=2)
            draw.text((cx, cy + 25), f"第 {i + 1} 格", font=_font(FONT_SANS_B, 14), fill=INK, anchor="mm")
        if active or key in (hover, pressed):
            color = INK_DARK if key == pressed else DEEP_ROSE if active else CARD_HOVER
            draw.rectangle(box, outline=color, width=3)
            draw.rounded_rectangle((left, top, left + 30, top + 26), 5, fill=color)
            draw.text((left + 15, top + 13), str(i + 1), font=_font(FONT_SANS_B, 14), fill=WHITE, anchor="mm")
    n = len(draft.photos)
    count = n - draft.photos.count(None)
    draw.text((378, 737), f"{draft.template.name}   ·   已填 {count} / {n} 格",
              font=_font(FONT_SANS_B, 16), fill=INK_DARK, anchor="mm")
    return hotspots


def _draw_collage_choices(
    page: Image.Image, draft: CollageDraft, sources: Sequence[tuple[str, Path]],
    hover: str | None, pressed: str | None,
) -> list[Hotspot]:
    draw = ImageDraw.Draw(page)
    hotspots = []
    for y, label in ((204, "选择模板"), (365, "选择照片")):
        draw.text((686, y), label, font=_font(FONT_SANS_B, 20), fill=INK_DARK, anchor="lm")
    for i, template in enumerate(COLLAGE_TEMPLATES):
        key = f"template:{template.id}"
        active = draft.template == template
        x = 686 + i * 164
        box = (x, 230, x + 150, 334)
        hotspots.append(Hotspot(key, box))
        draw.rounded_rectangle(box, 16, fill=BUTTON_DISABLED if pressed == key else CARD_BG,
                               outline=DEEP_ROSE if active else CARD_HOVER if hover == key else WHITE, width=3)
        thumb = _asset(str(template.path)).copy()
        thumb.thumbnail((92, 58), Image.Resampling.LANCZOS)
        draw.rectangle((x + 75 - thumb.width // 2, 240, x + 75 + thumb.width // 2, 298), fill=CARD_BORDER)
        page.alpha_composite(thumb, (x + 75 - thumb.width // 2, 240))
        draw.text((x + 75, 313), template.name, font=_font(FONT_SANS_B, 15), fill=INK_DARK, anchor="mm")
        if active:
            _draw_check_badge(draw, x + 130, 250, 11)
    for i, (label, path) in enumerate(sources):
        key = f"source:{i}"
        x = 686 + i * 122
        box = (x, 393, x + 112, 490)
        hotspots.append(Hotspot(key, box))
        selected = path == draft.paths[draft.selected]
        draw.rounded_rectangle(box, 13, fill=WHITE, outline=DEEP_ROSE if selected else WHITE, width=3)
        try:
            thumb = _photo_thumb(*_recent_stat(path), (102, 62))
            composite_rounded(page, thumb, (x + 5, 398), 10)
        except (OSError, ValueError, Image.DecompressionBombError):
            draw.text((x + 56, 429), "无法预览", font=_font(FONT_SANS, 13), fill=MUTED, anchor="mm")
        draw.text((x + 56, 474), label, font=_font(FONT_SANS_B, 14), fill=INK_DARK, anchor="mm")
        if key in (hover, pressed):
            draw.rounded_rectangle(box, 13, outline=INK_DARK if key == pressed else CARD_HOVER, width=3)
    if not sources:
        draw.rounded_rectangle((686, 393, 1164, 490), 15, fill=CARD_BG)
        draw.text((925, 441), "暂无最近照片，请从本地选择图片", font=_font(FONT_SANS, 17), fill=INK, anchor="mm")
    return hotspots


def build_collage_scene(
    draft: CollageDraft, sources: Sequence[tuple[str, Path]], *,
    hover: str | None = None, pressed: str | None = None, sound_enabled: bool = True,
    busy: str | None = None, show_saved: bool = False,
) -> Scene:
    page = _frame_page_shell("Fun Collage").copy()
    _draw_global_buttons(page, hover, sound_enabled)
    if hover == "global_back":
        _draw_back_hover(page)
    hotspots = [_back_hotspot(), *_global_hotspots()]
    draw = ImageDraw.Draw(page)
    draw.text((640, 125), "趣 味 拼 贴", font=_font(FONT_SANS_B, 18), fill=DEEP_ROSE, anchor="mm")

    def button(key: str, label: str, x: int, y: int, width: int, height: int,
               enabled: bool = True, primary: bool = False) -> None:
        state = _button_state(key, hover, pressed, enabled and not busy)
        painter = draw_pill_button if primary else draw_secondary_button
        painter(page, x, y, label, width=width, height=height, state=state, font_size=20 if primary else 16)
        hotspots.append(Hotspot(key, (x - width // 2, y - height // 2, x + width // 2, y + height // 2), enabled))

    if show_saved and draft.saved:
        path, image = draft.saved
        draw.rounded_rectangle((112, 183, 750, 767), 26, fill=CARD_BG, outline=WHITE, width=2)
        page.paste(image, (431 - image.width // 2, 475 - image.height // 2))
        _draw_check_badge(draw, 966, 270, 27)
        draw.text((966, 334), "拼贴已保存", font=_font(FONT_SANS_B, 28), fill=DEEP_ROSE, anchor="mm")
        draw.text((966, 383), path.name, font=_font(FONT_SANS, 15), fill=INK_DARK, anchor="mm")
        draw.text((966, 412), "output / collages", font=_font(FONT_SANS, 15), fill=INK, anchor="mm")
        label = "返回成品页" if draft.return_page == "result" else "返回拍照页"
        button("collage_done", label, 966, 510, 288, 56, primary=True)
        button("collage_edit", "继续编辑", 966, 582, 288, 50)
        button("collage_folder", "打开成品文件夹", 966, 647, 288, 50)
        return Scene(page, tuple(hotspots))

    hotspots.extend(_draw_collage_preview(page, draft, hover, pressed))
    hotspots.extend(_draw_collage_choices(page, draft, sources, hover, pressed))
    button("collage_local", "选择本地图片", 1086, 365, 156, 40)
    path = draft.paths[draft.selected]
    filled = path is not None
    label = next((name for name, p in sources if p == path), path.name if path else "未选择照片")
    font = _font(FONT_SANS_B, 17)
    text = _fit_text(draw, f"第 {draft.selected + 1} 格   ·   {label}", 370, font)
    draw.text((686, 535), text, font=font, fill=INK_DARK, anchor="lm")
    zoom = draft.view.zoom
    draw.text((1164, 535), f"{zoom:.0%}", font=font, fill=DEEP_ROSE if filled else MUTED, anchor="rm")
    left, top, right, bottom = ZOOM_TRACK
    y = (top + bottom) // 2
    knob = round(left + (right - left) * (zoom - MIN_ZOOM) / (MAX_ZOOM - MIN_ZOOM))
    draw.line((left, y, right, y), fill=WHITE, width=7)
    draw.line((left, y, knob, y), fill=SOFT_ROSE, width=7)
    color = DEEP_ROSE if filled else BUTTON_DISABLED_TEXT
    if filled and hover == "collage_zoom":
        color = BUTTON_PRESSED
    radius = 14 if pressed == "collage_zoom" else 11
    draw.ellipse((knob - radius, y - radius, knob + radius, y + radius), fill=color, outline=WHITE, width=3)
    hotspots.append(Hotspot("collage_zoom", (left - 12, top, right + 12, bottom), filled))
    button("collage_reset", "重置", 1114, y, 100, 42, filled)
    button("collage_delete", "删除本格", 799, 654, 226, 46, filled)
    button("collage_clear", "清空拼贴", 1051, 654, 226, 46, any(draft.images))
    missing = draft.photos.count(None)
    label = "查看已保存的拼贴" if draft.saved else "保存拼贴"
    if missing:
        label = f"保存拼贴（还差 {missing} 张）"
    button("collage_save", busy or label, 925, 734, 476, 58, not missing, primary=True)
    hint = "点击左侧格子，再选照片填入或替换   ·   拖动照片取景，滚轮或滑杆缩放"
    draw.text((640, 833), hint, font=_font(FONT_SANS_B, 16), fill=INK_DARK, anchor="mm")
    if busy:
        hotspots = [Hotspot(h.id, h.box, False) for h in hotspots]
    return Scene(page, tuple(hotspots))

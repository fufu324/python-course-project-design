"""Generate original backgrounds and transparent AR assets for M0-M2."""

from __future__ import annotations

import math
import random
import struct
import wave
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageChops, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
BACKGROUND_DIR = ROOT / "assets" / "backgrounds"
ACCESSORY_DIR = ROOT / "assets" / "accessories"
SOUND_DIR = ROOT / "assets" / "sounds"

Color = tuple[int, int, int]
RGBA = tuple[int, int, int, int]


def _vertical_gradient(size: tuple[int, int], top: Color, bottom: Color) -> Image.Image:
    width, height = size
    image = Image.new("RGB", size)
    draw = ImageDraw.Draw(image)
    for y in range(height):
        t = y / max(1, height - 1)
        color = tuple(int(round(a + (b - a) * t)) for a, b in zip(top, bottom))
        draw.line((0, y, width, y), fill=color)
    return image


def _gradient_mask(
    size: tuple[int, int],
    mask: Image.Image,
    top: RGBA,
    bottom: RGBA,
) -> Image.Image:
    gradient = Image.new("RGBA", size)
    draw = ImageDraw.Draw(gradient)
    width, height = size
    for y in range(height):
        t = y / max(1, height - 1)
        color = tuple(int(round(a + (b - a) * t)) for a, b in zip(top, bottom))
        draw.line((0, y, width, y), fill=color)
    gradient.putalpha(ImageChops.multiply(gradient.getchannel("A"), mask))
    return gradient


def _cloud_layer(size: tuple[int, int], clouds: Iterable[tuple[int, int, int, int, RGBA]], blur: int = 16) -> Image.Image:
    width, height = size
    layer = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for cx, cy, rx, ry, color in clouds:
        draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=color)
    return layer.filter(ImageFilter.GaussianBlur(blur)) if blur > 0 else layer


def make_sunset_coast() -> None:
    width, height = 1280, 720
    image = _vertical_gradient((width, height), (88, 118, 137), (248, 177, 111))
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Diffuse sunset light.
    for radius, alpha in ((250, 28), (185, 44), (135, 70)):
        draw.ellipse(
            (910 - radius, 314 - radius, 910 + radius, 314 + radius),
            fill=(255, 217, 145, alpha),
        )
    overlay = overlay.filter(ImageFilter.GaussianBlur(22))
    image = Image.alpha_composite(image.convert("RGBA"), overlay)
    draw = ImageDraw.Draw(image)
    draw.ellipse((832, 236, 988, 392), fill=(255, 229, 168, 255))

    clouds = _cloud_layer(
        (width, height),
        (
            (180, 158, 170, 30, (242, 213, 193, 62)),
            (340, 132, 110, 22, (255, 230, 206, 48)),
            (720, 188, 145, 27, (255, 221, 193, 52)),
            (1120, 154, 180, 34, (229, 197, 186, 50)),
            (570, 96, 90, 18, (255, 235, 216, 38)),
        ),
        blur=22,
    )
    image = Image.alpha_composite(image, clouds)

    # Distant coastline and sea.
    draw = ImageDraw.Draw(image)
    draw.polygon(
        [(0, 410), (0, 366), (115, 346), (255, 378), (382, 399), (0, 414)],
        fill=(75, 104, 106, 255),
    )
    draw.polygon(
        [(900, 409), (1020, 378), (1138, 366), (1280, 342), (1280, 416)],
        fill=(80, 106, 107, 255),
    )
    sea = _vertical_gradient((width, height - 405), (76, 158, 163), (25, 91, 109))
    image.paste(sea.convert("RGBA"), (0, 405))

    reflection = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    reflection_draw = ImageDraw.Draw(reflection)
    for index, (y, half_width) in enumerate(
        ((424, 42), (446, 62), (474, 88), (510, 116), (552, 142), (594, 170))
    ):
        alpha = max(22, 88 - index * 10)
        reflection_draw.rounded_rectangle(
            (910 - half_width, y, 910 + half_width, y + 7),
            radius=4,
            fill=(255, 223, 161, alpha),
        )
    reflection = reflection.filter(ImageFilter.GaussianBlur(5))
    image = Image.alpha_composite(image, reflection)

    # Foreground deck with edges kept away from the central subject area.
    draw = ImageDraw.Draw(image)
    draw.polygon([(0, 720), (0, 602), (188, 584), (334, 720)], fill=(84, 66, 54, 255))
    draw.polygon([(1280, 720), (1280, 602), (1092, 584), (946, 720)], fill=(84, 66, 54, 255))
    draw.line((0, 603, 188, 585), fill=(190, 145, 103, 255), width=5)
    draw.line((1280, 603, 1092, 585), fill=(190, 145, 103, 255), width=5)
    for x in (42, 118, 1128, 1208):
        draw.line((x, 612, x - 38 if x < 640 else x + 38, 720), fill=(70, 54, 46, 210), width=3)

    # Subtle warm haze over the waterline.
    haze = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    haze_draw = ImageDraw.Draw(haze)
    haze_draw.rectangle((0, 386, width, 428), fill=(255, 205, 145, 48))
    haze = haze.filter(ImageFilter.GaussianBlur(16))
    image = Image.alpha_composite(image, haze).convert("RGB")

    BACKGROUND_DIR.mkdir(parents=True, exist_ok=True)
    image.save(BACKGROUND_DIR / "sunset_coast.png", optimize=True)


def _make_leaf(angle: float, color: tuple[int, int, int, int]) -> Image.Image:
    leaf = Image.new("RGBA", (220, 220), (0, 0, 0, 0))
    leaf_draw = ImageDraw.Draw(leaf)
    leaf_draw.ellipse((66, 18, 154, 202), fill=color)
    leaf_draw.line((110, 35, 110, 195), fill=(34, 81, 63, 110), width=3)
    return leaf.rotate(angle, resample=Image.Resampling.BICUBIC)


def make_garden_cafe() -> None:
    width, height = 1280, 720
    image = _vertical_gradient((width, height), (224, 229, 216), (188, 202, 187)).convert("RGBA")
    draw = ImageDraw.Draw(image)

    # Soft wall paneling.
    for x in (458, 532, 748, 822):
        draw.line((x, 68, x, 510), fill=(132, 151, 139, 24), width=3)
    draw.rectangle((0, 505, width, 720), fill=(178, 151, 126, 255))
    draw.rectangle((0, 505, width, 526), fill=(138, 115, 94, 255))

    # Two arched windows with green garden light.
    for x1, x2 in ((58, 382), (898, 1222)):
        outer = (x1 - 20, 76, x2 + 20, 505)
        radius = (x2 - x1) // 2
        draw.rounded_rectangle(outer, radius=radius, fill=(243, 239, 222, 255))
        frame = (x1, 98, x2, 487)
        draw.rounded_rectangle(frame, radius=radius - 22, fill=(112, 157, 139, 255))

        window = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        window_draw = ImageDraw.Draw(window)
        window_mask = Image.new("L", (width, height), 0)
        mask_draw = ImageDraw.Draw(window_mask)
        mask_draw.rounded_rectangle((x1 + 12, 110, x2 - 12, 476), radius=radius - 34, fill=255)
        for cx, cy, rx, ry, color in (
            (x1 + 48, 202, 92, 138, (83, 139, 101, 255)),
            (x2 - 38, 220, 104, 150, (103, 158, 112, 255)),
            ((x1 + x2) // 2, 172, 112, 130, (149, 190, 135, 255)),
            (x1 + 95, 350, 110, 145, (69, 126, 93, 255)),
            (x2 - 75, 366, 115, 155, (86, 143, 101, 255)),
            ((x1 + x2) // 2, 302, 96, 169, (121, 173, 118, 255)),
        ):
            window_draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=color)
        sun_glow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        sun_draw = ImageDraw.Draw(sun_glow)
        sun_draw.ellipse((x1 + 124, 145, x1 + 220, 241), fill=(255, 239, 176, 115))
        window = Image.alpha_composite(window, sun_glow.filter(ImageFilter.GaussianBlur(18)))
        window.putalpha(window_mask)
        image = Image.alpha_composite(image, window)
        draw = ImageDraw.Draw(image)
        mid_x = (x1 + x2) // 2
        draw.line((mid_x, 112, mid_x, 482), fill=(243, 239, 222, 255), width=10)
        draw.line((x1 + 8, 306, x2 - 8, 306), fill=(243, 239, 222, 255), width=10)
        draw.rectangle((x1 - 28, 482, x2 + 28, 510), fill=(151, 124, 101, 255))

    # Central arched niche and pendant lights.
    draw.rounded_rectangle((488, 102, 792, 505), radius=150, fill=(211, 219, 205, 255), outline=(147, 164, 149, 120), width=4)
    draw.rounded_rectangle((516, 142, 764, 505), radius=120, fill=(202, 213, 198, 255))
    for x, y in ((544, 190), (602, 142), (662, 122), (722, 146), (782, 194)):
        draw.line((x, 0, x, y), fill=(80, 100, 91, 180), width=3)
        glow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        glow_draw = ImageDraw.Draw(glow)
        glow_draw.ellipse((x - 38, y - 30, x + 38, y + 46), fill=(255, 217, 139, 70))
        image = Image.alpha_composite(image, glow.filter(ImageFilter.GaussianBlur(14)))
        draw = ImageDraw.Draw(image)
        draw.ellipse((x - 13, y - 5, x + 13, y + 20), fill=(255, 228, 160, 255))

    # Side plants.
    for base_x in (426, 854):
        draw.polygon(
            [(base_x - 32, 470), (base_x + 32, 470), (base_x + 23, 545), (base_x - 23, 545)],
            fill=(181, 102, 72, 255),
        )
        for offset, angle in ((-28, -25), (0, 2), (28, 27)):
            leaf_image = _make_leaf(angle, (66, 125, 90, 255))
            image.alpha_composite(leaf_image, (base_x + offset - 110, 315))

    draw = ImageDraw.Draw(image)
    # Perspective floor tiles.
    vanishing_x, vanishing_y = 640, 505
    for bottom_x in range(-260, 1541, 130):
        draw.line((vanishing_x, vanishing_y, bottom_x, 720), fill=(124, 101, 83, 78), width=2)
    for y in (550, 608, 680):
        draw.line((0, y, width, y), fill=(124, 101, 83, 72), width=2)
    # Keep the center calmer for the foreground person.
    draw.ellipse((340, 570, 940, 706), fill=(190, 163, 136, 70))

    result = image.convert("RGB")
    BACKGROUND_DIR.mkdir(parents=True, exist_ok=True)
    result.save(BACKGROUND_DIR / "garden_cafe.png", optimize=True)


def _line_polygon(draw: ImageDraw.ImageDraw, points: list[tuple[int, int]], fill: RGBA, width: int) -> None:
    closed = points + [points[0]]
    draw.line(closed, fill=fill, width=width, joint="curve")
    radius = width // 2
    for x, y in points:
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=fill)


def _quadratic_curve(
    start: tuple[int, int],
    control: tuple[int, int],
    end: tuple[int, int],
    steps: int = 24,
) -> list[tuple[int, int]]:
    points: list[tuple[int, int]] = []
    for index in range(steps + 1):
        t = index / steps
        x = (1 - t) ** 2 * start[0] + 2 * (1 - t) * t * control[0] + t**2 * end[0]
        y = (1 - t) ** 2 * start[1] + 2 * (1 - t) * t * control[1] + t**2 * end[1]
        points.append((int(round(x)), int(round(y))))
    return points


def _mirror_x(points: list[tuple[int, int]], width: int) -> list[tuple[int, int]]:
    return [(width - x, y) for x, y in points]


ACCESSORY_SIZE = (1024, 480)


def _save_supersampled(
    image: Image.Image,
    path: Path,
    size: tuple[int, int] = ACCESSORY_SIZE,
) -> None:
    ACCESSORY_DIR.mkdir(parents=True, exist_ok=True)
    image.resize(size, Image.Resampling.LANCZOS).save(path, optimize=True)




def _cubic_curve(
    start: tuple[float, float],
    control_a: tuple[float, float],
    control_b: tuple[float, float],
    end: tuple[float, float],
    steps: int = 12,
) -> list[tuple[int, int]]:
    points: list[tuple[int, int]] = []
    for index in range(steps + 1):
        t = index / steps
        inverse = 1.0 - t
        x = (
            inverse**3 * start[0]
            + 3.0 * inverse**2 * t * control_a[0]
            + 3.0 * inverse * t**2 * control_b[0]
            + t**3 * end[0]
        )
        y = (
            inverse**3 * start[1]
            + 3.0 * inverse**2 * t * control_a[1]
            + 3.0 * inverse * t**2 * control_b[1]
            + t**3 * end[1]
        )
        point = (int(round(x)), int(round(y)))
        if not points or points[-1] != point:
            points.append(point)
    return points


def _curved_polygon(
    segments: Iterable[
        tuple[
            tuple[float, float],
            tuple[float, float],
            tuple[float, float],
            tuple[float, float],
        ]
    ],
    *,
    steps: int = 12,
) -> list[tuple[int, int]]:
    points: list[tuple[int, int]] = []
    for start, control_a, control_b, end in segments:
        curve = _cubic_curve(start, control_a, control_b, end, steps=steps)
        if points and curve and points[-1] == curve[0]:
            curve = curve[1:]
        points.extend(curve)
    if len(points) > 1 and points[0] == points[-1]:
        points.pop()
    return points


def _rotated_ellipse_points(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    angle_degrees: float,
    steps: int = 28,
) -> list[tuple[int, int]]:
    angle = math.radians(angle_degrees)
    cos_angle = math.cos(angle)
    sin_angle = math.sin(angle)
    points: list[tuple[int, int]] = []
    for index in range(steps):
        theta = 2.0 * math.pi * index / steps
        local_x = rx * math.cos(theta)
        local_y = ry * math.sin(theta)
        x = cx + local_x * cos_angle - local_y * sin_angle
        y = cy + local_x * sin_angle + local_y * cos_angle
        points.append((int(round(x)), int(round(y))))
    return points


def _add_lens_reflection(
    image: Image.Image,
    lens_mask: Image.Image,
    scale: int,
    polygons: Iterable[tuple[Iterable[tuple[int, int]], RGBA]],
) -> Image.Image:
    reflection = Image.new("RGBA", image.size, (0, 0, 0, 0))
    reflection_draw = ImageDraw.Draw(reflection)
    for polygon, color in polygons:
        reflection_draw.polygon(
            [(x * scale, y * scale) for x, y in polygon],
            fill=color,
        )
    reflection.putalpha(ImageChops.multiply(reflection.getchannel("A"), lens_mask))
    return Image.alpha_composite(image, reflection)


def make_round_glasses() -> None:
    scale = 4
    logical_width, logical_height = ACCESSORY_SIZE
    width, height = logical_width * scale, logical_height * scale

    def s(points: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
        return [(x * scale, y * scale) for x, y in points]

    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    centers = ((266, 244), (758, 244))
    radius = 190
    frame = (24, 27, 31, 255)
    bridge_color = (26, 29, 33, 255)

    for cx, cy in centers:
        lens_mask = Image.new("L", (width, height), 0)
        ImageDraw.Draw(lens_mask).ellipse(
            (
                (cx - radius + 6) * scale,
                (cy - radius + 6) * scale,
                (cx + radius - 6) * scale,
                (cy + radius - 6) * scale,
            ),
            fill=255,
        )
        lens_fill = _gradient_mask(
            (width, height),
            lens_mask,
            (226, 238, 246, 20),
            (255, 255, 255, 5),
        )
        image = Image.alpha_composite(image, lens_fill)
        image = _add_lens_reflection(
            image,
            lens_mask,
            scale,
            (
                (
                    [
                        (cx - 116, cy - 154),
                        (cx - 66, cy - 154),
                        (cx - 130, cy + 154),
                        (cx - 180, cy + 154),
                    ],
                    (255, 255, 255, 22),
                ),
                (
                    [
                        (cx - 36, cy - 154),
                        (cx - 14, cy - 154),
                        (cx - 78, cy + 154),
                        (cx - 100, cy + 154),
                    ],
                    (255, 255, 255, 10),
                ),
            ),
        )

    draw = ImageDraw.Draw(image)
    for cx, cy in centers:
        draw.ellipse(
            (
                (cx - radius) * scale,
                (cy - radius) * scale,
                (cx + radius) * scale,
                (cy + radius) * scale,
            ),
            outline=frame,
            width=14 * scale,
        )
        inset = 4
        draw.arc(
            (
                (cx - radius + inset) * scale,
                (cy - radius + inset) * scale,
                (cx + radius - inset) * scale,
                (cy + radius - inset) * scale,
            ),
            start=198,
            end=256,
            fill=(113, 120, 126, 155),
            width=3 * scale,
        )
        draw.arc(
            (
                (cx - radius + inset) * scale,
                (cy - radius + inset) * scale,
                (cx + radius - inset) * scale,
                (cy + radius - inset) * scale,
            ),
            start=18,
            end=62,
            fill=(74, 80, 85, 92),
            width=2 * scale,
        )

    bridge = _quadratic_curve((451, 224), (512, 194), (573, 224), 32)
    draw.line(s(bridge), fill=bridge_color, width=14 * scale, joint="curve")
    for points in (
        [(82, 239), (50, 237), (12, 226)],
        [(942, 239), (974, 237), (1012, 226)],
    ):
        draw.line(s(points[:2]), fill=frame, width=12 * scale, joint="curve")
        draw.line(s(points[1:]), fill=frame, width=8 * scale, joint="curve")

    for cx, cy in ((82, 239), (942, 239)):
        draw.ellipse(
            (
                (cx - 5) * scale,
                (cy - 5) * scale,
                (cx + 5) * scale,
                (cy + 5) * scale,
            ),
            fill=(126, 132, 135, 230),
        )
        draw.ellipse(
            (
                (cx - 2) * scale,
                (cy - 2) * scale,
                (cx + 2) * scale,
                (cy + 2) * scale,
            ),
            fill=(47, 51, 55, 240),
        )

    pad_outline = (170, 170, 160, 185)
    pad_fill = (225, 221, 204, 76)
    for cable, pad_cx, pad_angle in (
        ([(465, 222), (461, 242), (459, 258)], 459, -8.0),
        ([(559, 222), (563, 242), (565, 258)], 565, 8.0),
    ):
        draw.line(s(cable), fill=(154, 156, 150, 175), width=3 * scale, joint="curve")
        pad = _rotated_ellipse_points(pad_cx, 274, 8, 17, pad_angle)
        draw.polygon(s(pad), fill=pad_fill)
        draw.line(s(pad + [pad[0]]), fill=pad_outline, width=2 * scale, joint="curve")

    _save_supersampled(image, ACCESSORY_DIR / "round_glasses.png")


def make_sunglasses() -> None:
    scale = 4
    logical_width, logical_height = ACCESSORY_SIZE
    width, height = logical_width * scale, logical_height * scale

    def s(points: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
        return [(x * scale, y * scale) for x, y in points]

    left_lens = _curved_polygon(
        (
            ((96, 177), (96, 156), (118, 146), (150, 146)),
            ((150, 146), (238, 143), (330, 143), (405, 145)),
            ((405, 145), (430, 145), (447, 155), (449, 180)),
            ((449, 180), (447, 235), (441, 292), (432, 320)),
            ((432, 320), (428, 342), (414, 357), (389, 357)),
            ((389, 357), (335, 356), (240, 356), (186, 357)),
            ((186, 357), (163, 357), (147, 347), (133, 329)),
            ((133, 329), (119, 309), (108, 268), (101, 235)),
            ((101, 235), (96, 214), (96, 194), (96, 177)),
        )
    )
    right_lens = _mirror_x(left_lens, logical_width)
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))

    for lens in (left_lens, right_lens):
        mask = Image.new("L", (width, height), 0)
        ImageDraw.Draw(mask).polygon(s(lens), fill=255)
        lens_fill = _gradient_mask(
            (width, height),
            mask,
            (35, 27, 25, 220),
            (150, 102, 68, 126),
        )
        image = Image.alpha_composite(image, lens_fill)
        x1 = min(point[0] for point in lens)
        x2 = max(point[0] for point in lens)
        y1 = min(point[1] for point in lens)
        y2 = max(point[1] for point in lens)
        image = _add_lens_reflection(
            image,
            mask,
            scale,
            (
                (
                    [
                        (x1 + (x2 - x1) * 0.12, y1),
                        (x1 + (x2 - x1) * 0.31, y1),
                        (x1 + (x2 - x1) * 0.14, y2),
                        (x1 - 6, y2),
                    ],
                    (255, 250, 241, 24),
                ),
                (
                    [
                        (x1 + (x2 - x1) * 0.37, y1),
                        (x1 + (x2 - x1) * 0.45, y1),
                        (x1 + (x2 - x1) * 0.28, y2),
                        (x1 + (x2 - x1) * 0.20, y2),
                    ],
                    (255, 244, 229, 10),
                ),
            ),
        )

    draw = ImageDraw.Draw(image)
    frame = (20, 23, 25, 255)
    for lens in (left_lens, right_lens):
        _line_polygon(draw, s(lens), frame, 26 * scale)


    brow_left = _quadratic_curve((118, 155), (268, 140), (423, 151), 24)
    brow_right = _mirror_x(brow_left, logical_width)
    draw.line(s(brow_left), fill=(14, 17, 19, 255), width=9 * scale, joint="curve")
    draw.line(s(brow_right), fill=(14, 17, 19, 255), width=9 * scale, joint="curve")
    highlight = _quadratic_curve((128, 149), (270, 136), (415, 146), 24)
    draw.line(s(highlight), fill=(78, 79, 75, 92), width=3 * scale, joint="curve")
    draw.line(s(_mirror_x(highlight, logical_width)), fill=(78, 79, 75, 92), width=3 * scale, joint="curve")

    bridge = _quadratic_curve((447, 204), (512, 171), (577, 204), 30)
    draw.line(s(bridge), fill=frame, width=24 * scale, joint="curve")
    for points in (
        [(102, 180), (58, 174), (12, 163)],
        [(922, 180), (966, 174), (1012, 163)],
    ):
        draw.line(s(points), fill=frame, width=14 * scale, joint="curve")

    for cx, cy in ((120, 174), (904, 174)):
        draw.ellipse(
            (
                (cx - 7) * scale,
                (cy - 7) * scale,
                (cx + 7) * scale,
                (cy + 7) * scale,
            ),
            fill=(170, 157, 130, 235),
        )
        draw.ellipse(
            (
                (cx - 2) * scale,
                (cy - 2) * scale,
                (cx + 2) * scale,
                (cy + 2) * scale,
            ),
            fill=(91, 83, 68, 240),
        )

    _save_supersampled(image, ACCESSORY_DIR / "sun_glasses.png")


def make_cat_eye_glasses() -> None:
    scale = 4
    logical_width, logical_height = ACCESSORY_SIZE
    width, height = logical_width * scale, logical_height * scale

    def s(points: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
        return [(x * scale, y * scale) for x, y in points]

    def mirror(points: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
        return [(logical_width - x, y) for x, y in points]

    outer_left = _curved_polygon(
        (
            ((62, 153), (86, 135), (132, 130), (186, 134)),
            ((186, 134), (274, 140), (367, 148), (436, 164)),
            ((436, 164), (459, 168), (471, 185), (467, 214)),
            ((467, 214), (461, 267), (453, 321), (436, 348)),
            ((436, 348), (426, 365), (402, 374), (367, 374)),
            ((367, 374), (292, 374), (212, 374), (146, 368)),
            ((146, 368), (114, 364), (92, 344), (81, 309)),
            ((81, 309), (68, 267), (58, 218), (58, 182)),
            ((58, 182), (58, 167), (59, 158), (62, 153)),
        )
    )
    inner_left = _curved_polygon(
        (
            ((85, 174), (103, 160), (138, 157), (184, 161)),
            ((184, 161), (270, 166), (356, 174), (419, 188)),
            ((419, 188), (436, 191), (445, 205), (442, 226)),
            ((442, 226), (437, 272), (430, 314), (416, 337)),
            ((416, 337), (408, 352), (391, 356), (364, 356)),
            ((364, 356), (294, 356), (220, 356), (160, 351)),
            ((160, 351), (135, 349), (116, 332), (105, 301)),
            ((105, 301), (93, 263), (85, 223), (84, 194)),
            ((84, 194), (84, 181), (84, 176), (85, 174)),
        )
    )
    outer_right = mirror(outer_left)
    inner_right = mirror(inner_left)
    lens_pairs = ((outer_left, inner_left), (outer_right, inner_right))
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))

    reflection_shapes = (
        (
            [(118, 159), (164, 162), (110, 362), (64, 346)],
            (255, 249, 235, 20),
        ),
        (
            [(184, 165), (208, 169), (146, 367), (119, 364)],
            (255, 255, 255, 10),
        ),
    )

    for outer, side in ((outer_left, "left"), (outer_right, "right")):
        lens_mask = Image.new("L", (width, height), 0)
        ImageDraw.Draw(lens_mask).polygon(s(outer), fill=255)
        lens_fill = _gradient_mask(
            (width, height),
            lens_mask,
            (143, 91, 48, 74),
            (238, 192, 127, 36),
        )
        image = Image.alpha_composite(image, lens_fill)
        reflections = []
        for polygon, color in reflection_shapes:
            reflected = polygon if side == "left" else mirror(polygon)
            reflections.append((reflected, color))
        image = _add_lens_reflection(image, lens_mask, scale, reflections)

    frame_mask = Image.new("L", (width, height), 0)
    mask_draw = ImageDraw.Draw(frame_mask)
    for outer in (outer_left, outer_right):
        mask_draw.polygon(s(outer), fill=255)
    for inner in (inner_left, inner_right):
        mask_draw.polygon(s(inner), fill=0)
    bridge = _quadratic_curve((452, 207), (512, 174), (572, 207), 32)
    mask_draw.line(s(bridge), fill=255, width=27 * scale, joint="curve")
    texture = _tortoise_texture((width, height), scale)
    image = Image.alpha_composite(image, _masked_layer(texture, frame_mask))

    draw = ImageDraw.Draw(image)
    for outer, inner in lens_pairs:
        draw.line(s(outer + [outer[0]]), fill=(25, 16, 12, 228), width=3 * scale, joint="curve")
        draw.line(s(inner + [inner[0]]), fill=(38, 23, 16, 190), width=2 * scale, joint="curve")

    top_left = _curved_polygon(
        (
            ((77, 158), (88, 148), (112, 141), (148, 140)),
            ((148, 140), (230, 141), (336, 151), (444, 173)),
        ),
        steps=18,
    )
    draw.line(s(top_left), fill=(255, 214, 142, 108), width=3 * scale, joint="curve")
    draw.line(s(mirror(top_left)), fill=(255, 214, 142, 108), width=3 * scale, joint="curve")
    brow_left = _quadratic_curve((86, 147), (260, 133), (448, 168), 28)
    draw.line(s(brow_left), fill=(16, 11, 9, 104), width=5 * scale, joint="curve")
    draw.line(s(mirror(brow_left)), fill=(16, 11, 9, 104), width=5 * scale, joint="curve")

    gold = (190, 143, 62, 248)
    gold_edge = (81, 54, 24, 255)
    gold_light = (255, 221, 149, 210)
    for cx in (60, logical_width - 60):
        draw.rounded_rectangle(
            (
                (cx - 12) * scale,
                171 * scale,
                (cx + 12) * scale,
                194 * scale,
            ),
            radius=3 * scale,
            fill=gold,
            outline=gold_edge,
            width=2 * scale,
        )
        draw.ellipse(
            (
                (cx - 3) * scale,
                180 * scale,
                (cx + 3) * scale,
                186 * scale,
            ),
            fill=(76, 49, 25, 255),
        )

    for stub, highlight in (
        ([(47, 183), (29, 179), (17, 176)], [(45, 180), (29, 176), (19, 173)]),
        ([(977, 183), (995, 179), (1007, 176)], [(979, 180), (995, 176), (1005, 173)]),
    ):
        draw.line(s(stub), fill=gold_edge, width=10 * scale, joint="curve")
        draw.line(s(stub), fill=gold, width=7 * scale, joint="curve")
        draw.line(s(highlight), fill=gold_light, width=2 * scale, joint="curve")

    for cx, cy in ((452, 207), (572, 207)):
        draw.ellipse(
            (
                (cx - 6) * scale,
                (cy - 6) * scale,
                (cx + 6) * scale,
                (cy + 6) * scale,
            ),
            fill=gold,
            outline=gold_edge,
            width=2 * scale,
        )
        draw.ellipse(
            (
                (cx - 2) * scale,
                (cy - 2) * scale,
                (cx + 2) * scale,
                (cy + 2) * scale,
            ),
            fill=(74, 47, 23, 255),
        )

    pad_outline = (150, 110, 59, 185)
    pad_fill = (248, 225, 184, 82)
    for cable, pad_cx, pad_angle in (
        ([(465, 214), (461, 239), (459, 258)], 459, -9.0),
        ([(559, 214), (563, 239), (565, 258)], 565, 9.0),
    ):
        draw.line(s(cable), fill=(121, 87, 43, 175), width=3 * scale, joint="curve")
        pad = _rotated_ellipse_points(pad_cx, 278, 9, 19, pad_angle)
        draw.polygon(s(pad), fill=pad_fill)
        draw.line(s(pad + [pad[0]]), fill=pad_outline, width=2 * scale, joint="curve")

    _save_supersampled(image, ACCESSORY_DIR / "cat_eye_glasses.png")


def _sparkle_points(
    cx: float,
    cy: float,
    outer: float,
    inner: float,
    points: int = 4,
    rotation: float = -90.0,
) -> list[tuple[float, float]]:
    vertices: list[tuple[float, float]] = []
    for index in range(points * 2):
        angle = math.radians(rotation + index * 180.0 / points)
        radius = outer if index % 2 == 0 else inner
        vertices.append((cx + math.cos(angle) * radius, cy + math.sin(angle) * radius))
    return vertices


def make_aviator_glasses() -> None:
    """Create a gold double-bridge aviator frame with tinted teardrop lenses."""
    scale = 4
    logical_width, logical_height = ACCESSORY_SIZE
    width, height = logical_width * scale, logical_height * scale

    def s(points: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
        return [(int(round(x * scale)), int(round(y * scale))) for x, y in points]

    left_lens = _curved_polygon(
        (
            ((150, 224), (218, 160), (368, 160), (408, 222)),
            ((408, 222), (442, 285), (411, 372), (326, 420)),
            ((326, 420), (244, 432), (176, 370), (150, 224)),
        ),
        steps=18,
    )
    right_lens = _mirror_x(left_lens, logical_width)
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))

    lens_mask = Image.new("L", (width, height), 0)
    mask_draw = ImageDraw.Draw(lens_mask)
    for polygon in (left_lens, right_lens):
        mask_draw.polygon(s(polygon), fill=255)
    tint = _gradient_mask(
        (width, height),
        lens_mask,
        (122, 86, 52, 108),
        (53, 82, 78, 74),
    )
    image = Image.alpha_composite(image, tint)
    image = _add_lens_reflection(
        image,
        lens_mask,
        scale,
        (
            ([(178, 206), (228, 180), (258, 392), (208, 376)], (255, 247, 224, 38)),
            ([(258, 176), (282, 172), (316, 400), (292, 408)], (255, 255, 255, 18)),
            ([(766, 206), (816, 180), (846, 392), (796, 376)], (255, 247, 224, 38)),
            ([(846, 176), (870, 172), (904, 400), (880, 408)], (255, 255, 255, 18)),
        ),
    )

    draw = ImageDraw.Draw(image)
    dark_gold = (83, 55, 18, 255)
    gold = (171, 123, 44, 255)
    highlight = (235, 197, 110, 235)
    for polygon in (left_lens, right_lens):
        closed = s(polygon + [polygon[0]])
        draw.line(closed, fill=dark_gold, width=18 * scale, joint="curve")
        draw.line(closed, fill=gold, width=12 * scale, joint="curve")
        draw.line(s(polygon + [polygon[0]]), fill=highlight, width=3 * scale, joint="curve")

    bridge = _quadratic_curve((442, 184), (512, 158), (582, 184), 32)
    nose_bridge = _quadratic_curve((474, 216), (512, 190), (550, 216), 24)
    for curve, thickness in ((bridge, 10), (nose_bridge, 7)):
        draw.line(s(curve), fill=dark_gold, width=(thickness + 4) * scale, joint="curve")
        draw.line(s(curve), fill=gold, width=thickness * scale, joint="curve")
        draw.line(s(curve), fill=highlight, width=max(1, thickness // 4) * scale, joint="curve")

    for points in (
        [(156, 226), (98, 218), (44, 212), (22, 214)],
        [(868, 226), (926, 218), (980, 212), (1002, 214)],
    ):
        draw.line(s(points), fill=dark_gold, width=13 * scale, joint="curve")
        draw.line(s(points), fill=gold, width=8 * scale, joint="curve")
    for cx, cy in ((151, 222), (873, 222)):
        draw.ellipse(
            ((cx - 10) * scale, (cy - 10) * scale, (cx + 10) * scale, (cy + 10) * scale),
            fill=gold,
        )
        draw.ellipse(
            ((cx - 4) * scale, (cy - 4) * scale, (cx + 4) * scale, (cy + 4) * scale),
            fill=dark_gold,
        )

    for cable, cx, angle in (
        ([(486, 222), (480, 248), (478, 266)], 478, -9.0),
        ([(538, 222), (544, 248), (546, 266)], 546, 9.0),
    ):
        draw.line(s(cable), fill=(126, 97, 50, 195), width=3 * scale, joint="curve")
        pad = _rotated_ellipse_points(cx, 278, 8, 16, angle)
        draw.polygon(s(pad), fill=(226, 195, 130, 95))
        draw.line(s(pad + [pad[0]]), fill=(132, 99, 52, 185), width=2 * scale)

    _save_supersampled(image, ACCESSORY_DIR / "aviator_glasses.png")


def make_party_hat() -> None:
    """Create a transparent coral-striped party cone hat with a soft pompom."""
    scale = 3
    logical_size = (900, 820)
    width, height = logical_size[0] * scale, logical_size[1] * scale

    def s(points: Iterable[tuple[float, float]]) -> list[tuple[int, int]]:
        return [(int(round(x * scale)), int(round(y * scale))) for x, y in points]

    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    cone_mask = Image.new("L", (width, height), 0)
    cone_points = _curved_polygon(
        (
            ((450, 128), (430, 190), (270, 470), (176, 628)),
            ((176, 628), (330, 662), (570, 662), (724, 628)),
            ((724, 628), (630, 470), (470, 190), (450, 128)),
        ),
        steps=20,
    )
    ImageDraw.Draw(cone_mask).polygon(s(cone_points), fill=255)
    cone = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    cone_draw = ImageDraw.Draw(cone)
    for y in range(height):
        t = y / max(1, height - 1)
        cone_draw.line(
            (0, y, width, y),
            fill=(int(231 - 34 * t), int(105 - 28 * t), int(79 - 20 * t), 255),
        )
    image.paste(cone, (0, 0), cone_mask)
    stripes = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    stripe_draw = ImageDraw.Draw(stripes)
    for start_x in range(-600, 500, 210):
        stripe_draw.polygon(
            s(
                [
                    (start_x, 760),
                    (start_x + 78, 760),
                    (start_x + 690, 80),
                    (start_x + 612, 80),
                ]
            ),
            fill=(255, 235, 198, 225),
        )
    stripe_mask = ImageChops.multiply(stripes.getchannel("A"), cone_mask)
    image.paste(stripes, (0, 0), stripe_mask)

    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle(
        (148 * scale, 592 * scale, 752 * scale, 676 * scale),
        radius=38 * scale,
        fill=(191, 65, 56, 255),
        outline=(117, 37, 35, 235),
        width=7 * scale,
    )
    draw.rounded_rectangle(
        (172 * scale, 609 * scale, 728 * scale, 636 * scale),
        radius=13 * scale,
        fill=(255, 229, 189, 225),
    )
    draw.line(s([(176, 654), (724, 654)]), fill=(104, 33, 32, 95), width=3 * scale)

    for angle in range(0, 360, 30):
        rad = math.radians(angle)
        px = 450 + math.cos(rad) * 57
        py = 123 + math.sin(rad) * 57
        draw.ellipse(
            ((px - 34) * scale, (py - 34) * scale, (px + 34) * scale, (py + 34) * scale),
            fill=(255, 226, 188, 238),
            outline=(173, 105, 79, 130),
            width=3 * scale,
        )
    draw.ellipse(
        (392 * scale, 65 * scale, 508 * scale, 181 * scale),
        fill=(255, 240, 212, 252),
        outline=(184, 120, 88, 145),
        width=4 * scale,
    )
    draw.arc(
        (408 * scale, 80 * scale, 478 * scale, 148 * scale),
        start=196,
        end=286,
        fill=(255, 255, 247, 205),
        width=5 * scale,
    )
    _save_supersampled(image, ACCESSORY_DIR / "party_hat.png", logical_size)


def make_beret_hat() -> None:
    """Create a soft teal beret with a warm band and small top stem."""
    scale = 3
    logical_size = (960, 540)
    width, height = logical_size[0] * scale, logical_size[1] * scale

    def s(points: Iterable[tuple[float, float]]) -> list[tuple[int, int]]:
        return [(int(round(x * scale)), int(round(y * scale))) for x, y in points]

    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    body = _curved_polygon(
        (
            ((140, 316), (178, 168), (376, 92), (572, 98)),
            ((572, 98), (770, 104), (894, 204), (866, 338)),
            ((866, 338), (812, 402), (590, 426), (394, 414)),
            ((394, 414), (250, 404), (154, 376), (140, 316)),
        ),
        steps=20,
    )
    body_mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(body_mask).polygon(s(body), fill=255)
    body_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    body_draw = ImageDraw.Draw(body_layer)
    for y in range(height):
        t = y / max(1, height - 1)
        body_draw.line(
            (0, y, width, y),
            fill=(int(54 + 28 * t), int(116 - 18 * t), int(105 - 22 * t), 255),
        )
    image.paste(body_layer, (0, 0), body_mask)
    draw = ImageDraw.Draw(image)
    draw.line(s(body + [body[0]]), fill=(31, 68, 64, 238), width=7 * scale, joint="curve")
    draw.arc(
        (226 * scale, 146 * scale, 628 * scale, 362 * scale),
        start=198,
        end=270,
        fill=(158, 202, 185, 105),
        width=15 * scale,
    )
    draw.arc(
        (302 * scale, 182 * scale, 656 * scale, 370 * scale),
        start=208,
        end=262,
        fill=(211, 236, 224, 60),
        width=8 * scale,
    )
    draw.rounded_rectangle(
        (246 * scale, 336 * scale, 732 * scale, 412 * scale),
        radius=33 * scale,
        fill=(30, 64, 61, 245),
    )
    draw.rounded_rectangle(
        (268 * scale, 346 * scale, 710 * scale, 364 * scale),
        radius=9 * scale,
        fill=(214, 161, 91, 210),
    )
    draw.ellipse(
        (610 * scale, 74 * scale, 642 * scale, 132 * scale),
        fill=(43, 86, 78, 255),
        outline=(28, 60, 57, 220),
        width=4 * scale,
    )
    _save_supersampled(image, ACCESSORY_DIR / "beret_hat.png", logical_size)


def make_sparkle_sticker() -> None:
    """Create a sparse star-and-dot halo that leaves the central face transparent."""
    scale = 3
    logical_size = (1000, 1000)
    width, height = logical_size[0] * scale, logical_size[1] * scale
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)

    def s(points: Iterable[tuple[float, float]]) -> list[tuple[int, int]]:
        return [(int(round(x * scale)), int(round(y * scale))) for x, y in points]

    for radius, alpha, start, end in (
        (382, 120, 196, 338),
        (432, 175, 28, 164),
        (410, 105, 64, 292),
    ):
        box = (
            (500 - radius) * scale,
            (500 - radius) * scale,
            (500 + radius) * scale,
            (500 + radius) * scale,
        )
        draw.arc(box, start=start, end=end, fill=(245, 207, 119, alpha), width=8 * scale)
        draw.arc(box, start=end + 12, end=start + 360, fill=(255, 244, 217, max(40, alpha - 45)), width=3 * scale)

    rng = random.Random(20261216)
    palette = (
        (255, 224, 143, 250),
        (255, 244, 214, 246),
        (235, 117, 93, 242),
        (112, 190, 176, 238),
        (244, 170, 186, 242),
    )
    for index in range(26):
        angle = math.radians(index * 360.0 / 26.0 + rng.uniform(-7.0, 7.0))
        radius = rng.uniform(372, 468)
        cx = 500 + math.cos(angle) * radius
        cy = 500 + math.sin(angle) * radius
        outer = rng.uniform(18, 38) if index % 3 == 0 else rng.uniform(10, 20)
        inner = outer * (0.24 if index % 3 != 0 else 0.30)
        color = palette[index % len(palette)]
        draw.polygon(
            s(_sparkle_points(cx + 3, cy + 4, outer, inner, 4, -90 + index * 5)),
            fill=(36, 35, 33, 85),
        )
        draw.polygon(
            s(_sparkle_points(cx, cy, outer, inner, 4, -90 + index * 5)),
            fill=color,
        )
    for index in range(22):
        angle = math.radians(index * 360.0 / 22.0 + 8.0)
        radius = 352 if index % 2 == 0 else 474
        cx = 500 + math.cos(angle) * radius
        cy = 500 + math.sin(angle) * radius
        dot = 7 if index % 2 == 0 else 5
        draw.ellipse(
            ((cx - dot) * scale, (cy - dot) * scale, (cx + dot) * scale, (cy + dot) * scale),
            fill=palette[(index + 2) % len(palette)],
        )
    _save_supersampled(image, ACCESSORY_DIR / "sparkle_sticker.png", logical_size)


def make_floral_sticker() -> None:
    """Create an original pastel flower garland around the face."""
    scale = 3
    logical_size = (1000, 1000)
    width, height = logical_size[0] * scale, logical_size[1] * scale
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)

    def s(points: Iterable[tuple[float, float]]) -> list[tuple[int, int]]:
        return [(int(round(x * scale)), int(round(y * scale))) for x, y in points]

    def leaf(cx: float, cy: float, angle: float, length: float, color: RGBA) -> None:
        points = _sparkle_points(cx, cy, length, length * 0.42, 2, angle)
        draw.polygon(s(points), fill=color)
        draw.line(s(points + [points[0]]), fill=(43, 92, 72, 185), width=3 * scale)
        draw.line(s([(cx, cy), points[0]]), fill=(212, 234, 197, 110), width=2 * scale)

    def flower(
        cx: float,
        cy: float,
        radius: float,
        petals: int,
        color: RGBA,
        rotation: float = 0.0,
    ) -> None:
        for index in range(petals):
            angle = math.radians(rotation + index * 360.0 / petals)
            px = cx + math.cos(angle) * radius * 0.62
            py = cy + math.sin(angle) * radius * 0.62
            points = _rotated_ellipse_points(
                px, py, radius * 0.58, radius * 0.38, math.degrees(angle)
            )
            draw.polygon(s(points), fill=color)
            draw.line(s(points + [points[0]]), fill=(119, 56, 67, 120), width=2 * scale)
        draw.ellipse(
            ((cx - radius * 0.30) * scale, (cy - radius * 0.30) * scale, (cx + radius * 0.30) * scale, (cy + radius * 0.30) * scale),
            fill=(247, 197, 92, 255),
            outline=(135, 88, 40, 175),
            width=3 * scale,
        )

    forest = (66, 128, 109, 225)
    sage = (126, 165, 115, 230)
    for index in range(16):
        angle = math.radians(index * 360.0 / 16.0 + 7.0)
        radius = 386 if index % 2 == 0 else 432
        cx = 500 + math.cos(angle) * radius
        cy = 500 + math.sin(angle) * radius
        leaf(
            cx,
            cy,
            math.degrees(angle) + 90 + (28 if index % 2 else -28),
            66 if index % 2 == 0 else 56,
            forest if index % 2 == 0 else sage,
        )
    palette = (
        (236, 126, 112, 250),
        (255, 216, 164, 250),
        (238, 166, 190, 250),
        (249, 231, 205, 252),
        (142, 197, 190, 248),
    )
    for index in range(12):
        angle = math.radians(index * 360.0 / 12.0)
        radius = 405 if index % 2 == 0 else 425
        cx = 500 + math.cos(angle) * radius
        cy = 500 + math.sin(angle) * radius
        flower(
            cx,
            cy,
            43 if index % 2 == 0 else 32,
            6 if index % 2 == 0 else 5,
            palette[index % len(palette)],
            rotation=index * 23.0,
        )
    for index, (cx, cy, radius) in enumerate(
        ((500, 86, 42), (924, 500, 34), (78, 470, 30), (510, 920, 34))
    ):
        flower(cx, cy, radius, 5, palette[(index + 1) % len(palette)], 18.0)
    _save_supersampled(image, ACCESSORY_DIR / "floral_sticker.png", logical_size)


def make_shutter_sound() -> None:
    """Generate a short, original two-stage mechanical shutter click."""
    sample_rate = 44100
    duration = 0.22
    frame_count = int(round(sample_rate * duration))
    rng = random.Random(20261215)
    pulses = (
        (0.006, 0.055, 1480.0, 0.64, 68.0, 0.34),
        (0.066, 0.090, 760.0, 0.54, 42.0, 0.30),
        (0.132, 0.050, 1780.0, 0.24, 74.0, 0.20),
    )
    values: list[int] = []
    for index in range(frame_count):
        t = index / sample_rate
        noise = rng.uniform(-1.0, 1.0)
        value = 0.0
        for start, span, frequency, amplitude, decay, noise_mix in pulses:
            local = t - start
            if 0.0 <= local < span:
                envelope = (1.0 - math.exp(-local * 900.0)) * math.exp(-local * decay)
                tone = math.sin(2.0 * math.pi * frequency * local) + 0.38 * math.sin(
                    2.0 * math.pi * frequency * 1.72 * local
                )
                value += envelope * amplitude * ((1.0 - noise_mix) * tone + noise_mix * noise)
        values.append(max(-32767, min(32767, int(round(value * 32767.0)))))
    SOUND_DIR.mkdir(parents=True, exist_ok=True)
    with wave.open(str(SOUND_DIR / "shutter.wav"), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(b"".join(struct.pack("<h", value) for value in values))


def main() -> None:
    make_sunset_coast()
    make_garden_cafe()
    make_round_glasses()
    make_sunglasses()
    make_cat_eye_glasses()
    make_cat_face_stickers()
    make_aviator_glasses()
    make_party_hat()
    make_beret_hat()
    make_sparkle_sticker()
    make_floral_sticker()
    make_shutter_sound()
    for name in ("sunset_coast.png", "garden_cafe.png"):
        print(f"Generated {BACKGROUND_DIR / name}")
    for name in (
        "round_glasses.png",
        "sun_glasses.png",
        "cat_eye_glasses.png",
        "cat_face_stickers.png",
        "aviator_glasses.png",
        "party_hat.png",
        "beret_hat.png",
        "sparkle_sticker.png",
        "floral_sticker.png",
    ):
        print(f"Generated {ACCESSORY_DIR / name}")
    print(f"Generated {SOUND_DIR / 'shutter.wav'}")


def _tortoise_texture(
    size: tuple[int, int],
    scale: int,
    *,
    seed: int = 20261216,
) -> Image.Image:
    """Create an original amber, espresso, and honey tortoiseshell texture."""
    width, height = size
    texture = Image.new("RGBA", size, (37, 22, 15, 255))
    draw = ImageDraw.Draw(texture)
    rng = random.Random(seed)
    palette = (
        (120, 69, 28, 225),
        (165, 102, 42, 220),
        (78, 43, 24, 210),
        (193, 132, 60, 205),
        (24, 16, 13, 235),
        (145, 86, 35, 215),
    )
    logical_width = width / scale
    logical_height = height / scale
    for _ in range(115):
        cx = rng.uniform(-30.0, logical_width + 30.0)
        cy = rng.uniform(-20.0, logical_height + 20.0)
        rx = rng.uniform(13.0, 43.0)
        ry = rng.uniform(7.0, 24.0)
        angle = rng.uniform(0.0, math.pi)
        points = []
        for index in range(14):
            theta = 2.0 * math.pi * index / 14
            wobble = 1.0 + 0.16 * math.sin(theta * 3.0 + cx * 0.03)
            local_x = math.cos(theta) * rx * wobble
            local_y = math.sin(theta) * ry * wobble
            x = cx + local_x * math.cos(angle) - local_y * math.sin(angle)
            y = cy + local_x * math.sin(angle) + local_y * math.cos(angle)
            points.append((int(round(x * scale)), int(round(y * scale))))
        draw.polygon(points, fill=rng.choice(palette))

    for _ in range(34):
        cx = rng.uniform(0.0, logical_width)
        cy = rng.uniform(0.0, logical_height)
        angle = rng.uniform(0.0, math.pi)
        length = rng.uniform(10.0, 34.0)
        dx = math.cos(angle) * length * scale
        dy = math.sin(angle) * length * scale
        draw.line(
            (
                int(cx * scale - dx * 0.5),
                int(cy * scale - dy * 0.5),
                int(cx * scale + dx * 0.5),
                int(cy * scale + dy * 0.5),
            ),
            fill=(22, 15, 12, 175),
            width=max(1, int(round(3.0 * scale))),
        )
    return texture.filter(ImageFilter.GaussianBlur(1.5 * scale))


def _masked_layer(
    texture: Image.Image,
    mask: Image.Image,
) -> Image.Image:
    layer = texture.copy()
    layer.putalpha(ImageChops.multiply(texture.getchannel("A"), mask))
    return layer


def _draw_tapered_stroke(
    draw: ImageDraw.ImageDraw,
    points: list[tuple[int, int]],
    start_width: float,
    end_width: float,
    fill: RGBA,
) -> None:
    if len(points) < 2:
        return
    total = len(points) - 1
    for index, (x, y) in enumerate(points):
        progress = index / total
        width = max(1.0, start_width + (end_width - start_width) * progress)
        radius = max(1, int(round(width * 0.5)))
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=fill)
    for index in range(total):
        progress = (index + 0.5) / total
        width = max(1.0, start_width + (end_width - start_width) * progress)
        draw.line(
            (points[index], points[index + 1]),
            fill=fill,
            width=max(1, int(round(width))),
        )




CAT_STICKER_SIZE = (1400, 1440)


def make_cat_face_stickers() -> None:
    """Generate layered hand-drawn cat ears, contour, whiskers, nose, and blush."""
    scale = 2
    logical_width, logical_height = CAT_STICKER_SIZE
    width, height = logical_width * scale, logical_height * scale

    def s(points: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
        return [(x * scale, y * scale) for x, y in points]

    def mirror(points: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
        return [(logical_width - x, y) for x, y in points]

    def curve(
        segments: Iterable[
            tuple[
                tuple[float, float],
                tuple[float, float],
                tuple[float, float],
                tuple[float, float],
            ]
        ],
        steps: int = 22,
    ) -> list[tuple[int, int]]:
        points: list[tuple[int, int]] = []
        for start, control_a, control_b, end in segments:
            segment = _cubic_curve(start, control_a, control_b, end, steps=steps)
            if points and segment and points[-1] == segment[0]:
                segment = segment[1:]
            points.extend(segment)
        return points

    left_ear = curve(
        (
            ((258, 432), (284, 334), (344, 236), (404, 182)),
            ((404, 182), (420, 164), (444, 170), (454, 196)),
            ((454, 196), (474, 252), (488, 300), (500, 326)),
            ((500, 326), (536, 324), (566, 320), (590, 316)),
        )
    )
    forehead = curve(
        (((590, 316), (632, 270), (768, 270), (810, 316)),)
    )
    face_half = curve(
        (
            ((198, 444), (126, 572), (48, 736), (54, 888)),
            ((54, 888), (60, 1044), (154, 1194), (306, 1282)),
            ((306, 1282), (426, 1348), (562, 1370), (700, 1370)),
        )
    )
    inner_ear = curve(
        (
            ((338, 384), (354, 324), (382, 256), (406, 214)),
            ((406, 214), (418, 198), (436, 202), (443, 218)),
            ((443, 218), (452, 262), (460, 300), (470, 326)),
            ((470, 326), (424, 344), (380, 366), (338, 384)),
        )
    )

    left_whiskers = (
        curve((((362, 790), (284, 776), (194, 774), (106, 790)),)),
        curve((((370, 862), (290, 850), (194, 848), (98, 862)),)),
        curve((((356, 934), (286, 908), (204, 894), (112, 902)),)),
    )
    # Each stroke stores its cream core and wider cocoa underlay widths.
    strokes: list[tuple[list[tuple[int, int]], float, float, float, float]] = [
        (left_ear, 12, 12, 20, 20),
        (mirror(left_ear), 12, 12, 20, 20),
        (forehead, 10, 10, 17, 17),
        (face_half, 12, 12, 20, 20),
        (mirror(face_half), 12, 12, 20, 20),
    ]
    for whisker in left_whiskers:
        strokes.append((whisker, 8, 3, 14, 7))
        strokes.append((mirror(whisker), 8, 3, 14, 7))

    nose = _curved_polygon(
        (
            ((631, 868), (662, 842), (738, 842), (769, 868)),
            ((769, 868), (778, 898), (748, 932), (700, 956)),
            ((700, 956), (652, 932), (622, 898), (631, 868)),
        ),
        steps=20,
    )
    nose_outer = [
        (
            int(round(700 + (x - 700) * 1.14)),
            int(round(898 + (y - 898) * 1.13)),
        )
        for x, y in nose
    ]

    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    blush = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    blush_draw = ImageDraw.Draw(blush)
    for cx in (416, logical_width - 416):
        blush_draw.ellipse(
            (
                (cx - 120) * scale,
                824 * scale,
                (cx + 120) * scale,
                944 * scale,
            ),
            fill=(255, 116, 126, 96),
        )
    blush = blush.filter(ImageFilter.GaussianBlur(25 * scale))
    image = Image.alpha_composite(image, blush)
    blush_core = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    blush_core_draw = ImageDraw.Draw(blush_core)
    for cx in (416, logical_width - 416):
        blush_core_draw.ellipse(
            (
                (cx - 64) * scale,
                858 * scale,
                (cx + 64) * scale,
                912 * scale,
            ),
            fill=(255, 134, 136, 54),
        )
    blush_core = blush_core.filter(ImageFilter.GaussianBlur(12 * scale))
    image = Image.alpha_composite(image, blush_core)

    ear_fill = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    ear_fill_draw = ImageDraw.Draw(ear_fill)
    for ear in (inner_ear, mirror(inner_ear)):
        ear_fill_draw.polygon(s(ear), fill=(244, 166, 148, 66))
    ear_fill = ear_fill.filter(ImageFilter.GaussianBlur(2 * scale))
    image = Image.alpha_composite(image, ear_fill)

    shadow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    shadow_draw = ImageDraw.Draw(shadow)
    for points, _core_start, _core_end, under_start, under_end in strokes:
        shifted = [(x + 3, y + 4) for x, y in points]
        _draw_tapered_stroke(
            shadow_draw,
            s(shifted),
            under_start * scale,
            under_end * scale,
            (56, 37, 28, 58),
        )
    shifted_nose = [(x + 3, y + 4) for x, y in nose_outer]
    shadow_draw.polygon(s(shifted_nose), fill=(56, 37, 28, 58))
    shadow = shadow.filter(ImageFilter.GaussianBlur(4 * scale))
    image = Image.alpha_composite(image, shadow)

    underlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    underlay_draw = ImageDraw.Draw(underlay)
    for points, _core_start, _core_end, under_start, under_end in strokes:
        _draw_tapered_stroke(
            underlay_draw,
            s(points),
            under_start * scale,
            under_end * scale,
            (70, 42, 28, 210),
        )
    underlay_draw.polygon(s(nose_outer), fill=(70, 42, 28, 214))
    image = Image.alpha_composite(image, underlay)

    marks = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    marks_draw = ImageDraw.Draw(marks)
    for points, core_start, core_end, _under_start, _under_end in strokes:
        _draw_tapered_stroke(
            marks_draw,
            s(points),
            core_start * scale,
            core_end * scale,
            (255, 246, 228, 238),
        )
    marks_draw.polygon(s(nose), fill=(244, 158, 148, 238))
    image = Image.alpha_composite(image, marks)

    highlight = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    highlight_draw = ImageDraw.Draw(highlight)
    highlight_draw.ellipse(
        (
            674 * scale,
            866 * scale,
            700 * scale,
            882 * scale,
        ),
        fill=(255, 232, 216, 170),
    )
    highlight = highlight.filter(ImageFilter.GaussianBlur(2 * scale))
    image = Image.alpha_composite(image, highlight)

    _save_supersampled(
        image,
        ACCESSORY_DIR / "cat_face_stickers.png",
        CAT_STICKER_SIZE,
    )


if __name__ == "__main__":
    main()

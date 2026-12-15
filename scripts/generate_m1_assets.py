"""Generate original M1 backgrounds and transparent AR eyewear assets."""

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


def _save_supersampled(image: Image.Image, path: Path) -> None:
    ACCESSORY_DIR.mkdir(parents=True, exist_ok=True)
    image.resize((1024, 320), Image.Resampling.LANCZOS).save(path, optimize=True)


def make_sunglasses() -> None:
    scale = 4
    width, height = 1024 * scale, 320 * scale

    def s(points: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
        return [(x * scale, y * scale) for x, y in points]

    left_lens = [(78, 98), (132, 78), (406, 78), (452, 104), (438, 206), (398, 262), (160, 262), (112, 222)]
    right_lens = _mirror_x(left_lens, 1024)
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))

    for lens in (left_lens, right_lens):
        mask = Image.new("L", (width, height), 0)
        mask_draw = ImageDraw.Draw(mask)
        mask_draw.polygon(s(lens), fill=255)
        lens_fill = _gradient_mask(
            (width, height),
            mask,
            (55, 38, 30, 205),
            (172, 112, 62, 138),
        )
        image = Image.alpha_composite(image, lens_fill)

    draw = ImageDraw.Draw(image)
    frame = (21, 24, 25, 250)
    for lens in (left_lens, right_lens):
        _line_polygon(draw, s(lens), frame, 44)
        # Thicker brow line gives the frame a classic wayfarer silhouette.
        draw.line(s([(112, 94), (420, 90)]), fill=(17, 20, 21, 255), width=54)
        if lens is right_lens:
            draw.line(s([(604, 90), (912, 94)]), fill=(17, 20, 21, 255), width=54)

    # Bridge and temple arms.
    bridge = _quadratic_curve((448, 122), (512, 74), (576, 122), 28)
    draw.line(s(bridge), fill=frame, width=42, joint="curve")
    draw.line(s([(112, 112), (24, 102)]), fill=frame, width=36)
    draw.line(s([(912, 112), (1000, 102)]), fill=frame, width=36)
    for cx, cy in ((109, 111), (915, 111)):
        draw.ellipse(
            (cx * scale - 20, cy * scale - 20, cx * scale + 20, cy * scale + 20),
            fill=(157, 144, 118, 230),
        )

    # Lens reflections are alpha-composited so the background still shows through.
    reflection = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    reflection_draw = ImageDraw.Draw(reflection)
    for lens in (left_lens, right_lens):
        lens_mask = Image.new("L", (width, height), 0)
        ImageDraw.Draw(lens_mask).polygon(s(lens), fill=255)
        local = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        local_draw = ImageDraw.Draw(local)
        x1 = min(p[0] for p in lens)
        x2 = max(p[0] for p in lens)
        y1 = min(p[1] for p in lens)
        y2 = max(p[1] for p in lens)
        local_draw.polygon(
            s(
                [
                    (x1 + (x2 - x1) * 0.17, y1 + 8),
                    (x1 + (x2 - x1) * 0.34, y1 + 9),
                    (x1 + (x2 - x1) * 0.25, y2 - 10),
                    (x1 + (x2 - x1) * 0.10, y2 - 26),
                ]
            ),
            fill=(255, 255, 255, 24),
        )
        local.putalpha(ImageChops.multiply(local.getchannel("A"), lens_mask))
        reflection = Image.alpha_composite(reflection, local)
    image = Image.alpha_composite(image, reflection)
    _save_supersampled(image, ACCESSORY_DIR / "sun_glasses.png")


def make_cat_eye_glasses() -> None:
    scale = 4
    width, height = 1024 * scale, 320 * scale

    def s(points: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
        return [(x * scale, y * scale) for x, y in points]

    left_lens = [(70, 78), (166, 82), (402, 100), (446, 120), (430, 208), (392, 252), (154, 258), (100, 214)]
    right_lens = _mirror_x(left_lens, 1024)
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))

    for lens in (left_lens, right_lens):
        mask = Image.new("L", (width, height), 0)
        ImageDraw.Draw(mask).polygon(s(lens), fill=255)
        lens_fill = _gradient_mask(
            (width, height),
            mask,
            (112, 61, 82, 128),
            (249, 184, 174, 70),
        )
        image = Image.alpha_composite(image, lens_fill)

    draw = ImageDraw.Draw(image)
    frame = (164, 96, 84, 250)
    for lens in (left_lens, right_lens):
        _line_polygon(draw, s(lens), frame, 34)
        # Upper wing line and inner glint.
        outer_x = lens[0][0]
        inner_x = lens[2][0]
        draw.line(
            s([(outer_x + 8, 83), (inner_x, 98)]),
            fill=(245, 205, 183, 190),
            width=10,
        )

    bridge_points = _quadratic_curve((446, 124), (512, 88), (578, 124), 26)
    draw.line(s(bridge_points), fill=frame, width=32, joint="curve")
    draw.line(s([(74, 82), (24, 96)]), fill=frame, width=28)
    draw.line(s([(950, 82), (1000, 96)]), fill=frame, width=28)
    for cx, cy in ((105, 111), (919, 111)):
        draw.ellipse(
            (cx * scale - 11, cy * scale - 11, cx * scale + 11, cy * scale + 11),
            fill=(232, 178, 151, 235),
        )

    highlight = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    highlight_draw = ImageDraw.Draw(highlight)
    for lens in (left_lens, right_lens):
        lens_mask = Image.new("L", (width, height), 0)
        ImageDraw.Draw(lens_mask).polygon(s(lens), fill=255)
        local = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        local_draw = ImageDraw.Draw(local)
        x1 = min(p[0] for p in lens)
        x2 = max(p[0] for p in lens)
        y1 = min(p[1] for p in lens)
        y2 = max(p[1] for p in lens)
        local_draw.polygon(
            s(
                [
                    (x1 + (x2 - x1) * 0.17, y1 + 17),
                    (x1 + (x2 - x1) * 0.31, y1 + 17),
                    (x1 + (x2 - x1) * 0.23, y2 - 20),
                    (x1 + (x2 - x1) * 0.12, y2 - 30),
                ]
            ),
            fill=(255, 255, 255, 24),
        )
        local.putalpha(ImageChops.multiply(local.getchannel("A"), lens_mask))
        highlight = Image.alpha_composite(highlight, local)
    image = Image.alpha_composite(image, highlight)
    _save_supersampled(image, ACCESSORY_DIR / "cat_eye_glasses.png")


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
    make_sunglasses()
    make_cat_eye_glasses()
    make_shutter_sound()
    for name in ("sunset_coast.png", "garden_cafe.png"):
        print(f"Generated {BACKGROUND_DIR / name}")
    for name in ("sun_glasses.png", "cat_eye_glasses.png"):
        print(f"Generated {ACCESSORY_DIR / name}")
    print(f"Generated {SOUND_DIR / 'shutter.wav'}")


if __name__ == "__main__":
    main()

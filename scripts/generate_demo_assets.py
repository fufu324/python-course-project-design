"""Generate original M0 demo background and transparent glasses assets."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
BACKGROUND_PATH = ROOT / "assets" / "backgrounds" / "studio_room.png"
GLASSES_PATH = ROOT / "assets" / "accessories" / "round_glasses.png"


def _rounded_rect(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], radius: int, fill: tuple[int, ...]) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill)


def make_studio_background() -> None:
    """Create an original, clearly visible virtual room background."""
    scale = 2
    width, height = 1280 * scale, 720 * scale
    image = Image.new("RGB", (width, height), (215, 224, 220))
    draw = ImageDraw.Draw(image)

    def s(value: float) -> int:
        return int(round(value * scale))

    # Wall and floor are deliberately separate colors so replacement is obvious.
    draw.rectangle((0, s(510), width, height), fill=(126, 104, 86))
    draw.rectangle((0, s(500), width, s(540)), fill=(82, 105, 99))
    draw.line((0, s(520), width, s(520)), fill=(64, 82, 78), width=s(4))

    # Large window with a simple daytime view.
    draw.rectangle((s(74), s(74), s(566), s(478)), fill=(245, 239, 224))
    draw.rectangle((s(104), s(104), s(536), s(448)), fill=(123, 190, 217))
    draw.ellipse((s(430), s(135), s(492), s(197)), fill=(252, 218, 128))
    draw.polygon(
        [(s(104), s(390)), (s(235), s(285)), (s(355), s(386)), (s(458), s(315)), (s(536), s(382)), (s(536), s(448)), (s(104), s(448))],
        fill=(103, 156, 119),
    )
    draw.rectangle((s(306), s(104), s(332), s(448)), fill=(245, 239, 224))
    draw.rectangle((s(104), s(263), s(536), s(287)), fill=(245, 239, 224))

    # Bookshelf on the right.
    draw.rectangle((s(930), s(118), s(1215), s(492)), fill=(58, 78, 78))
    shelf_ys = (218, 318, 418, 492)
    for y in shelf_ys:
        draw.rectangle((s(944), s(y - 10), s(1202), s(y + 6)), fill=(36, 53, 54))
    book_colors = [
        (217, 94, 73), (237, 183, 93), (67, 133, 130), (228, 224, 207),
        (135, 101, 156), (84, 126, 183), (207, 122, 89), (90, 155, 111),
    ]
    for shelf_index, base_y in enumerate((212, 312, 412)):
        x = 958
        for book_index in range(10):
            book_w = 16 + ((book_index * 7 + shelf_index * 3) % 10)
            book_h = 56 + ((book_index * 11 + shelf_index * 5) % 26)
            color = book_colors[(book_index + shelf_index * 2) % len(book_colors)]
            draw.rectangle((s(x), s(base_y - book_h), s(x + book_w), s(base_y - 4)), fill=color)
            x += book_w + 4

    # Side table and plant.
    draw.rectangle((s(608), s(430), s(770), s(452)), fill=(61, 77, 73))
    draw.rectangle((s(628), s(452), s(646), s(612)), fill=(61, 77, 73))
    draw.rectangle((s(732), s(452), s(750), s(612)), fill=(61, 77, 73))
    draw.polygon([(s(658), s(334)), (s(724), s(334)), (s(711), s(430)), (s(671), s(430))], fill=(207, 121, 82))
    for cx, cy, rx, ry, angle in [
        (665, 291, 25, 62, -28), (707, 276, 24, 64, 4), (739, 298, 24, 58, 30),
        (682, 315, 23, 55, -48), (723, 324, 23, 55, 48),
    ]:
        leaf = Image.new("RGBA", (s(160), s(160)), (0, 0, 0, 0))
        leaf_draw = ImageDraw.Draw(leaf)
        leaf_draw.ellipse((s(47), s(20), s(113), s(140)), fill=(55, 120, 91, 255))
        leaf = leaf.rotate(angle, expand=False, resample=Image.Resampling.BICUBIC)
        image.paste(leaf, (s(cx - 70), s(cy - 70)), leaf)

    # A soft shadow behind the subject area helps the demo feel like a room.
    shadow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    shadow_draw = ImageDraw.Draw(shadow)
    shadow_draw.ellipse((s(170), s(570), s(930), s(680)), fill=(30, 36, 35, 50))
    shadow = shadow.filter(ImageFilter.GaussianBlur(s(24)))
    image = Image.alpha_composite(image.convert("RGBA"), shadow).convert("RGB")

    BACKGROUND_PATH.parent.mkdir(parents=True, exist_ok=True)
    image.resize((1280, 720), Image.Resampling.LANCZOS).save(BACKGROUND_PATH, optimize=True)


def make_round_glasses() -> None:
    """Create thin, clear-lens metal frames with subtle physical cues."""
    scale = 4
    width, height = 1024 * scale, 320 * scale
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)

    def s(value: float) -> int:
        return int(round(value * scale))

    frame = (33, 37, 38, 250)
    rim_shadow = (9, 12, 13, 88)
    highlight = (158, 172, 175, 145)
    lens_tint = (214, 232, 236, 5)
    lens_boxes = ((115, 16, 445, 304), (579, 16, 909, 304))

    for box in lens_boxes:
        draw.ellipse(tuple(s(v) for v in box), fill=lens_tint)

    lens_mask = Image.new("L", (width, height), 0)
    mask_draw = ImageDraw.Draw(lens_mask)
    reflection = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    reflection_draw = ImageDraw.Draw(reflection)
    for x1, y1, x2, y2 in lens_boxes:
        mask_draw.ellipse(tuple(s(v) for v in (x1, y1, x2, y2)), fill=255)
        lens_w = x2 - x1
        lens_h = y2 - y1
        reflection_draw.polygon(
            [
                (s(x1 + lens_w * 0.18), s(y1 + lens_h * 0.10)),
                (s(x1 + lens_w * 0.36), s(y1 + lens_h * 0.13)),
                (s(x1 + lens_w * 0.29), s(y1 + lens_h * 0.58)),
                (s(x1 + lens_w * 0.11), s(y1 + lens_h * 0.54)),
            ],
            fill=(255, 255, 255, 24),
        )
        reflection_draw.line(
            (s(x1 + lens_w * 0.47), s(y1 + lens_h * 0.16), s(x1 + lens_w * 0.38), s(y1 + lens_h * 0.49)),
            fill=(255, 255, 255, 30),
            width=s(4),
        )
    reflection.putalpha(ImageChops.multiply(reflection.getchannel("A"), lens_mask))
    image = Image.alpha_composite(image, reflection)
    draw = ImageDraw.Draw(image)

    for box in lens_boxes:
        draw.ellipse(tuple(s(v) for v in box), outline=frame, width=s(8))

    draw.arc(tuple(s(v) for v in (430, 94, 594, 226)), 175, 365, fill=frame, width=s(8))
    draw.arc(tuple(s(v) for v in (432, 91, 592, 222)), 184, 246, fill=highlight, width=s(2))

    draw.line((s(116), s(127), s(16), s(116)), fill=frame, width=s(8))
    draw.line((s(908), s(127), s(1008), s(116)), fill=frame, width=s(8))
    draw.line((s(112), s(124), s(24), s(116)), fill=highlight, width=s(2))
    draw.line((s(912), s(124), s(1000), s(116)), fill=highlight, width=s(2))

    for cx, cy in ((121, 128), (903, 128)):
        draw.ellipse(tuple(s(v) for v in (cx - 7, cy - 7, cx + 7, cy + 7)), fill=(92, 102, 104, 235))
        draw.ellipse(tuple(s(v) for v in (cx - 3, cy - 3, cx + 3, cy + 3)), fill=frame)

    draw.line((s(445), s(168), s(456), s(184)), fill=(61, 70, 72, 220), width=s(3))
    draw.line((s(579), s(168), s(568), s(184)), fill=(61, 70, 72, 220), width=s(3))
    for pad_box in ((450, 176, 470, 214), (554, 176, 574, 214)):
        draw.ellipse(
            tuple(s(v) for v in pad_box),
            fill=(228, 238, 238, 72),
            outline=(88, 105, 108, 112),
            width=s(2),
        )

    for x1, y1, x2, y2 in lens_boxes:
        draw.arc(
            tuple(s(v) for v in (x1 + 5, y1 + 5, x2 - 5, y2 - 5)),
            190,
            244,
            fill=highlight,
            width=s(2),
        )
        draw.arc(
            tuple(s(v) for v in (x1 + 5, y1 + 5, x2 - 5, y2 - 5)),
            20,
            70,
            fill=rim_shadow,
            width=s(2),
        )

    GLASSES_PATH.parent.mkdir(parents=True, exist_ok=True)
    image.resize((1024, 320), Image.Resampling.LANCZOS).save(GLASSES_PATH, optimize=True)


def main() -> None:
    make_studio_background()
    make_round_glasses()
    print(f"Generated {BACKGROUND_PATH}")
    print(f"Generated {GLASSES_PATH}")


if __name__ == "__main__":
    main()

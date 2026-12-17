from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "assets" / "collage_templates"
TEMPLATE_CROPS: tuple[tuple[str, tuple[int, int, int, int]], ...] = (
    ("quad_2x2", (81, 339, 643, 1177)),
    ("strip_4", (778, 174, 1059, 1012)),
    ("duo_landscape", (687, 1082, 1150, 1379)),
)
MIN_PHOTO_OPENING_AREA = 5000


def extract_templates(source_path: Path) -> list[Path]:
    with Image.open(source_path) as source:
        image_rgb = source.convert("RGB")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for template_id, crop_box in TEMPLATE_CROPS:
        cropped = image_rgb.crop(crop_box)
        rgb = np.asarray(cropped, dtype=np.uint8)
        alpha = np.full(rgb.shape[:2], 255, dtype=np.uint8)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        white_pixels = (gray > 235).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            white_pixels,
            connectivity=4,
        )
        opening_count = 0
        for label in range(1, count):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area < MIN_PHOTO_OPENING_AREA:
                continue
            alpha[labels == label] = 0
            opening_count += 1
        if opening_count == 0:
            raise RuntimeError(f"{template_id} 未检测到照片开窗")
        rgba = np.dstack((rgb, alpha))
        output_path = OUTPUT_DIR / f"{template_id}.png"
        Image.fromarray(rgba, mode="RGBA").save(output_path, optimize=True)
        outputs.append(output_path)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="从设计稿中拆分三个拼贴模板开窗素材")
    parser.add_argument("source", type=Path, help="包含三个模板的设计稿图片")
    args = parser.parse_args()
    for path in extract_templates(args.source):
        with Image.open(path) as image:
            print(f"{path.relative_to(PROJECT_ROOT)}: {image.width}x{image.height}")


if __name__ == "__main__":
    main()

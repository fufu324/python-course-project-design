"""Run from the project root with python -m scripts.check_m3 [--camera]."""
from __future__ import annotations

import argparse
from contextlib import closing
from time import perf_counter

import cv2
import numpy as np

from studio.camera import CameraReader
from studio.catalog import ACCESSORIES, BACKGROUNDS
from studio.image_io import read_image
from studio.paths import FACE_MODEL_PATH, HAND_MODEL_PATH, SEGMENTER_MODEL_PATH
from studio.rendering import resize_cover
from studio.runtime import prepare_runtime_environment
from studio.vision import VisionProcessor


def check_assets() -> None:
    for option in (*BACKGROUNDS, *ACCESSORIES):
        if read_image(option.path, cv2.IMREAD_UNCHANGED) is None:
            raise RuntimeError(f"Unreadable asset: {option.path.name}")
    print(f"Assets OK: {len(BACKGROUNDS)} backgrounds, {len(ACCESSORIES)} AR options")


def check_camera(vision: VisionProcessor) -> None:
    # Never take a photo, open a preview window, or persist detection results.
    with closing(CameraReader()) as camera:
        frames = 12
        start = perf_counter()
        for _ in range(frames):
            ok, raw = camera.read()
            if not ok or raw is None or not raw.size:
                raise RuntimeError("Camera returned an empty frame")
            height, width = raw.shape[:2]
            result = vision.process(cv2.flip(resize_cover(raw, 960, 540), 1))
            if result.selfie_mask is None or not np.isfinite(result.selfie_mask).all():
                raise RuntimeError("Invalid segmentation output")
        fps = frames / (perf_counter() - start)
    print(f"Camera + inference OK: {width}x{height}, {frames} frames, {fps:.2f} fps; closed")


def main() -> None:
    parser = argparse.ArgumentParser(description="M3 local smoke check (no photo output)")
    parser.add_argument("--camera", action="store_true", help="read 12 live frames in memory")
    args = parser.parse_args()
    prepare_runtime_environment()
    check_assets()
    with VisionProcessor(FACE_MODEL_PATH, SEGMENTER_MODEL_PATH, HAND_MODEL_PATH) as vision:
        result = vision.process(np.zeros((540, 960, 3), dtype=np.uint8))
        if result.selfie_mask is None or result.selfie_mask.shape != (540, 960):
            raise RuntimeError("Unexpected mask dimensions")
        print("Face, hand and segmentation models loaded; synthetic frame OK", flush=True)
        if args.camera:
            check_camera(vision)
    print("Vision processor closed")


if __name__ == "__main__":
    main()

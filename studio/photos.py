from __future__ import annotations

import os
import tempfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


class PhotoSaveError(RuntimeError):
    """Raised when a captured frame cannot be written as a photo."""


class PhotoStore:
    """Save captured frames as uniquely named PNG photos."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)

    def ensure_directory(self) -> Path:
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise PhotoSaveError(f"无法创建照片目录：{exc}") from exc
        return self.directory

    def existing_count(self) -> int:
        try:
            return sum(1 for path in self.directory.glob("photo_*.png") if path.is_file())
        except OSError:
            return 0

    def list_photos(self, *, limit: int | None = 24) -> list[Path]:
        """Return saved photos newest first, ignoring temporary or unrelated files."""
        if limit is not None:
            limit = int(limit)
            if limit <= 0:
                return []
        try:
            photos = [
                path
                for path in self.directory.glob("photo_*.png")
                if path.is_file() and path.suffix.lower() == ".png"
            ]
        except OSError:
            return []
        photos.sort(key=lambda path: path.name, reverse=True)
        return photos if limit is None else photos[:limit]

    def save(self, frame_bgr: np.ndarray, *, captured_at: datetime | None = None) -> Path:
        if not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
            raise PhotoSaveError("当前没有可保存的画面。")
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3 or frame_bgr.dtype != np.uint8:
            raise PhotoSaveError("当前画面格式无效，无法保存。")

        directory = self.ensure_directory()
        timestamp = captured_at or datetime.now()
        base_name = timestamp.strftime("photo_%Y%m%d_%H%M%S_%f")
        ok, encoded = cv2.imencode(".png", frame_bgr)
        if not ok:
            raise PhotoSaveError("照片编码失败，请重试。")

        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=".capture-",
                suffix=".tmp",
                dir=directory,
                delete=False,
            ) as temp_file:
                temp_file.write(encoded.tobytes())
                temp_path = Path(temp_file.name)

            target = directory / f"{base_name}.png"
            suffix = 2
            while target.exists():
                target = directory / f"{base_name}_{suffix}.png"
                suffix += 1
            os.replace(temp_path, target)
            temp_path = None
            return target
        except OSError as exc:
            raise PhotoSaveError(f"照片保存失败：{exc}") from exc
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink(missing_ok=True)

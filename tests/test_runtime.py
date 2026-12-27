from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from studio.image_io import read_image
from studio.runtime import ensure_ascii_runtime_dir, select_ascii_runtime_dir


class RuntimeTests(unittest.TestCase):
    def setUp(self) -> None:
        # The project root itself may contain non-ASCII characters.
        self.root = Path(self.enterContext(
            tempfile.TemporaryDirectory(dir=ensure_ascii_runtime_dir())
        ))
        self.assertTrue(str(self.root).isascii())

    def test_selects_first_writable_ascii_directory(self) -> None:
        candidate = self.root / "runtime"
        selected = select_ascii_runtime_dir([candidate])
        self.assertEqual(selected, candidate.resolve())
        self.assertTrue(candidate.is_dir())

    def test_skips_non_ascii_directory(self) -> None:
        non_ascii = self.root / "中文目录"
        fallback = self.root / "ascii_runtime"
        selected = select_ascii_runtime_dir([non_ascii, fallback])
        self.assertEqual(selected, fallback.resolve())
        self.assertFalse(non_ascii.exists())

    def test_read_image_with_chinese_path_preserves_channels_and_alpha(self) -> None:
        path = self.root / "中文 目录" / "试戴图.png"
        path.parent.mkdir()
        self.assertIsNone(read_image(path, cv2.IMREAD_COLOR))
        path.touch()
        self.assertIsNone(read_image(path, cv2.IMREAD_COLOR))
        Image.new("RGBA", (2, 1), (12, 34, 56, 78)).save(path)
        np.testing.assert_array_equal(read_image(path, cv2.IMREAD_COLOR)[0, 0], [56, 34, 12])
        np.testing.assert_array_equal(
            read_image(path, cv2.IMREAD_UNCHANGED)[0, 0], [56, 34, 12, 78]
        )


if __name__ == "__main__":
    unittest.main()

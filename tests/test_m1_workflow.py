from __future__ import annotations

import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from studio.catalog import ACCESSORY_IDS, BACKGROUND_IDS
from studio.m1_app import FLASH_ALPHAS, FLASH_STEP_MS, M1Application
from studio.vision import VisionResult
from tests.helpers import make_test_directory, remove_test_directory


class FakeVisionProcessor:
    def __init__(self, *_args, **_kwargs) -> None:
        self.loaded = False
        self.closed = False

    def load(self) -> None:
        self.loaded = True

    def process(self, frame_bgr: np.ndarray) -> VisionResult:
        height, width = frame_bgr.shape[:2]
        return VisionResult(
            landmarks=None,
            selfie_mask=np.zeros((height, width), dtype=np.float32),
            faces=(),
        )

    def close(self) -> None:
        self.closed = True


class FakeCameraReader:
    def __init__(self, *_args, **_kwargs) -> None:
        self.info = None
        self.closed = False

    def read(self) -> tuple[bool, np.ndarray]:
        frame = np.full((540, 960, 3), 72, dtype=np.uint8)
        frame[:, :, 1] = 108
        frame[:, :, 2] = 144
        return True, frame

    def close(self) -> None:
        self.closed = True


class M1WorkflowTests(unittest.TestCase):
    def test_ui_workflow_persists_selection_captures_photo_and_closes(self) -> None:
        directory = make_test_directory()
        settings_path = directory / "settings.json"
        photos_dir = directory / "photos"
        try:
            with (
                patch("studio.m1_app.VisionProcessor", FakeVisionProcessor),
                patch("studio.m1_app.CameraReader", FakeCameraReader),
                patch("studio.m1_app.SETTINGS_PATH", settings_path),
                patch("studio.m1_app.PHOTOS_DIR", photos_dir),
            ):
                app = M1Application()
                app.root.withdraw()
                try:
                    self.assertTrue(self._pump_until(app, lambda: app._worker_state == "running"))

                    app._select_background(BACKGROUND_IDS[1])
                    app._select_accessory(ACCESSORY_IDS[2])
                    app._change_person_mode("multi")
                    persisted = settings_path.read_text(encoding="utf-8")
                    self.assertIn(BACKGROUND_IDS[1], persisted)
                    self.assertIn(ACCESSORY_IDS[2], persisted)
                    self.assertIn('"glasses_mode": "multi"', persisted)

                    request_generation = app._worker_generation
                    app._request_capture()
                    self.assertTrue(
                        self._pump_until(
                            app,
                            lambda: app._last_photo_path is not None and not app._capture_pending,
                        )
                    )
                    self.assertEqual(app._worker_generation, request_generation)
                    self.assertEqual(app._photo_count, 1)
                    self.assertTrue(app._flash_active)
                    self.assertEqual(app._flash_index, 1)
                    self.assertIsNot(app._photo, app._last_preview_photo)
                    self.assertGreater(FLASH_ALPHAS[0], 0.9)
                    self.assertTrue(
                        all(a > b for a, b in zip(FLASH_ALPHAS, FLASH_ALPHAS[1:]))
                    )
                    self.assertLessEqual(len(FLASH_ALPHAS) * FLASH_STEP_MS, 180)
                    self.assertTrue(
                        self._pump_until(app, lambda: not app._flash_active, timeout=1.0)
                    )
                    self.assertIsNone(app._flash_job)
                    self.assertIs(app._photo, app._last_preview_photo)
                    assert app._last_photo_path is not None
                    saved = cv2.imread(str(app._last_photo_path), cv2.IMREAD_COLOR)
                    self.assertIsNotNone(saved)
                    assert saved is not None
                    self.assertEqual(saved.shape, (540, 960, 3))

                    app._on_window_close()
                    closed = self._pump_until(app, lambda: not app._worker_active, timeout=3.0)
                    self.assertTrue(closed)
                    self.assertFalse(app._worker_active)
                finally:
                    try:
                        app._closing = True
                        app.root.destroy()
                    except Exception:
                        pass
        finally:
            remove_test_directory(directory)

    @staticmethod
    def _pump_until(app: M1Application, predicate, timeout: float = 5.0) -> bool:
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            try:
                app.root.update()
            except Exception:
                return bool(predicate())
            if predicate():
                return True
            time.sleep(0.01)
        return bool(predicate())


if __name__ == "__main__":
    unittest.main()

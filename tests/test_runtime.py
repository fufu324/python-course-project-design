import os
import shutil
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from airboard.config import MODEL_PATH, PROJECT_ROOT
from airboard.runtime import (
    prepare_runtime_environment,
    runtime_dir_candidates,
    select_ascii_runtime_dir,
)
from airboard.tracker import safe_model_path


def ascii_test_base() -> Path | None:
    if len(PROJECT_ROOT.parents) < 2:
        return None
    candidate = PROJECT_ROOT.parents[1]
    return candidate if str(candidate).isascii() else None


class RuntimeTests(unittest.TestCase):
    def test_candidates_include_override_and_fallbacks(self):
        with patch.dict(
            os.environ,
            {
                "AIRBOARD_RUNTIME_DIR": r"C:\airboard-runtime",
                "LOCALAPPDATA": r"C:\Users\example\AppData\Local",
                "TEMP": r"D:\temp",
                "PUBLIC": r"C:\Users\Public",
            },
            clear=True,
        ):
            candidates = runtime_dir_candidates()

        self.assertEqual(candidates[0], Path(r"C:\airboard-runtime"))
        self.assertIn(Path(r"C:\Users\Public\AirBoard\runtime"), candidates)
        self.assertIn(Path(r"D:\temp\AirBoard\runtime"), candidates)

    def test_non_ascii_candidate_is_skipped_for_writable_ascii_fallback(self):
        base = ascii_test_base()
        if base is None:
            self.skipTest("workspace parent path is not ASCII")
        runtime_root = base / ".work" / f"airboard-runtime-test-{uuid.uuid4().hex}"
        try:
            selected = select_ascii_runtime_dir(
                [Path("D:/中文项目/runtime"), runtime_root]
            )
            self.assertEqual(selected, runtime_root.resolve())
            self.assertTrue(str(selected).isascii())

            cached_model = safe_model_path(MODEL_PATH, runtime_dir=selected)
            self.assertTrue(str(cached_model).isascii())
            self.assertTrue(cached_model.is_file())
            self.assertEqual(cached_model.stat().st_size, MODEL_PATH.stat().st_size)
        finally:
            shutil.rmtree(runtime_root, ignore_errors=True)

    def test_prepare_changes_non_ascii_working_directory(self):
        base = ascii_test_base()
        if base is None or str(PROJECT_ROOT).isascii():
            self.skipTest("non-ASCII project path is not available")
        runtime_root = base / ".work" / f"airboard-cwd-test-{uuid.uuid4().hex}"
        previous = Path.cwd()
        try:
            os.chdir(PROJECT_ROOT)
            result = prepare_runtime_environment(runtime_root)
            self.assertEqual(result, runtime_root.resolve())
            self.assertEqual(Path.cwd(), runtime_root.resolve())
            self.assertTrue(str(Path.cwd()).isascii())
        finally:
            os.chdir(previous)
            shutil.rmtree(runtime_root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import unittest

from studio.runtime import select_ascii_runtime_dir
from tests.helpers import make_test_directory, remove_test_directory


class RuntimeTests(unittest.TestCase):
    def test_selects_first_writable_ascii_directory(self) -> None:
        temp_dir = make_test_directory()
        candidate = temp_dir / "runtime"
        try:
            selected = select_ascii_runtime_dir([candidate])
            self.assertEqual(selected, candidate.resolve())
            self.assertTrue(candidate.is_dir())
        finally:
            remove_test_directory(temp_dir)

    def test_skips_non_ascii_directory(self) -> None:
        temp_dir = make_test_directory()
        non_ascii = temp_dir / "中文目录"
        fallback = temp_dir / "ascii_runtime"
        try:
            selected = select_ascii_runtime_dir([non_ascii, fallback])
            self.assertEqual(selected, fallback.resolve())
            self.assertFalse(non_ascii.exists())
        finally:
            remove_test_directory(temp_dir)


if __name__ == "__main__":
    unittest.main()

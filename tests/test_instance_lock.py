from __future__ import annotations

import unittest
import uuid

from studio.instance_lock import SingleInstanceGuard


class SingleInstanceTests(unittest.TestCase):
    def test_second_guard_for_same_name_reports_running(self) -> None:
        name = f"Local\\JingJianM0Test-{uuid.uuid4().hex}"
        first = SingleInstanceGuard(name)
        second = SingleInstanceGuard(name)
        try:
            self.assertFalse(first.already_running)
            self.assertTrue(second.already_running)
        finally:
            second.release()
            first.release()

    def test_guard_can_be_acquired_again_after_release(self) -> None:
        name = f"Local\\JingJianM0Test-{uuid.uuid4().hex}"
        first = SingleInstanceGuard(name)
        first.release()
        second = SingleInstanceGuard(name)
        try:
            self.assertFalse(second.already_running)
        finally:
            second.release()


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import unittest

from studio.m0_app import close_vision_quietly


class _StubVision:
    def __init__(self, error: Exception | None = None) -> None:
        self.closed = False
        self._error = error

    def close(self) -> None:
        self.closed = True
        if self._error is not None:
            raise self._error


class ShutdownTests(unittest.TestCase):
    def test_close_vision_quietly_calls_close(self) -> None:
        stub = _StubVision()
        close_vision_quietly(stub)
        self.assertTrue(stub.closed)

    def test_close_vision_quietly_ignores_native_shutdown_errors(self) -> None:
        stub = _StubVision(RuntimeError("native close failed"))
        close_vision_quietly(stub)
        self.assertTrue(stub.closed)


if __name__ == "__main__":
    unittest.main()

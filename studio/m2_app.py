from __future__ import annotations

from studio.m1_app import M1Application

# Keep the proven M1 UI implementation while exposing the current M2 entry name.
M2Application = M1Application

__all__ = ["M2Application"]

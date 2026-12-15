from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path


def _windows_play_async(path: str) -> bool:
    if os.name != "nt":
        return False
    try:
        import winsound
    except ImportError:
        return False
    flags = winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT
    winsound.PlaySound(path, flags)
    return True


class ShutterSoundPlayer:
    """Play the bundled shutter WAV asynchronously without blocking the UI thread."""

    def __init__(
        self,
        path: Path,
        *,
        play_sound: Callable[[str], bool] | None = None,
    ) -> None:
        self.path = Path(path)
        self._play_sound = play_sound or _windows_play_async
        self.last_error: str | None = None

    def play(self) -> bool:
        if not self.path.is_file():
            self.last_error = f"Sound asset not found: {self.path}"
            return False
        try:
            played = bool(self._play_sound(str(self.path)))
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return False
        self.last_error = None if played else "Audio playback is unavailable on this platform."
        return played

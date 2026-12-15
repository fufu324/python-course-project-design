from __future__ import annotations

import os
import tempfile
from pathlib import Path
from threading import Lock

_RUNTIME_DIR: Path | None = None
_RUNTIME_LOCK = Lock()


def _is_ascii_path(path: Path) -> bool:
    return str(path).isascii()


def _is_writable_directory(path: Path) -> bool:
    if not _is_ascii_path(path):
        return False
    try:
        path.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="wb", prefix=".studio-probe-", dir=path, delete=True):
            pass
    except OSError:
        return False
    return True


def runtime_dir_candidates() -> tuple[Path, ...]:
    candidates: list[Path] = []
    override = os.environ.get("VIRTUAL_PHOTO_STUDIO_RUNTIME_DIR")
    if override:
        candidates.append(Path(override))

    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        candidates.append(Path(local_app_data) / "VirtualPhotoStudio" / "runtime")

    temp = os.environ.get("TEMP") or os.environ.get("TMP")
    if temp:
        candidates.append(Path(temp) / "VirtualPhotoStudio" / "runtime")

    candidates.append(Path(tempfile.gettempdir()) / "VirtualPhotoStudio" / "runtime")

    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = os.path.normcase(str(candidate))
        if key not in seen:
            seen.add(key)
            unique.append(candidate)
    return tuple(unique)


def select_ascii_runtime_dir(candidates: tuple[Path, ...] | list[Path]) -> Path:
    checked: list[str] = []
    for candidate in candidates:
        candidate = Path(candidate)
        if not _is_ascii_path(candidate):
            checked.append(f"{candidate} (non-ASCII)")
            continue
        if _is_writable_directory(candidate):
            return candidate.resolve()
        checked.append(f"{candidate} (not writable)")
    raise RuntimeError(
        "No writable ASCII runtime directory is available for MediaPipe. "
        "Set VIRTUAL_PHOTO_STUDIO_RUNTIME_DIR to a writable ASCII path. "
        f"Checked: {'; '.join(checked)}"
    )


def ensure_ascii_runtime_dir() -> Path:
    global _RUNTIME_DIR
    with _RUNTIME_LOCK:
        if _RUNTIME_DIR is not None and _RUNTIME_DIR.is_dir():
            return _RUNTIME_DIR
        _RUNTIME_DIR = select_ascii_runtime_dir(runtime_dir_candidates())
        return _RUNTIME_DIR


def prepare_runtime_environment(runtime_dir: Path | None = None) -> Path:
    """Move MediaPipe away from a non-ASCII working directory when necessary."""
    resolved = runtime_dir.resolve() if runtime_dir is not None else ensure_ascii_runtime_dir()
    if not _is_ascii_path(resolved):
        raise ValueError("The MediaPipe runtime directory must use an ASCII path.")
    resolved.mkdir(parents=True, exist_ok=True)
    if not _is_ascii_path(Path.cwd()):
        os.chdir(resolved)
    return resolved

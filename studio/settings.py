from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from studio.catalog import (
    ACCESSORY_IDS,
    BACKGROUND_IDS,
    DEFAULT_ACCESSORY_ID,
    DEFAULT_BACKGROUND_ID,
)

BACKGROUND_MODES = ("original", "replace", "blur")
UI_SCALES = (0.9, 1.0, 1.1, 1.2)
GLASSES_MODES = ("single", "multi")
SETTINGS_VERSION = 1


@dataclass(frozen=True)
class AppSettings:
    background_mode: str = "replace"
    background_id: str = DEFAULT_BACKGROUND_ID
    glasses_enabled: bool = True
    accessory_id: str = DEFAULT_ACCESSORY_ID
    glasses_mode: str = "single"
    ui_scale: float = 1.0
    version: int = SETTINGS_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SettingsLoadResult:
    settings: AppSettings
    warning: str | None = None


def normalize_settings(
    candidate: Any,
    *,
    background_ids: Iterable[str] = BACKGROUND_IDS,
    accessory_ids: Iterable[str] = ACCESSORY_IDS,
    default_background_id: str = DEFAULT_BACKGROUND_ID,
    default_accessory_id: str = DEFAULT_ACCESSORY_ID,
) -> tuple[AppSettings, tuple[str, ...]]:
    """Return a valid immutable settings object plus readable invalid-field labels."""
    background_ids = tuple(background_ids)
    accessory_ids = tuple(accessory_ids)
    defaults = AppSettings()
    default_background_id = (
        default_background_id if default_background_id in background_ids else background_ids[0]
    )
    default_accessory_id = (
        default_accessory_id if default_accessory_id in accessory_ids else accessory_ids[0]
    )
    default_settings = AppSettings(
        background_id=default_background_id,
        accessory_id=default_accessory_id,
    )
    if not isinstance(candidate, dict):
        return default_settings, ("设置文件内容",)

    issues: list[str] = []
    background_mode = candidate.get("background_mode", defaults.background_mode)
    if background_mode not in BACKGROUND_MODES:
        issues.append("背景模式")
        background_mode = defaults.background_mode

    background_id = candidate.get("background_id", default_background_id)
    if not isinstance(background_id, str) or background_id not in background_ids:
        issues.append("背景素材")
        background_id = default_background_id

    glasses_enabled = candidate.get("glasses_enabled", defaults.glasses_enabled)
    if not isinstance(glasses_enabled, bool):
        issues.append("眼镜开关")
        glasses_enabled = defaults.glasses_enabled

    accessory_id = candidate.get("accessory_id", default_accessory_id)
    if not isinstance(accessory_id, str) or accessory_id not in accessory_ids:
        issues.append("眼镜素材")
        accessory_id = default_accessory_id

    glasses_mode = candidate.get("glasses_mode", defaults.glasses_mode)
    if glasses_mode not in GLASSES_MODES:
        issues.append("人物模式")
        glasses_mode = defaults.glasses_mode

    raw_ui_scale = candidate.get("ui_scale", defaults.ui_scale)
    ui_scale = defaults.ui_scale
    if isinstance(raw_ui_scale, bool) or not isinstance(raw_ui_scale, (int, float)):
        issues.append("界面缩放")
    elif not math.isfinite(float(raw_ui_scale)):
        issues.append("界面缩放")
    else:
        nearest_scale = min(UI_SCALES, key=lambda value: abs(value - float(raw_ui_scale)))
        if abs(nearest_scale - float(raw_ui_scale)) > 1e-6:
            issues.append("界面缩放")
        else:
            ui_scale = nearest_scale

    return (
        AppSettings(
            background_mode=str(background_mode),
            background_id=str(background_id),
            glasses_enabled=glasses_enabled,
            accessory_id=str(accessory_id),
            glasses_mode=str(glasses_mode),
            ui_scale=ui_scale,
        ),
        tuple(issues),
    )


class SettingsStore:
    """Persist user selections as a small, atomically replaced JSON file."""

    def __init__(
        self,
        path: Path,
        *,
        background_ids: Iterable[str] = BACKGROUND_IDS,
        accessory_ids: Iterable[str] = ACCESSORY_IDS,
        default_background_id: str = DEFAULT_BACKGROUND_ID,
        default_accessory_id: str = DEFAULT_ACCESSORY_ID,
    ) -> None:
        self.path = Path(path)
        self.background_ids = tuple(background_ids)
        self.accessory_ids = tuple(accessory_ids)
        self.default_background_id = default_background_id
        self.default_accessory_id = default_accessory_id

    def _normalize(self, candidate: Any) -> tuple[AppSettings, tuple[str, ...]]:
        return normalize_settings(
            candidate,
            background_ids=self.background_ids,
            accessory_ids=self.accessory_ids,
            default_background_id=self.default_background_id,
            default_accessory_id=self.default_accessory_id,
        )

    def load(self) -> SettingsLoadResult:
        if not self.path.exists():
            settings, _issues = self._normalize({})
            return SettingsLoadResult(settings=settings)
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            settings, _issues = self._normalize({})
            return SettingsLoadResult(
                settings=settings,
                warning="设置文件无法读取，已恢复默认设置。",
            )

        settings, issues = self._normalize(payload)
        warning = None
        if issues:
            warning = f"部分设置无效，已恢复默认：{'、'.join(issues)}。"
        return SettingsLoadResult(settings=settings, warning=warning)

    def save(self, settings: AppSettings) -> AppSettings:
        normalized, _issues = self._normalize(settings.to_dict())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                dir=self.path.parent,
                delete=False,
            ) as temp_file:
                json.dump(normalized.to_dict(), temp_file, ensure_ascii=False, indent=2)
                temp_file.write("\n")
                temp_path = Path(temp_file.name)
            os.replace(temp_path, self.path)
        finally:
            if temp_path is not None and temp_path.exists():
                temp_path.unlink(missing_ok=True)
        return normalized

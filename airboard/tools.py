from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class ToolSpec:
    key: str
    label: str
    kind: str  # "brush" or "eraser"
    color: str | None  # None means follow the colour wheel's current pick
    width: float
    brush_type: str = "pen"


@dataclass(frozen=True)
class ResolvedTool:
    key: str
    label: str
    kind: str
    color: str
    width: float
    brush_type: str


DEFAULT_CUSTOM_COLOR = "#C026D3"

# Clockwise from 12 o'clock: six slots, 60 degrees apart.
DEFAULT_SLOTS: tuple[ToolSpec, ...] = (
    ToolSpec("ink", "墨黑", "brush", "#17211D", 8.0),
    ToolSpec("teal", "青绿", "brush", "#0F766E", 8.0),
    ToolSpec("orange", "橙红", "brush", "#DC4A1E", 10.0),
    ToolSpec("custom", "自选色", "brush", None, 8.0),
    ToolSpec("indigo", "靛蓝", "brush", "#4338CA", 8.0),
    ToolSpec("eraser", "橡皮擦", "eraser", "#CBD5D1", 52.0),
)


class ToolState:
    """Single source of truth shared by toolbar, gestures and the wheel."""

    def __init__(
        self,
        slots: Iterable[ToolSpec] = DEFAULT_SLOTS,
        current_index: int = 0,
        custom_color: str = DEFAULT_CUSTOM_COLOR,
    ) -> None:
        self._slots = tuple(slots)
        if not self._slots:
            raise ValueError("at least one tool slot is required")
        if not 0 <= current_index < len(self._slots):
            raise ValueError("current tool index is out of range")
        self._current_index = current_index
        self.custom_color = custom_color

    @property
    def current_index(self) -> int:
        return self._current_index

    @property
    def slots(self) -> tuple[ToolSpec, ...]:
        return self._slots

    def select(self, index: int) -> None:
        if not 0 <= index < len(self._slots):
            raise ValueError("tool index is out of range")
        self._current_index = index

    def set_custom_color(self, color: str) -> None:
        self.custom_color = color

    def resolve(self, index: int | None = None) -> ResolvedTool:
        tool_index = self._current_index if index is None else index
        slot = self._slots[tool_index]
        return ResolvedTool(
            key=slot.key,
            label=slot.label,
            kind=slot.kind,
            color=slot.color if slot.color is not None else self.custom_color,
            width=slot.width,
            brush_type=slot.brush_type,
        )

    @property
    def current_tool(self) -> ResolvedTool:
        return self.resolve()

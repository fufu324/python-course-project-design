from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

from .config import CONFIG
from .gestures import Vec2
from .tools import ResolvedTool


def _point_segment_distance(point: Vec2, start: Vec2, end: Vec2) -> float:
    vx = end[0] - start[0]
    vy = end[1] - start[1]
    length_sq = vx * vx + vy * vy
    if length_sq < 1e-12:
        return math.hypot(point[0] - start[0], point[1] - start[1])
    t = ((point[0] - start[0]) * vx + (point[1] - start[1]) * vy) / length_sq
    t = max(0.0, min(1.0, t))
    px = start[0] + t * vx
    py = start[1] + t * vy
    return math.hypot(point[0] - px, point[1] - py)


@dataclass(frozen=True)
class Stroke:
    tool_key: str
    kind: str
    brush_type: str
    color: str
    width: float
    points: tuple[Vec2, ...]


class BoardModel:
    """Vector whiteboard with undo/redo, clear and whole-stroke erasing."""

    def __init__(
        self, min_point_distance: float = CONFIG.stroke_min_point_distance
    ) -> None:
        self._strokes: list[Stroke] = []
        self._undo: list[list[Stroke]] = []
        self._redo: list[list[Stroke]] = []
        self._active_tool: ResolvedTool | None = None
        self._active_points: list[Vec2] = []
        self._eraser_before: list[Stroke] | None = None
        self._erased_any = False
        self._min_distance = min_point_distance
        self.revision = 0
        self.saved_revision = 0

    @property
    def strokes(self) -> tuple[Stroke, ...]:
        return tuple(self._strokes)

    @property
    def active_points(self) -> tuple[Vec2, ...]:
        return tuple(self._active_points)

    @property
    def active_tool(self) -> ResolvedTool | None:
        return self._active_tool

    @property
    def drawing(self) -> bool:
        return self._active_tool is not None

    @property
    def dirty(self) -> bool:
        return self.revision != self.saved_revision

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def mark_saved(self) -> None:
        self.saved_revision = self.revision

    def reset(self) -> None:
        """Start a blank board and discard all undo/redo history."""
        self._strokes.clear()
        self._undo.clear()
        self._redo.clear()
        self._active_tool = None
        self._active_points.clear()
        self._eraser_before = None
        self._erased_any = False
        self._changed()

    def _changed(self) -> None:
        self.revision += 1

    def _checkpoint(self) -> None:
        self._undo.append(self._strokes.copy())
        self._redo.clear()

    def begin_stroke(self, tool: ResolvedTool, point: Vec2) -> None:
        if self.drawing:
            self.end_stroke()
        self._active_tool = tool
        self._active_points = [point]
        if tool.kind == "eraser":
            self._eraser_before = self._strokes.copy()
            self._erased_any = False
            self._erase_segment(point, point)

    def move_stroke(self, point: Vec2) -> None:
        if not self.drawing:
            return
        previous = self._active_points[-1]
        if previous == point:
            return
        if self._active_tool and self._active_tool.kind == "eraser":
            self._active_points.append(point)
            self._erase_segment(previous, point)
            return
        if math.hypot(point[0] - previous[0], point[1] - previous[1]) < self._min_distance:
            return
        self._active_points.append(point)

    def end_stroke(self) -> None:
        if not self.drawing or self._active_tool is None:
            return
        tool = self._active_tool
        if tool.kind == "eraser":
            if self._erased_any and self._eraser_before is not None:
                self._undo.append(self._eraser_before)
                self._redo.clear()
        else:
            if self._active_points:
                self._checkpoint()
                self._strokes.append(
                    Stroke(
                        tool_key=tool.key,
                        kind=tool.kind,
                        brush_type=tool.brush_type,
                        color=tool.color,
                        width=tool.width,
                        points=tuple(self._active_points),
                    )
                )
                self._changed()
        self._active_tool = None
        self._active_points = []
        self._eraser_before = None
        self._erased_any = False

    def _erase_segment(self, start: Vec2, end: Vec2) -> None:
        if self._active_tool is None:
            return
        eraser_radius = self._active_tool.width / 2.0
        kept: list[Stroke] = []
        removed = 0
        for stroke in self._strokes:
            threshold = eraser_radius + stroke.width / 2.0
            hit = self._stroke_hits(stroke.points, start, end, threshold)
            if hit:
                removed += 1
            else:
                kept.append(stroke)
        if removed:
            self._strokes = kept
            self._erased_any = True
            self._changed()

    @staticmethod
    def _stroke_hits(
        points: tuple[Vec2, ...], start: Vec2, end: Vec2, threshold: float
    ) -> bool:
        if len(points) == 1:
            return _point_segment_distance(points[0], start, end) <= threshold
        for a, b in zip(points, points[1:]):
            if _segments_intersect_within(a, b, start, end, threshold):
                return True
        return False

    def undo(self) -> bool:
        if not self._undo or self.drawing:
            return False
        self._redo.append(self._strokes.copy())
        self._strokes = self._undo.pop()
        self._changed()
        return True

    def redo(self) -> bool:
        if not self._redo or self.drawing:
            return False
        self._undo.append(self._strokes.copy())
        self._strokes = self._redo.pop()
        self._changed()
        return True

    def clear(self) -> bool:
        if not self._strokes or self.drawing:
            return False
        self._checkpoint()
        self._strokes = []
        self._changed()
        return True

    def iter_render_strokes(self) -> Iterable[Stroke]:
        yield from self._strokes
        if self._active_tool is not None and self._active_tool.kind == "brush" and self._active_points:
            yield Stroke(
                tool_key=self._active_tool.key,
                kind=self._active_tool.kind,
                brush_type=self._active_tool.brush_type,
                color=self._active_tool.color,
                width=self._active_tool.width,
                points=tuple(self._active_points),
            )


def _segments_intersect_within(
    a: Vec2, b: Vec2, c: Vec2, d: Vec2, distance: float
) -> bool:
    """Whether segment AB is within distance of segment CD."""
    # Endpoint-to-segment distance is sufficient for the eraser radii used here.
    if (
        _point_segment_distance(a, c, d) <= distance
        or _point_segment_distance(b, c, d) <= distance
        or _point_segment_distance(c, a, b) <= distance
        or _point_segment_distance(d, a, b) <= distance
    ):
        return True
    return _proper_intersection(a, b, c, d)


def _proper_intersection(a: Vec2, b: Vec2, c: Vec2, d: Vec2) -> bool:
    def cross(u: Vec2, v: Vec2) -> float:
        return u[0] * v[1] - u[1] * v[0]

    r = b[0] - a[0], b[1] - a[1]
    s = d[0] - c[0], d[1] - c[1]
    denom = cross(r, s)
    if abs(denom) < 1e-12:
        return False
    ca = c[0] - a[0], c[1] - a[1]
    t = cross(ca, s) / denom
    u = cross(ca, r) / denom
    return 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0

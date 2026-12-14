from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageColor, ImageDraw

from .board_model import BoardModel
from .config import CONFIG


def render_board(
    board: BoardModel,
    width: int = CONFIG.logical_width,
    height: int = CONFIG.logical_height,
    background: str = CONFIG.canvas_background,
    supersample: int = 2,
) -> Image.Image:
    """Render the board at a fixed logical resolution with supersampling."""
    factor = max(1, int(supersample))
    image = Image.new("RGB", (width * factor, height * factor), background)
    draw = ImageDraw.Draw(image)
    sx = width * factor / CONFIG.logical_width
    sy = height * factor / CONFIG.logical_height

    for stroke in board.iter_render_strokes():
        color = ImageColor.getrgb(stroke.color)
        line_width = max(1, int(round(stroke.width * min(sx, sy))))
        points = [(x * sx, y * sy) for x, y in stroke.points]
        if len(points) == 1:
            x, y = points[0]
            radius = line_width / 2.0
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
            continue
        draw.line(points, fill=color, width=line_width, joint="curve")
        radius = line_width / 2.0
        for x, y in (points[0], points[-1]):
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)

    if factor > 1:
        image = image.resize((width, height), Image.Resampling.LANCZOS)
    return image


def export_png(
    board: BoardModel,
    path: Path,
    width: int = CONFIG.logical_width,
    height: int = CONFIG.logical_height,
    background: str = CONFIG.canvas_background,
) -> Path:
    target = Path(path)
    if target.suffix.lower() != ".png":
        target = target.with_suffix(".png")
    target.parent.mkdir(parents=True, exist_ok=True)
    image = render_board(board, width, height, background)
    image.save(target, format="PNG")
    return target

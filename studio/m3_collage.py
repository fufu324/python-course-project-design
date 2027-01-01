"""State of one M3 editing session. Photos are shared, crops belong to a template."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps

from studio.collage import (
    COLLAGE_OUTPUT_SCALE,
    COLLAGE_TEMPLATES,
    MAX_COLLAGE_SLOTS,
    CollageStore,
    CollageTemplate,
    CollageView,
    clamp_opening_view,
    render_collage_slots,
)


def load_photo(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def save_collage(
    store: CollageStore, template: CollageTemplate,
    photos: tuple[Image.Image | None, ...], views: tuple[CollageView, ...],
) -> tuple[Path, Image.Image]:
    if None in photos:
        raise ValueError("请先填满所有空格。")
    image = render_collage_slots(photos, template, views, output_scale=COLLAGE_OUTPUT_SCALE)
    path = store.save(image)
    image.thumbnail((600, 530), Image.Resampling.LANCZOS)
    return path, image


class CollageDraft:
    def __init__(self, return_page: str) -> None:
        self.return_page = return_page
        self.template = COLLAGE_TEMPLATES[0]
        self.selected = 0
        self.paths: list[Path | None] = [None] * MAX_COLLAGE_SLOTS
        self.images: list[Image.Image | None] = [None] * MAX_COLLAGE_SLOTS
        self._views = {t.id: [CollageView() for _ in t.openings] for t in COLLAGE_TEMPLATES}
        self._preview: Image.Image | None = None
        self.saved: tuple[Path, Image.Image] | None = None
        self.dirty = False

    @property
    def views(self) -> list[CollageView]:
        return self._views[self.template.id]

    @property
    def photos(self) -> tuple[Image.Image | None, ...]:
        return tuple(self.images[:len(self.template.openings)])

    @property
    def view(self) -> CollageView:
        return self.views[self.selected]

    def preview(self) -> Image.Image:
        if self._preview is None:
            self._preview = render_collage_slots(self.photos, self.template, self.views)
        return self._preview

    def _changed(self) -> None:
        self._preview = None
        self.saved = None
        self.dirty = True

    def switch(self, template: CollageTemplate) -> None:
        if template == self.template:
            return
        self.template = template
        self.selected = min(self.selected, len(self.views) - 1)
        self._preview = None
        if self.saved is not None:
            self._changed()

    def replace(self, path: Path | None, image: Image.Image | None) -> None:
        index = self.selected
        empty = self.images[index] is None
        self.paths[index] = path
        self.images[index] = image
        for views in self._views.values():
            if index < len(views):
                views[index] = CollageView()
        self._changed()
        if empty and image is not None and None in self.photos:
            self.selected = self.photos.index(None)

    def clear(self) -> None:
        self.paths[:] = [None] * MAX_COLLAGE_SLOTS
        self.images[:] = [None] * MAX_COLLAGE_SLOTS
        for views in self._views.values():
            views[:] = [CollageView() for _ in views]
        self.selected = 0
        self._changed()

    def adjust(self, view: CollageView) -> None:
        image = self.images[self.selected]
        if image is None:
            return
        view = clamp_opening_view(view, image.size, self.template.openings[self.selected])
        if view != self.view:
            self.views[self.selected] = view
            self._changed()

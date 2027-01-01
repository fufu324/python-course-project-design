from __future__ import annotations

import os
import time
import tkinter as tk
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tkinter import filedialog
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageTk

from studio import m3_ui
from studio.app_metadata import M3_WINDOW_TITLE
from studio.catalog import ACCESSORIES, BACKGROUNDS, get_background
from studio.collage import MAX_ZOOM, MIN_ZOOM, ZOOM_STEP, CollageStore, CollageView, get_collage_template
from studio.frames import (
    FRAME_TYPES,
    FramedPhotoStore,
    flatten_framed_photo,
    get_frame_style,
    get_frame_type,
    render_framed_photo,
    styles_for_type,
)
from studio.m1_app import M1Application, FLASH_ALPHAS, FLASH_STEP_MS
from studio.m3_collage import CollageDraft, load_photo, save_collage
from studio.paths import COLLAGES_DIR
from studio.settings import active_accessory_ids, selected_accessory_ids

WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 902
WINDOW_GEOMETRY = f"{WINDOW_WIDTH}x{WINDOW_HEIGHT}"
WINDOW_FRAME_ALLOWANCE_X = 24
WINDOW_FRAME_ALLOWANCE_Y = 56
WINDOW_WIDTH_FILL = 0.94
WINDOW_HEIGHT_FILL = 0.95
WINDOW_MIN_SCALE = 0.5
WINDOW_MAX_SCALE = 2.0
DEFAULT_M3_HINT = "点击已拍槽位可单张重拍 · 短按拍摄 · 长按连拍"
MODEL_PLACEHOLDER = "正在启动摄像头与识别模型…"
WAITING_PLACEHOLDER = "正在等待实时画面…"


def compute_m3_window_layout(
    work_area: tuple[int, int, int, int],
) -> tuple[int, int, int, int, float]:
    """Scale the fixed 1280x902 stage to fill the available desktop area."""
    left, top, right, bottom = work_area
    work_width = max(1, right - left)
    work_height = max(1, bottom - top)
    usable_width = max(1.0, work_width - WINDOW_FRAME_ALLOWANCE_X)
    usable_height = max(1.0, work_height - WINDOW_FRAME_ALLOWANCE_Y)
    scale = min(
        usable_width * WINDOW_WIDTH_FILL / WINDOW_WIDTH,
        usable_height * WINDOW_HEIGHT_FILL / WINDOW_HEIGHT,
        WINDOW_MAX_SCALE,
    )
    scale = max(WINDOW_MIN_SCALE, scale)
    width = max(1, int(round(WINDOW_WIDTH * scale)))
    height = max(1, int(round(WINDOW_HEIGHT * scale)))
    outer_width = width + WINDOW_FRAME_ALLOWANCE_X
    outer_height = height + WINDOW_FRAME_ALLOWANCE_Y
    x = left + max(0, (work_width - outer_width) // 2)
    y = top + max(0, (work_height - outer_height) // 2)
    return width, height, x, y, scale


class M3Application(M1Application):
    """Pink scrapbook studio UI layered over the proven M1/M2 capture pipeline."""

    def __init__(self) -> None:
        self._m3_ready = False
        self._m3_window_width = WINDOW_WIDTH
        self._m3_window_height = WINDOW_HEIGHT
        self._m3_window_scale = 1.0
        self._m3_scale_x = 1.0
        self._m3_scale_y = 1.0
        self._page = "home"
        self._draft: CollageDraft | None = None
        self._show_saved = False
        self._sources: list[tuple[str, Path]] = []
        self._busy: str | None = None
        self._collage_job: str | None = None
        self._drag_origin = (0, 0, CollageView())
        self._collage_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="m3-collage")
        self._dialog: m3_ui.Dialog | None = None
        self._dialog_action: Callable[[], None] | None = None
        self._guide_return_page = "home"
        self._guide_ack_page = "frame_type"
        self._selected_type_id = "solo"
        self._selected_style_id = styles_for_type("solo")[0].id
        self._type_scroll = 0
        self._style_scroll = 0
        self._session_style_id: str | None = None
        self._capture_slots: list[Path | None] = []
        self._slot_images: list[Image.Image | None] = []
        self._slot_preview_arrays: list[np.ndarray | None] = []
        self._last_framed_path: Path | None = None
        self._result_image: Image.Image | None = None
        self._selected_slot: int | None = None
        self._replacement_target: int | None = None
        self._deck_tab = "background"
        self._deck_scroll = {"background": 0, "effects": 0, "person": 0}
        self._m3_sound_enabled = True
        self._hover_id: str | None = None
        self._pressed_id: str | None = None
        self._hotspots: tuple[m3_ui.Hotspot, ...] = ()
        self._m3_live_array: np.ndarray | None = None
        self._m3_placeholder_text = MODEL_PLACEHOLDER
        self._m3_worker_error: str | None = None
        self._m3_recent_paths: list[Path] = []
        self._m3_flash_alpha = 0.0
        self._m3_flash_index = 0
        self._m3_refresh_job: str | None = None
        self._m3_viewer_window: tk.Toplevel | None = None
        self._m3_viewer_photo: ImageTk.PhotoImage | None = None
        self._m3_base_photo: ImageTk.PhotoImage | None = None
        self._m3_preview_photo: ImageTk.PhotoImage | None = None
        self._canvas: tk.Canvas | None = None
        self._base_item: int | None = None
        self._preview_item: int | None = None

        super().__init__()
        # M3 enters capture explicitly. An inherited M1 auto-start can otherwise
        # outlive the window or restart a failed camera without a Retry click.
        self._cancel_job("_start_worker_job")

        if getattr(self, "_header", None) is not None:
            self._header.pack_forget()
        if getattr(self, "_body", None) is not None:
            self._body.pack_forget()
        self.root.title(M3_WINDOW_TITLE)
        self.root.protocol("WM_DELETE_WINDOW", self._request_exit)
        self.root.configure(bg="#FFF6F3")
        self.root.resizable(False, False)
        self._m3_center_window()

        self._canvas = tk.Canvas(
            self.root,
            width=self._m3_window_width,
            height=self._m3_window_height,
            bg="#FFF6F3",
            highlightthickness=0,
            bd=0,
        )
        self._canvas.pack(fill=tk.BOTH, expand=True)
        self._base_item = self._canvas.create_image(0, 0, anchor="nw")
        preview_x, preview_y = self._m3_design_point(
            m3_ui.PREVIEW_BOX[0],
            m3_ui.PREVIEW_BOX[1],
        )
        self._preview_item = self._canvas.create_image(
            preview_x,
            preview_y,
            anchor="nw",
            state=tk.HIDDEN,
        )
        self._canvas.bind("<Motion>", self._on_mouse_move)
        self._canvas.bind("<Leave>", self._on_mouse_leave)
        self._canvas.bind("<ButtonPress-1>", self._on_mouse_press)
        self._canvas.bind("<ButtonRelease-1>", self._on_mouse_release)
        self._canvas.bind("<MouseWheel>", self._on_mouse_wheel)

        original_play = self._shutter_sound._play_sound
        self._shutter_sound._play_sound = self._m3_play_sound_wrapper(original_play)
        self._framed_store = FramedPhotoStore(COLLAGES_DIR)
        self._collage_store = CollageStore(COLLAGES_DIR)
        self._m3_refresh_recent()
        self._m3_bind_shortcuts()
        self._m3_ready = True
        self._render_page()

    def _m3_play_sound_wrapper(self, original: Any) -> Any:
        def play(path: str) -> bool:
            if not self._m3_sound_enabled:
                return False
            return bool(original(path))

        return play


    def _m3_center_window(self) -> None:
        try:
            work_area = m3_ui_work_area(self.root)
        except Exception:
            work_area = (
                0,
                0,
                WINDOW_WIDTH + WINDOW_FRAME_ALLOWANCE_X,
                WINDOW_HEIGHT + WINDOW_FRAME_ALLOWANCE_Y,
            )
        width, height, x, y, scale = compute_m3_window_layout(work_area)
        self._m3_window_width = width
        self._m3_window_height = height
        self._m3_window_scale = scale
        self._m3_scale_x = width / WINDOW_WIDTH
        self._m3_scale_y = height / WINDOW_HEIGHT
        try:
            self.root.geometry(f"{width}x{height}{x:+d}{y:+d}")
            self.root.minsize(width, height)
            self.root.maxsize(width, height)
        except tk.TclError:
            pass

    def _m3_design_point(self, x: float, y: float) -> tuple[int, int]:
        return int(round(x * self._m3_scale_x)), int(round(y * self._m3_scale_y))

    def _m3_window_point(self, x: float, y: float) -> tuple[int, int]:
        return int(x / self._m3_scale_x), int(y / self._m3_scale_y)

    def _m3_scaled_preview_box(self) -> tuple[int, int, int, int]:
        left, top, right, bottom = m3_ui.PREVIEW_BOX
        x0, y0 = self._m3_design_point(left, top)
        x1, y1 = self._m3_design_point(right, bottom)
        return x0, y0, x1, y1

    def _m3_scale_scene_image(self, image: Image.Image) -> Image.Image:
        target = (self._m3_window_width, self._m3_window_height)
        if image.size == target:
            return image
        return image.resize(target, Image.Resampling.LANCZOS)

    def _m3_scale_preview_image(self, image: Image.Image) -> Image.Image:
        x0, y0, x1, y1 = self._m3_scaled_preview_box()
        target = (max(1, x1 - x0), max(1, y1 - y0))
        if image.size == target:
            return image
        return image.resize(target, Image.Resampling.BICUBIC)

    # ------------------------------------------------------------------
    # M1 lifecycle hooks

    def _bind_shortcuts(self) -> None:
        # The M1 bindings reference retired widgets; M3 installs its own.
        return

    def _apply_window_layout(self) -> None:
        self._layout_job = None

    def _on_body_configure(self, _event: tk.Event) -> None:
        return

    def _start_worker(self) -> None:
        if self._page != "capture":
            self._start_worker_job = None
            return
        super()._start_worker()

    def _cancel_polling(self, *, keep_events: bool) -> None:
        self._cancel_job("_m3_refresh_job")
        self._cancel_job("_collage_job")
        super()._cancel_polling(keep_events=keep_events)

    def _set_status(self, text: str, tone: str = "neutral") -> None:
        super()._set_status(text, tone)
        if self._m3_ready and self._page == "capture":
            self._schedule_m3_refresh()

    def _set_hint(self, text: str, timeout_ms: int | None = None) -> None:
        super()._set_hint(text, timeout_ms)
        if self._m3_ready and self._page == "capture":
            self._schedule_m3_refresh()

    def _set_default_hint(self) -> None:
        if self._m3_ready and self._worker_state == "running":
            self._set_hint(self._selection_hint() or DEFAULT_M3_HINT)
        else:
            super()._set_default_hint()

    def _selection_hint(self) -> str | None:
        if self._replacement_target is not None:
            return f"下一张将替换第 {self._replacement_target + 1} 张 · 其他照片保留"
        if self._selected_slot is not None:
            return f"已选中第 {self._selected_slot + 1} 张 · 点击“重拍此张”，或再次点击槽位取消"
        return None

    def _apply_settings(self, candidate: Any) -> None:
        super()._apply_settings(candidate)
        if self._m3_ready:
            self._sync_deck_scroll_to_selection()
            if self._page == "capture":
                self._schedule_m3_refresh()

    def _show_action_error(self, title: str, message: str, *, parent: tk.Misc | None = None) -> None:
        if self._m3_ready:
            self._show_dialog(m3_ui.Dialog(title, message))
        else:
            super()._show_action_error(title, message, parent=parent)

    def _show_dialog(self, dialog: m3_ui.Dialog, action: Callable[[], None] | None = None) -> None:
        if self._closing:
            return
        self._dialog = dialog
        self._dialog_action = action
        self._hover_id = self._pressed_id = None
        self._render_page()

    def _dismiss_dialog(self, *, confirm: bool) -> None:
        action = self._dialog_action
        self._dialog = None
        self._dialog_action = None
        self._hover_id = self._pressed_id = None
        if confirm and action is not None:
            action()
        else:
            self._render_page()

    def _request_exit(self) -> None:
        if self._closing or self._dialog is not None or self._busy:
            return
        self._cancel_capture_activity()
        self._close_m3_photo_viewer()
        self._show_dialog(
            m3_ui.Dialog("退出拍照工作室？", "未保存的编辑将丢失，已保存的照片和成品会保留。", "确认退出"),
            self._on_window_close,
        )

    def _handle_gesture(self, gesture: str) -> None:
        if (self._page == "capture" and not self._stop_event.is_set()
                and self._dialog is None and self._m3_viewer_window is None):
            super()._handle_gesture(gesture)

    def _sync_countdown_overlay(self) -> None:
        return

    # ------------------------------------------------------------------
    # Worker events and preview

    def _placeholder(self, text: str) -> None:
        self._cancel_job("_flash_job")
        self._flash_active = False
        self._m3_flash_alpha = 0.0
        self._placeholder_text = text
        self._last_preview_frame = None
        self._last_preview_image = None
        self._last_preview_photo = None
        self._photo = None
        self._m3_live_array = None
        self._m3_placeholder_text = text
        if self._m3_ready and self._page == "capture":
            self._refresh_preview_only()

    def _handle_runtime_ready(self) -> None:
        if self._closing or self._stop_event.is_set():
            return
        self._worker_state = "running"
        self._m3_worker_error = None
        self._set_status("预览中", "ok")
        self._set_default_hint()
        self._placeholder_text = WAITING_PLACEHOLDER
        if self._m3_live_array is None:
            self._m3_placeholder_text = WAITING_PLACEHOLDER
        # Publish the enabled shutter and the ready preview in one render.
        self._render_page()

    def _handle_worker_error(self, event: dict[str, Any]) -> None:
        super()._handle_worker_error(event)
        self._m3_worker_error = str(event.get("message", "预览启动失败。"))
        self._m3_live_array = None
        self._m3_placeholder_text = "预览不可用，请检查设备或模型后点击 Retry。"
        if self._m3_ready and self._page == "capture" and self._dialog is None:
            self._show_action_error("实时预览不可用", self._m3_worker_error + "\n检查设备或模型后，点击 Retry 重试。")

    def _handle_worker_stopped(self) -> None:
        super()._handle_worker_stopped()
        if self._closing or not self._stop_event.is_set():
            return
        # A quick return to capture can precede the previous worker's final
        # event. Only start the next reader after the old camera was released.
        if self._page == "capture":
            self._start_worker()

    def _poll_preview(self) -> None:
        self._poll_preview_job = None
        item = self._mailbox.take()
        if item is not None and not self._closing and not self._stop_event.is_set():
            frame, _meta = item
            self._last_preview_frame = frame
            self._m3_live_array = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if self._m3_ready and self._page == "capture" and not self._flash_active:
                self._refresh_preview_only()
        if not self._closing:
            try:
                self._poll_preview_job = self.root.after(30, self._poll_preview)
            except tk.TclError:
                pass

    def _update_preview_display(self, frame_bgr: np.ndarray, *, force: bool = False) -> None:
        if self._closing:
            return
        self._last_preview_frame = frame_bgr
        self._m3_live_array = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if self._m3_ready and self._page == "capture":
            self._refresh_preview_only()

    def _trigger_capture_flash(self) -> None:
        if self._closing or self._page != "capture":
            return
        self._cancel_job("_flash_job")
        self._flash_active = True
        self._m3_flash_index = 0
        self._m3_flash_alpha = FLASH_ALPHAS[0]
        self._refresh_preview_only()
        try:
            self._flash_job = self.root.after(FLASH_STEP_MS, self._m3_draw_flash_step)
        except tk.TclError:
            self._flash_job = None
            self._flash_active = False
            self._m3_flash_alpha = 0.0

    def _m3_draw_flash_step(self) -> None:
        self._flash_job = None
        self._m3_flash_index += 1
        if self._closing or self._page != "capture":
            self._flash_active = False
            self._m3_flash_alpha = 0.0
            return
        if self._m3_flash_index < len(FLASH_ALPHAS):
            self._m3_flash_alpha = FLASH_ALPHAS[self._m3_flash_index]
            self._refresh_preview_only()
            try:
                self._flash_job = self.root.after(FLASH_STEP_MS, self._m3_draw_flash_step)
            except tk.TclError:
                self._flash_job = None
                self._flash_active = False
                self._m3_flash_alpha = 0.0
            return
        self._flash_active = False
        self._m3_flash_alpha = 0.0
        self._refresh_preview_only()

    # ------------------------------------------------------------------
    # Session and photo slots

    def _m3_refresh_recent(self) -> None:
        try:
            self._m3_recent_paths = list(self._photo_store.list_photos(limit=3))
        except Exception:
            self._m3_recent_paths = []

    def _slot_count(self) -> int:
        if self._session_style_id is not None:
            style = get_frame_style(self._session_style_id)
            return get_frame_type(style.type_id).slot_count
        return len(self._capture_slots)

    def _filled_count(self) -> int:
        return sum(1 for path in self._capture_slots if path is not None)

    def _ensure_session(self, style_id: str) -> None:
        style = get_frame_style(style_id)
        count = get_frame_type(style.type_id).slot_count
        if (
            self._session_style_id == style_id
            and len(self._capture_slots) == count
            and len(self._slot_images) == count
            and len(self._slot_preview_arrays) == count
        ):
            return
        self._session_style_id = style_id
        self._capture_slots = [None] * count
        self._slot_images = [None] * count
        self._slot_preview_arrays = [None] * count
        self._last_framed_path = None
        self._result_image = None
        self._selected_slot = None
        self._replacement_target = None

    def _clear_session_slots(self) -> None:
        count = len(self._capture_slots)
        if count <= 0 and self._session_style_id is not None:
            count = self._slot_count()
        self._capture_slots = [None] * count
        self._slot_images = [None] * count
        self._slot_preview_arrays = [None] * count
        self._last_framed_path = None
        self._result_image = None
        self._selected_slot = None
        self._replacement_target = None

    @staticmethod
    def _load_slot_assets(path: Path) -> tuple[Image.Image, np.ndarray]:
        with Image.open(path) as source:
            full = source.convert("RGB")
            full.load()
        preview = full.copy()
        preview.thumbnail((720, 720), Image.Resampling.LANCZOS)
        array = np.ascontiguousarray(np.asarray(preview))
        return full, array

    def _assign_photo_to_slot(self, path: Path) -> bool:
        return self._assign_photo_to_slot_at(path)

    def _assign_photo_to_slot_at(self, path: Path, target_index: int | None = None) -> bool:
        if len(self._capture_slots) != self._slot_count():
            return False
        if target_index is None:
            try:
                index = self._capture_slots.index(None)
            except ValueError:
                return False
        else:
            if not 0 <= target_index < len(self._capture_slots):
                return False
            index = target_index
        try:
            full, array = self._load_slot_assets(path)
        except (OSError, ValueError):
            return False
        self._capture_slots[index] = path
        self._slot_images[index] = full
        self._slot_preview_arrays[index] = array
        self._m3_refresh_recent()
        return True

    def _save_framed_result(self) -> Path | None:
        if self._session_style_id is None:
            return None
        photos = [image for image in self._slot_images if image is not None]
        needed = self._slot_count()
        if len(photos) != needed or any(image is None for image in self._slot_images):
            return None
        try:
            rendered = render_framed_photo(
                self._session_style_id,
                self._slot_images,
                target_long_edge=1600,
            )
            flattened = flatten_framed_photo(rendered)
            saved = self._framed_store.save(flattened)
        except Exception as exc:
            self._set_status("成品未保存", "error")
            self._show_action_error("成品保存失败", f"照片已保留，点击 Continue 重试。\n{exc}")
            return None
        self._last_framed_path = saved
        self._result_image = flattened
        return saved

    def _on_capture_complete(self, *, replaced_index: int | None = None) -> None:
        was_burst = bool(self._burst_active or self._burst_stopping)
        if was_burst or self._capture_hold_source is not None:
            self._abort_burst()
            self._cancel_job("_burst_hold_job")
            self._capture_hold_source = None
        self._cancel_countdown(notify=False)
        if replaced_index is None:
            saved = self._last_framed_path or self._save_framed_result()
        else:
            saved = self._save_framed_result()
        if saved is not None:
            self._set_status("已完成", "ok")
            if replaced_index is not None:
                self._set_hint(f"已替换第 {replaced_index + 1} 张 · 成品已重新生成", timeout_ms=5500)
            else:
                self._set_hint("成品已保存 · 点击 Continue 查看", timeout_ms=5000)
        self._render_page()
        self._refresh_preview_only()

    def _handle_photo_saved(self, event: dict[str, Any]) -> None:
        replacement_target = self._replacement_target
        was_burst = bool(self._burst_active or self._burst_stopping)
        super()._handle_photo_saved(event)
        if self._closing or self._page != "capture":
            return
        path = Path(str(event.get("path", "")))
        if not path.is_file():
            return
        if replacement_target is not None:
            if not self._assign_photo_to_slot_at(path, replacement_target):
                self._set_hint(f"第 {replacement_target + 1} 张重拍照片读取失败 · 请再拍一次", timeout_ms=4500)
                self._render_page()
                return
            self._replacement_target = None
            self._selected_slot = None
            self._last_framed_path = None
            self._result_image = None
            total = self._slot_count()
            filled = self._filled_count()
            if filled >= total:
                self._on_capture_complete(replaced_index=replacement_target)
                return
            self._set_status("预览中", "ok")
            self._set_hint(f"已替换第 {replacement_target + 1} 张 · 还需拍摄 {total - filled} 张", timeout_ms=4500)
            self._render_page()
            self._refresh_preview_only()
            return
        assigned = self._assign_photo_to_slot(path)
        if not assigned:
            self._render_page()
            return
        total = self._slot_count()
        filled = self._filled_count()
        if filled >= total:
            self._on_capture_complete()
            return
        if not was_burst and not self._burst_active:
            self._set_status("预览中", "ok")
            self._set_hint(f"已保存 {filled} / {total} 张 · 继续拍下一张", timeout_ms=3500)
        self._render_page()
        self._refresh_preview_only()

    def _selection_is_valid(self, index: int | None) -> bool:
        return (
            index is not None
            and 0 <= index < len(self._capture_slots)
            and self._capture_slots[index] is not None
        )

    def _toggle_slot_selection(self, index: int) -> None:
        if self._page != "capture" or self._replacement_target is not None:
            return
        if self._composition_change_locked() or self._worker_state != "running":
            return
        if not self._selection_is_valid(index):
            return
        if self._selected_slot == index:
            self._selected_slot = None
            self._set_hint("已取消选中", timeout_ms=1800)
        else:
            self._selected_slot = index
            self._set_hint(self._selection_hint() or "", timeout_ms=None)
        self._render_page()
        self._refresh_preview_only()

    def _arm_selected_replacement(self) -> None:
        if self._page != "capture" or self._replacement_target is not None:
            return
        index = self._selected_slot
        if not self._selection_is_valid(index):
            return
        if self._composition_change_locked():
            self._set_hint("拍摄进行中，完成或取消当前拍摄后再重拍。", timeout_ms=2400)
            return
        if self._worker_state != "running":
            self._set_hint("实时预览未就绪，暂时无法重拍此张。", timeout_ms=2400)
            return
        assert index is not None
        self._replacement_target = index
        self._set_hint(self._selection_hint() or "", timeout_ms=None)
        self._render_page()
        self._refresh_preview_only()

    def _cancel_replacement_target(self) -> None:
        if self._replacement_target is None:
            return
        if self._composition_change_locked():
            self._set_hint("拍摄进行中，完成或取消当前拍摄后再操作。", timeout_ms=2400)
            return
        index = self._replacement_target
        self._replacement_target = None
        self._set_hint(f"已取消重拍 · 仍选中第 {index + 1} 张", timeout_ms=3000)
        self._render_page()
        self._refresh_preview_only()

    def _clear_slot_selection(self) -> None:
        if self._selected_slot is None and self._replacement_target is None:
            return
        if self._composition_change_locked():
            self._set_hint("拍摄进行中，完成或取消当前拍摄后再操作。", timeout_ms=2400)
            return
        was_armed = self._replacement_target is not None
        self._selected_slot = None
        self._replacement_target = None
        self._set_hint("已取消重拍与选中" if was_armed else "已取消选中", timeout_ms=2200)
        self._render_page()
        self._refresh_preview_only()

    # ------------------------------------------------------------------
    # Page state and rendering

    def _schedule_m3_refresh(self) -> None:
        if not self._m3_ready or self._closing or self._m3_refresh_job is not None:
            return
        try:
            self._m3_refresh_job = self.root.after_idle(self._flush_m3_refresh)
        except tk.TclError:
            self._m3_refresh_job = None

    def _flush_m3_refresh(self) -> None:
        self._m3_refresh_job = None
        if self._m3_ready and not self._closing:
            self._render_page()

    def _render_page(self) -> None:
        if not self._m3_ready or self._closing or self._canvas is None:
            return
        settings = self._settings_snapshot()
        hover = self._hover_id
        pressed = self._pressed_id
        page = self._page
        if page == "home":
            scene = m3_ui.build_home_scene(hover=hover, sound_enabled=self._m3_sound_enabled)
        elif page == "guide":
            scene = m3_ui.build_guide_scene(hover=hover)
        elif page == "frame_type":
            self._type_scroll = max(0, min(self._type_scroll, m3_ui.max_type_scroll(len(FRAME_TYPES))))
            scene = m3_ui.build_frame_type_scene(
                selected_type_id=self._selected_type_id,
                scroll=self._type_scroll,
                hover=hover,
                pressed=pressed,
                sound_enabled=self._m3_sound_enabled,
            )
        elif page == "frame_style":
            styles = styles_for_type(self._selected_type_id)
            self._style_scroll = max(0, min(self._style_scroll, m3_ui.max_style_scroll(len(styles))))
            scene = m3_ui.build_frame_style_scene(
                type_id=self._selected_type_id,
                selected_style_id=self._selected_style_id,
                scroll=self._style_scroll,
                hover=hover,
                pressed=pressed,
                sound_enabled=self._m3_sound_enabled,
            )
        elif page == "capture":
            style_id = self._session_style_id or self._selected_style_id
            if self._session_style_id is None:
                self._ensure_session(style_id)
            scene, resolved_scroll = m3_ui.build_capture_scene(
                style_id=style_id,
                slot_paths=self._capture_slots,
                filled=self._filled_count(),
                worker_state=self._worker_state,
                countdown_remaining=self._countdown_remaining,
                burst_active=self._burst_active,
                burst_count=self._burst_count,
                capture_pending=self._capture_pending,
                settings=settings,
                deck_tab=self._deck_tab,
                deck_scroll=self._deck_scroll.get(self._deck_tab, 0),
                recent_paths=self._m3_recent_paths,
                photo_count=self._photo_count,
                hint_text=self._hint_text,
                hover=hover,
                pressed=pressed,
                sound_enabled=self._m3_sound_enabled,
                selected_slot=self._selected_slot,
                replacement_slot=self._replacement_target,
            )
            self._deck_scroll[self._deck_tab] = resolved_scroll
        elif page == "collage" and self._draft:
            try:
                scene = m3_ui.build_collage_scene(
                    self._draft, self._sources, hover=hover, pressed=pressed,
                    sound_enabled=self._m3_sound_enabled, busy=self._busy, show_saved=self._show_saved,
                )
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                self._busy = None
                self._leave_collage()
                self._show_action_error("拼贴模板无法显示", str(exc))
                return
        elif page == "result":
            style = get_frame_style(self._selected_style_id)
            frame_type = get_frame_type(style.type_id)
            saved_name = self._last_framed_path.name if self._last_framed_path is not None else "尚未保存"
            scene = m3_ui.build_result_scene(
                result_image=self._result_image,
                frame_label=f"{frame_type.name_cn} · {style.name_cn}",
                saved_name=saved_name,
                hover=hover,
                pressed=pressed,
                sound_enabled=self._m3_sound_enabled,
            )
        else:
            scene = m3_ui.build_home_scene(hover=hover, sound_enabled=self._m3_sound_enabled)

        if self._dialog is not None:
            if page == "capture":
                scene.image.paste(self._current_preview(), m3_ui.PREVIEW_BOX[:2])
            scene = m3_ui.build_dialog_scene(scene.image, self._dialog, hover=hover, pressed=pressed)
        self._hotspots = scene.hotspots
        self._m3_base_photo = ImageTk.PhotoImage(self._m3_scale_scene_image(scene.image))
        self._canvas.itemconfigure(self._base_item, image=self._m3_base_photo)
        if page == "capture" and self._dialog is None:
            self._refresh_preview_only()
        else:
            self._canvas.itemconfigure(self._preview_item, state=tk.HIDDEN)

    def _refresh_preview_only(self) -> None:
        if not self._m3_ready or self._closing or self._canvas is None or self._page != "capture":
            return
        if self._dialog is not None:
            return
        self._m3_preview_photo = ImageTk.PhotoImage(self._m3_scale_preview_image(self._current_preview()))
        self._canvas.itemconfigure(self._preview_item, image=self._m3_preview_photo, state=tk.NORMAL)

    def _current_preview(self) -> Image.Image:
        style_id = self._session_style_id or self._selected_style_id
        total = self._slot_count()
        complete = total > 0 and self._filled_count() >= total
        placeholder: str | None = None
        if not complete and self._m3_live_array is None:
            placeholder = self._m3_placeholder_text or WAITING_PLACEHOLDER
        slot_arrays = self._slot_preview_arrays
        if len(slot_arrays) != total:
            slot_arrays = [None] * total
        hover_slot: int | None = None
        if self._hover_id is not None and self._hover_id.startswith("slot:"):
            try:
                candidate = int(self._hover_id.split(":", 1)[1])
            except ValueError:
                candidate = -1
            if (
                0 <= candidate < len(slot_arrays)
                and slot_arrays[candidate] is not None
                and self._replacement_target is None
            ):
                hover_slot = candidate
        return m3_ui.build_preview_image(
            style_id=style_id,
            live_image=self._m3_live_array,
            slot_images=slot_arrays,
            countdown_remaining=self._countdown_remaining,
            burst_active=self._burst_active,
            burst_count=self._burst_count,
            complete=complete,
            flash_alpha=self._m3_flash_alpha,
            placeholder_text=placeholder,
            selected_slot=self._selected_slot,
            replacement_slot=self._replacement_target,
            hover_slot=hover_slot,
        )

    # ------------------------------------------------------------------
    # Navigation

    def _set_page(self, page: str) -> None:
        self._page = page
        if page in {"home", "frame_style"} and self._worker_active:
            self._stop_event.set()
            self._worker_state = "stopping"
            self._placeholder(MODEL_PLACEHOLDER)
        self._hover_id = None
        self._pressed_id = None
        if self._canvas is not None:
            try:
                self._canvas.configure(cursor="")
            except tk.TclError:
                pass
        self._render_page()

    def _cancel_capture_activity(self) -> None:
        if self._countdown_remaining is not None:
            self._cancel_countdown(notify=False)
        if self._burst_active or self._burst_stopping or self._capture_hold_source is not None:
            self._abort_burst()
            self._cancel_job("_burst_hold_job")
            self._capture_hold_source = None
        self._cancel_job("_flash_job")
        self._flash_active = False
        self._m3_flash_alpha = 0.0

    def _go_home(self) -> None:
        self._cancel_capture_activity()
        self._session_style_id = None
        self._capture_slots = []
        self._slot_images = []
        self._slot_preview_arrays = []
        self._last_framed_path = None
        self._result_image = None
        self._selected_slot = None
        self._replacement_target = None
        self._set_page("home")

    def _open_guide(self, *, return_page: str, ack_page: str) -> None:
        self._guide_return_page = return_page
        self._guide_ack_page = ack_page
        self._set_page("guide")

    def _show_frame_type(self) -> None:
        if self._selected_type_id not in {item.id for item in FRAME_TYPES}:
            self._selected_type_id = FRAME_TYPES[0].id
        self._set_page("frame_type")

    def _show_frame_style(self) -> None:
        styles = styles_for_type(self._selected_type_id)
        if self._selected_style_id not in {style.id for style in styles}:
            self._selected_style_id = styles[0].id
        self._ensure_style_visible()
        self._set_page("frame_style")

    def _enter_capture(self) -> None:
        style_id = self._selected_style_id
        self._ensure_session(style_id)
        self._cancel_capture_activity()
        self._selected_slot = None
        self._replacement_target = None
        self._sync_deck_scroll_to_selection()
        self._page = "capture"
        self._hover_id = None
        self._pressed_id = None
        if self._canvas is not None:
            try:
                self._canvas.configure(cursor="")
            except tk.TclError:
                pass
        if not self._worker_active and not self._closing:
            self._start_worker()
        elif self._stop_event.is_set():
            self._worker_state = "starting"
        self._render_page()
        self._refresh_preview_only()

    def _retake(self) -> None:
        self._clear_session_slots()
        self._cancel_capture_activity()
        self._page = "capture"
        self._hover_id = None
        self._pressed_id = None
        if not self._worker_active and not self._closing and self._worker_state != "error":
            self._start_worker()
        self._render_page()
        self._refresh_preview_only()

    def _retake_single(self) -> None:
        if self._filled_count() <= 0:
            return
        self._cancel_capture_activity()
        only_slot = self._slot_count() == 1 and self._filled_count() == 1
        self._selected_slot = 0 if only_slot else None
        self._replacement_target = None
        self._page = "capture"
        self._hover_id = None
        self._pressed_id = None
        if not self._worker_active and not self._closing and self._worker_state != "error":
            self._start_worker()
        if only_slot:
            self._set_hint(self._selection_hint() or DEFAULT_M3_HINT)
        else:
            self._set_hint(
                "点击要重拍的画面，再点“重拍此张” · 其他照片会保留",
                timeout_ms=6000,
            )
        self._render_page()
        self._refresh_preview_only()

    def _show_result(self) -> None:
        if self._filled_count() < self._slot_count():
            return
        if self._last_framed_path is None or self._result_image is None:
            if self._save_framed_result() is None:
                return
            self._set_status("已完成", "ok")
            self._set_hint("成品已保存", timeout_ms=5000)
        self._cancel_capture_activity()
        self._selected_slot = None
        self._replacement_target = None
        self._set_page("result")

    def _leave_capture_back(self) -> None:
        if self._capture_pending:
            self._set_hint("正在保存当前照片，请稍候…", timeout_ms=1800)
            return
        self._cancel_capture_activity()
        self._selected_slot = None
        self._replacement_target = None
        self._set_page("frame_style")

    # ------------------------------------------------------------------
    # Pointer events

    def _hit_test(self, x: int, y: int) -> m3_ui.Hotspot | None:
        for hotspot in reversed(self._hotspots):
            if hotspot.contains(x, y):
                return hotspot
        return None

    def _on_mouse_move(self, event: tk.Event) -> None:
        if self._closing:
            return
        x, y = self._m3_window_point(int(event.x), int(event.y))
        if (self._page == "collage" and self._pressed_id
                and self._pressed_id.startswith(("collage_slot:", "collage_zoom"))):
            self._drag_collage(x, y)
            return
        hit = self._hit_test(x, y)
        hotspot_id = hit.id if hit is not None and hit.enabled else None
        if hotspot_id == self._hover_id:
            return
        self._hover_id = hotspot_id
        if self._canvas is not None:
            self._canvas.configure(cursor="hand2" if hotspot_id is not None else "")
        self._render_page()

    def _on_mouse_leave(self, _event: tk.Event) -> None:
        if self._hover_id is not None:
            self._hover_id = None
            if self._canvas is not None:
                self._canvas.configure(cursor="")
            self._render_page()

    def _on_mouse_press(self, event: tk.Event) -> None:
        if self._closing:
            return
        x, y = self._m3_window_point(int(event.x), int(event.y))
        hit = self._hit_test(x, y)
        self._pressed_id = hit.id if hit is not None and hit.enabled else None
        if self._page == "collage" and self._draft and self._pressed_id:
            if self._pressed_id.startswith("collage_slot:"):
                self._draft.selected = int(self._pressed_id.split(":")[1])
                self._drag_origin = x, y, self._draft.view
            elif self._pressed_id == "collage_zoom":
                self._drag_collage(x, y)
        if self._pressed_id == "capture_primary" and self._page == "capture":
            total = self._slot_count()
            if (
                self._worker_state == "running"
                and self._countdown_remaining is None
                and self._filled_count() < total
                and self._replacement_target is None
            ):
                self._begin_capture_hold("button")
        self._render_page()

    def _on_mouse_release(self, event: tk.Event) -> None:
        if self._closing:
            return
        pressed = self._pressed_id
        x, y = self._m3_window_point(int(event.x), int(event.y))
        if self._page == "collage" and pressed and pressed.startswith(("collage_slot:", "collage_zoom")):
            self._drag_collage(x, y)
            self._pressed_id = None
            return
        self._pressed_id = None
        hit = self._hit_test(x, y)
        released_on_same = hit is not None and hit.enabled and hit.id == pressed
        if pressed == "capture_primary" and self._page == "capture":
            self._on_capture_button_release(event)
            suppress = self._suppress_capture_click
            self._suppress_capture_click = False
            if released_on_same and not suppress:
                self._on_capture_primary()
            self._render_page()
            return
        if released_on_same and pressed is not None:
            self._activate_hotspot(pressed)
        else:
            self._render_page()

    def _activate_hotspot(self, hotspot_id: str) -> None:
        if self._closing or self._busy:
            return
        if self._dialog is not None:
            if hotspot_id in {"dialog_ok", "dialog_cancel"}:
                self._dismiss_dialog(confirm=hotspot_id == "dialog_ok")
            return
        if hotspot_id == "global_close":
            self._request_exit()
            return
        if hotspot_id == "global_sound":
            self._m3_sound_enabled = not self._m3_sound_enabled
            if self._page == "capture":
                self._set_hint("音效已开启" if self._m3_sound_enabled else "音效已关闭", timeout_ms=1800)
            self._render_page()
            return
        if hotspot_id == "global_help":
            current = self._page
            if current == "capture" and self._composition_change_locked():
                self._set_hint("拍摄进行中，完成或取消当前拍摄后再查看说明。", timeout_ms=2400)
                return
            target = "frame_type" if current == "home" else current
            self._open_guide(return_page=current, ack_page=target)
            return
        if hotspot_id == "global_back":
            self._handle_back()
            return

        page = self._page
        if page == "home":
            if hotspot_id == "home_start":
                self._open_guide(return_page="home", ack_page="frame_type")
            return
        if page == "guide":
            if hotspot_id == "guide_back":
                self._leave_guide(to_ack=False)
            elif hotspot_id == "guide_ack":
                self._leave_guide(to_ack=True)
            return
        if page == "frame_type":
            if hotspot_id.startswith("type:"):
                self._select_type(hotspot_id.split(":", 1)[1])
            elif hotspot_id in {"type_prev", "type_next"}:
                self._scroll_type_cards(-1 if hotspot_id == "type_prev" else 1)
            elif hotspot_id == "select":
                if self._selected_type_id is not None:
                    self._show_frame_style()
                else:
                    self._show_action_error("尚未选择相框格数", "请先点击一张卡片，再继续。")
            return
        if page == "frame_style":
            if hotspot_id.startswith("style:"):
                self._select_style(hotspot_id.split(":", 1)[1])
            elif hotspot_id in {"style_prev", "style_next"}:
                self._scroll_style_cards(-1 if hotspot_id == "style_prev" else 1)
            elif hotspot_id == "enter":
                if self._selected_style_id is not None:
                    self._enter_capture()
                else:
                    self._show_action_error("尚未选择相框样式", "请先点击一张卡片，再继续。")
            return
        if page == "capture":
            self._activate_capture_hotspot(hotspot_id)
            return
        if page == "collage":
            self._activate_collage(hotspot_id)
            return
        if page == "result":
            if hotspot_id == "result_collage":
                self._open_m3_collage()
            elif hotspot_id == "result_folder":
                self._open_framed_folder()
            elif hotspot_id == "result_retake_single":
                self._retake_single()
            elif hotspot_id == "result_retake":
                self._retake()
            elif hotspot_id == "result_home":
                self._go_home()

    def _handle_back(self) -> None:
        page = self._page
        if page == "frame_type":
            self._open_guide(return_page="home", ack_page="frame_type")
        elif page == "frame_style":
            self._set_page("frame_type")
        elif page == "capture":
            self._leave_capture_back()
        elif page == "result":
            self._set_page("capture")
        elif page == "collage":
            self._collage_back()
        elif page == "guide":
            self._leave_guide(to_ack=False)

    def _leave_guide(self, *, to_ack: bool) -> None:
        target = self._guide_ack_page if to_ack else self._guide_return_page
        if target == "frame_type":
            self._show_frame_type()
        elif target == "frame_style":
            self._show_frame_style()
        elif target == "capture":
            self._page = "capture"
            self._hover_id = None
            self._pressed_id = None
            if not self._worker_active and not self._closing and self._worker_state != "error":
                self._start_worker()
            self._render_page()
            self._refresh_preview_only()
        elif target == "result":
            self._set_page("result")
        else:
            self._set_page(target)

    def _select_type(self, type_id: str, *, ensure_visible: bool = False) -> None:
        try:
            get_frame_type(type_id)
        except KeyError:
            return
        if type_id != self._selected_type_id:
            self._selected_type_id = type_id
            styles = styles_for_type(type_id)
            self._selected_style_id = styles[0].id
            self._style_scroll = 0
        if ensure_visible:
            self._ensure_type_visible()
        self._render_page()

    def _select_style(self, style_id: str, *, ensure_visible: bool = False) -> None:
        style = get_frame_style(style_id)
        if style.type_id != self._selected_type_id:
            return
        self._selected_style_id = style_id
        if ensure_visible:
            self._ensure_style_visible()
        self._render_page()

    def _ensure_type_visible(self) -> None:
        ids = [item.id for item in FRAME_TYPES]
        if self._selected_type_id not in ids:
            return
        index = ids.index(self._selected_type_id)
        rect = m3_ui.type_card_rect(index, self._type_scroll)
        left = m3_ui.TYPE_VIEW[0] + 4
        right_limit = m3_ui.FADE_X0 - 6
        if rect[0] < left:
            self._type_scroll -= left - rect[0]
        elif rect[2] > right_limit:
            self._type_scroll += rect[2] - right_limit
        self._type_scroll = max(0, min(self._type_scroll, m3_ui.max_type_scroll(len(FRAME_TYPES))))

    def _ensure_style_visible(self) -> None:
        styles = styles_for_type(self._selected_type_id)
        ids = [style.id for style in styles]
        if self._selected_style_id not in ids:
            return
        index = ids.index(self._selected_style_id)
        rect = m3_ui.style_card_rect(index, self._style_scroll)
        left = m3_ui.STYLE_VIEW[0] + 4
        right_limit = m3_ui.FADE_X0 - 6
        if rect[0] < left:
            self._style_scroll -= left - rect[0]
        elif rect[2] > right_limit:
            self._style_scroll += rect[2] - right_limit
        self._style_scroll = max(0, min(self._style_scroll, m3_ui.max_style_scroll(len(styles))))

    def _scroll_type_cards(self, direction: int) -> None:
        limit = m3_ui.max_type_scroll(len(FRAME_TYPES))
        self._type_scroll = max(
            0,
            min(self._type_scroll + direction * m3_ui.TYPE_CARD_STEP, limit),
        )
        self._render_page()

    def _scroll_style_cards(self, direction: int) -> None:
        styles = styles_for_type(self._selected_type_id)
        limit = m3_ui.max_style_scroll(len(styles))
        self._style_scroll = max(
            0,
            min(self._style_scroll + direction * m3_ui.STYLE_CARD_STEP, limit),
        )
        self._render_page()

    # ------------------------------------------------------------------
    # Capture controls

    def _on_capture_primary(self) -> None:
        if self._page != "capture":
            return
        total = self._slot_count()
        is_replacing = self._replacement_target is not None
        if not is_replacing and total > 0 and self._filled_count() >= total:
            self._show_result()
            return
        if self._countdown_remaining is not None:
            self._cancel_countdown()
            self._render_page()
            return
        if self._worker_state == "error":
            if not self._worker_active:
                self._worker_state = "starting"
                self._start_worker()
            self._render_page()
            return
        if self._worker_state != "running" or self._capture_pending or self._burst_active:
            return
        self._request_single_capture()
        self._render_page()

    def _activate_capture_hotspot(self, hotspot_id: str) -> None:
        if hotspot_id == "capture_primary":
            self._on_capture_primary()
            return
        if hotspot_id.startswith("slot:"):
            try:
                index = int(hotspot_id.split(":", 1)[1])
            except ValueError:
                return
            self._toggle_slot_selection(index)
            return
        if hotspot_id == "retake_selected":
            self._arm_selected_replacement()
            return
        if hotspot_id == "cancel_replacement":
            self._cancel_replacement_target()
            return
        if hotspot_id == "clear_selection":
            self._clear_slot_selection()
            return
        if hotspot_id == "all_photos":
            self._open_photos_folder()
            return
        if hotspot_id.startswith("recent:"):
            try:
                index = int(hotspot_id.split(":", 1)[1])
            except ValueError:
                return
            if 0 <= index < len(self._m3_recent_paths):
                self._open_m3_photo_viewer(self._m3_recent_paths[index])
            return
        if hotspot_id == "collage":
            self._open_m3_collage()
            return
        if hotspot_id.startswith("countdown:"):
            try:
                seconds = int(hotspot_id.split(":", 1)[1])
            except ValueError:
                return
            self._select_countdown(seconds)
            self._render_page()
            return
        if hotspot_id == "gesture_toggle":
            self._toggle_gesture()
            self._render_page()
            return
        if hotspot_id == "person_toggle":
            current = self._settings_snapshot().glasses_mode
            self._change_person_mode("multi" if current == "single" else "single")
            self._render_page()
            return
        if hotspot_id.startswith("deck_tab:"):
            if self._composition_change_locked():
                return
            tab = hotspot_id.split(":", 1)[1]
            if tab in {"background", "effects", "person"}:
                self._deck_tab = tab
                self._sync_deck_scroll_to_selection()
                self._render_page()
            return
        if hotspot_id in {"deck_prev", "deck_next"}:
            if self._composition_change_locked() or self._deck_tab == "person":
                return
            delta = -1 if hotspot_id == "deck_prev" else 1
            current = self._deck_scroll.get(self._deck_tab, 0)
            visible = 6
            total_items = 2 + len(BACKGROUNDS) if self._deck_tab == "background" else len(ACCESSORIES)
            max_scroll = max(0, total_items - visible)
            self._deck_scroll[self._deck_tab] = max(0, min(current + delta, max_scroll))
            self._render_page()
            return
        if hotspot_id.startswith("mode:"):
            mode = hotspot_id.split(":", 1)[1]
            if mode in {"original", "blur"}:
                self._change_background_mode(mode)
            self._sync_deck_scroll_to_selection()
            self._render_page()
            return
        if hotspot_id.startswith("bg:"):
            background_id = hotspot_id.split(":", 1)[1]
            if background_id in {option.id for option in BACKGROUNDS}:
                self._select_background(background_id)
            self._sync_deck_scroll_to_selection()
            self._render_page()
            return
        if hotspot_id.startswith("acc:"):
            accessory_id = hotspot_id.split(":", 1)[1]
            if accessory_id in {option.id for option in ACCESSORIES}:
                self._select_accessory(accessory_id)
            self._sync_deck_scroll_to_selection()
            self._render_page()
            return
        if hotspot_id.startswith("person:"):
            mode = hotspot_id.split(":", 1)[1]
            if mode in {"single", "multi"}:
                self._change_person_mode(mode)
            self._render_page()

    def _sync_deck_scroll_to_selection(self) -> None:
        settings = self._settings_snapshot()
        if self._deck_tab == "background":
            keys = ["mode:original", "mode:blur"] + [f"bg:{option.id}" for option in BACKGROUNDS]
            if settings.background_mode in {"original", "blur"}:
                selected = f"mode:{settings.background_mode}"
            else:
                selected = f"bg:{settings.background_id}"
        elif self._deck_tab == "effects":
            keys = [f"acc:{option.id}" for option in ACCESSORIES]
            active = active_accessory_ids(settings) if settings.glasses_enabled else ()
            selected = f"acc:{settings.accessory_id}" if settings.accessory_id in active else ""
        else:
            return
        if selected not in keys:
            return
        index = keys.index(selected)
        visible = 6
        current = int(self._deck_scroll.get(self._deck_tab, 0))
        if index < current:
            current = index
        elif index >= current + visible:
            current = index - visible + 1
        current = max(0, min(current, max(0, len(keys) - visible)))
        self._deck_scroll[self._deck_tab] = current

    def _open_m3_collage(self) -> None:
        if self._page not in {"capture", "result"} or self._dialog is not None:
            return
        if self._composition_change_locked() or self._burst_stopping:
            self._set_hint("请在拍摄和保存结束后进入拼贴。", timeout_ms=2200)
            return
        draft = CollageDraft(self._page)
        self._draft = draft
        self._sources = []
        if self._last_framed_path:
            self._sources.append(("当前成品", self._last_framed_path))
        recent = [p for p in (self._last_photo_path, *self._m3_recent_paths) if p]
        for i, path in enumerate(list(dict.fromkeys(recent))[:3]):
            self._sources.append((f"最近 {i + 1}", path))
        self._show_saved = False
        if self._last_framed_path and self._result_image is not None:
            draft.replace(self._last_framed_path, self._result_image)
            draft.dirty = False
        self._set_page("collage")
        if self._page == "collage" and self._sources and not any(draft.images):
            self._load_m3_photo(self._sources[0][1], initial=True)

    def _leave_collage(self) -> None:
        if not self._draft or self._busy:
            return
        target = self._draft.return_page
        self._draft = None
        self._sources = []
        self._show_saved = False
        self._set_page(target)

    def _collage_back(self) -> None:
        if self._show_saved:
            self._show_saved = False
            self._render_page()
        elif self._draft and self._draft.dirty:
            self._show_dialog(
                m3_ui.Dialog("放弃本次编辑？", "返回后不会保留未保存的拼贴，原照片不受影响。", "放弃并返回"),
                self._leave_collage,
            )
        else:
            self._leave_collage()

    def _run_collage_job(
        self, label: str, failure: str, work: Callable[[], Any], finish: Callable[[Any], None],
    ) -> None:
        """Freeze the draft and poll from Tk. Workers never call the Tk interpreter."""
        if self._busy:
            return
        self._busy = label
        self._pressed_id = self._hover_id = None
        self._render_page()
        if self._draft is None:
            self._busy = None
            return
        future = self._collage_executor.submit(work)

        def poll() -> None:
            self._collage_job = None
            if self._closing:
                return
            if not future.done():
                self._collage_job = self.root.after(30, poll)
                return
            self._busy = None
            try:
                result = future.result()
            except Exception as exc:
                self._show_action_error(failure, f"当前拼贴已保留，可重新尝试。\n{exc}")
                return
            finish(result)
            self._render_page()

        self._collage_job = self.root.after(30, poll)

    def _load_m3_photo(self, path: Path, *, initial: bool = False) -> None:
        draft = self._draft
        if not draft:
            return

        def assign(image: Image.Image) -> None:
            draft.replace(path, image)
            draft.dirty = not initial

        if path == self._last_framed_path and self._result_image is not None:
            assign(self._result_image)
            self._render_page()
        else:
            self._run_collage_job("正在读取照片…", "无法读取照片", lambda: load_photo(path), assign)

    def _save_m3_collage(self) -> None:
        draft = self._draft
        if not draft or self._busy:
            return
        if None in draft.photos:
            self._show_action_error("还有空格", "请选中空格，再从最近照片或本地图片中选图。")
            return
        if draft.saved:
            self._show_saved = True
            self._render_page()
            return
        template, photos, views = draft.template, draft.photos, tuple(draft.views)
        store = self._collage_store

        def saved(result: tuple[Path, Image.Image]) -> None:
            draft.saved = result
            draft.dirty = False
            self._show_saved = True

        self._run_collage_job(
            "正在保存拼贴…", "拼贴保存失败",
            lambda: save_collage(store, template, photos, views), saved,
        )

    def _clear_collage(self) -> None:
        if self._draft:
            self._draft.clear()
            self._render_page()

    def _activate_collage(self, key: str) -> None:
        draft = self._draft
        if draft is None or self._busy:
            return
        if self._show_saved:
            if key == "collage_done":
                self._leave_collage()
            elif key == "collage_edit":
                self._collage_back()
            elif key == "collage_folder":
                self._open_framed_folder()
            return
        if key.startswith("template:"):
            draft.switch(get_collage_template(key.split(":")[1]))
        elif key.startswith("collage_slot:"):
            draft.selected = int(key.split(":")[1])
        elif key.startswith("source:"):
            self._load_m3_photo(self._sources[int(key.split(":")[1])][1])
            return
        elif key == "collage_local":
            try:
                path = filedialog.askopenfilename(
                    parent=self.root, title="选择拼贴照片",
                    filetypes=(("图片文件", "*.png *.jpg *.jpeg *.bmp *.webp"), ("所有文件", "*.*")),
                )
            except tk.TclError as exc:
                self._show_action_error("无法选择照片", str(exc))
                return
            if path:
                self._load_m3_photo(Path(path))
                return
        elif key == "collage_delete" and draft.images[draft.selected] is not None:
            draft.replace(None, None)
        elif key == "collage_clear" and any(draft.images):
            self._show_dialog(
                m3_ui.Dialog("清空拼贴？", "所有模板的照片和取景都会清空，原文件会保留。", "确认清空"),
                self._clear_collage,
            )
            return
        elif key == "collage_reset":
            draft.adjust(CollageView())
        elif key == "collage_save":
            self._save_m3_collage()
            return
        self._render_page()

    def _drag_collage(self, x: int, y: int) -> None:
        draft = self._draft
        if not draft or not self._pressed_id:
            return
        if self._pressed_id == "collage_zoom":
            left, _, right, _ = m3_ui.ZOOM_TRACK
            zoom = MIN_ZOOM + (MAX_ZOOM - MIN_ZOOM) * (x - left) / (right - left)
            draft.adjust(replace(draft.view, zoom=zoom))
        elif self._pressed_id.startswith("collage_slot:"):
            x0, y0, view = self._drag_origin
            _, _, scale = m3_ui.collage_layout(draft.template)
            draft.adjust(CollageView(view.zoom, view.pan_x + (x - x0) / scale, view.pan_y + (y - y0) / scale))
        self._schedule_m3_refresh()


    def _open_framed_folder(self) -> None:
        try:
            directory = self._framed_store.ensure_directory()
            if os.name == "nt":
                os.startfile(str(directory))
            else:
                import webbrowser

                webbrowser.open(directory.resolve().as_uri())
        except Exception as exc:
            self._show_action_error("无法打开成品文件夹", str(exc))

    # ------------------------------------------------------------------
    # Mouse wheel, keyboard and photo viewer

    def _on_mouse_wheel(self, event: tk.Event) -> str:
        if self._closing or self._dialog is not None:
            return "break"
        delta = int(getattr(event, "delta", 0) or 0)
        if delta == 0:
            return "break"
        direction = -1 if delta > 0 else 1
        if self._page == "collage" and self._draft and not self._show_saved and not self._busy:
            x, y = self._m3_window_point(getattr(event, "x", 0), getattr(event, "y", 0))
            hit = self._hit_test(x, y)
            previous = self._draft.selected
            if hit and hit.id.startswith("collage_slot:"):
                self._draft.selected = int(hit.id.split(":")[1])
            view = self._draft.view
            self._draft.adjust(replace(view, zoom=view.zoom - direction * ZOOM_STEP))
            if previous != self._draft.selected:
                self._render_page()
            else:
                self._schedule_m3_refresh()
        elif self._page == "frame_type":
            step = 144
            self._type_scroll = max(0, min(self._type_scroll + direction * step, m3_ui.max_type_scroll(len(FRAME_TYPES))))
            self._render_page()
        elif self._page == "frame_style":
            styles = styles_for_type(self._selected_type_id)
            step = 157
            self._style_scroll = max(0, min(self._style_scroll + direction * step, m3_ui.max_style_scroll(len(styles))))
            self._render_page()
        elif self._page == "capture":
            _, y = self._m3_window_point(
                0,
                int(getattr(event, "y", 0) or 0),
            )
            if 744 <= y <= 878 and self._deck_tab in {"background", "effects"} and not self._composition_change_locked():
                total_items = 2 + len(BACKGROUNDS) if self._deck_tab == "background" else len(ACCESSORIES)
                max_scroll = max(0, total_items - 6)
                current = int(self._deck_scroll.get(self._deck_tab, 0))
                self._deck_scroll[self._deck_tab] = max(0, min(current + direction, max_scroll))
                self._render_page()
        return "break"

    def _m3_bind_shortcuts(self) -> None:
        self.root.bind("<KeyPress>", self._on_key_press)
        self.root.bind("<KeyRelease-space>", self._on_key_release_space)
        self.root.focus_set()

    def _on_key_release_space(self, event: tk.Event) -> str:
        if self._closing or self._dialog is not None or self._page != "capture":
            return "break"
        if self._shortcut_blocked() or self._capture_hold_source != "space":
            return "break"
        if self._burst_active:
            self._stop_burst()
        else:
            self._cancel_job("_burst_hold_job")
            self._capture_hold_source = None
            self._request_single_capture()
        self._render_page()
        return "break"

    def _on_key_press(self, event: tk.Event) -> str:
        if self._closing or self._busy:
            return "break"
        key = str(getattr(event, "keysym", "")).lower()
        page = self._page
        if self._dialog is not None:
            if key in {"escape", "backspace"} or (key == "return" and not self._dialog.confirm):
                self._dismiss_dialog(confirm=False)
            return "break"
        if key == "f1":
            if page in {"home", "guide"}:
                return "break"
            if page == "capture" and self._composition_change_locked():
                self._set_hint("拍摄进行中，完成或取消当前拍摄后再查看说明。", timeout_ms=2400)
                return "break"
            self._open_guide(return_page=page, ack_page=page)
            return "break"
        if page == "home":
            if key in {"return", "space"}:
                self._open_guide(return_page="home", ack_page="frame_type")
                return "break"
        elif page == "guide":
            if key in {"escape", "backspace"}:
                self._leave_guide(to_ack=False)
                return "break"
            if key in {"return", "space"}:
                self._leave_guide(to_ack=True)
                return "break"
        elif page == "frame_type":
            if key in {"escape", "backspace"}:
                self._handle_back()
                return "break"
            if key == "return":
                self._activate_hotspot("select")
                return "break"
            if key in {"left", "right"}:
                self._move_type_selection(-1 if key == "left" else 1)
                return "break"
        elif page == "frame_style":
            if key in {"escape", "backspace"}:
                self._handle_back()
                return "break"
            if key == "return":
                self._activate_hotspot("enter")
                return "break"
            if key in {"left", "right"}:
                self._move_style_selection(-1 if key == "left" else 1)
                return "break"
        elif page == "collage":
            if key in {"escape", "backspace"}:
                self._collage_back()
            elif key == "delete":
                self._activate_collage("collage_delete")
            return "break"
        elif page == "result":
            if key in {"escape", "backspace"}:
                self._handle_back()
                return "break"
            if key == "return":
                self._open_m3_collage()
                return "break"
        elif page == "capture":
            return self._on_capture_key(key)
        return "break" if key in {"left", "right", "return", "space", "escape"} else ""

    def _on_capture_key(self, key: str) -> str:
        total = self._slot_count()
        complete = total > 0 and self._filled_count() >= total
        is_replacing = self._replacement_target is not None
        capture_ready = (
            self._worker_state == "running"
            and self._countdown_remaining is None
            and not self._capture_pending
            and not self._burst_active
        )
        if key == "space":
            if self._shortcut_blocked():
                return "break"
            if self._countdown_remaining is not None:
                self._cancel_countdown()
            elif is_replacing:
                if capture_ready:
                    self._request_single_capture()
            elif not complete and self._worker_state == "running":
                self._begin_capture_hold("space")
            self._render_page()
            return "break"
        if key in {"escape", "backspace"}:
            if self._shortcut_blocked():
                return "break"
            if self._countdown_remaining is not None:
                self._cancel_countdown()
                self._render_page()
            elif self._burst_active:
                self._stop_burst()
                self._render_page()
            elif self._m3_viewer_window is not None and self._m3_viewer_window.winfo_exists():
                self._close_m3_photo_viewer()
            elif is_replacing:
                self._cancel_replacement_target()
            elif self._selected_slot is not None:
                self._clear_slot_selection()
            else:
                self._leave_capture_back()
            return "break"
        if key == "return":
            if is_replacing:
                if capture_ready:
                    self._request_single_capture()
                    self._render_page()
            elif complete:
                self._show_result()
            elif capture_ready:
                self._request_single_capture()
                self._render_page()
            return "break"
        if key == "b":
            self._cycle_background_mode()
            self._sync_deck_scroll_to_selection()
            self._render_page()
            return "break"
        if key == "g":
            self._toggle_glasses()
            self._render_page()
            return "break"
        if key == "m":
            current = self._settings_snapshot().glasses_mode
            self._change_person_mode("multi" if current == "single" else "single")
            self._render_page()
            return "break"
        if key == "h":
            self._toggle_gesture()
            self._render_page()
            return "break"
        return ""

    def _move_type_selection(self, direction: int) -> None:
        ids = [item.id for item in FRAME_TYPES]
        if self._selected_type_id not in ids:
            index = 0
        else:
            index = (ids.index(self._selected_type_id) + direction) % len(ids)
        self._select_type(ids[index], ensure_visible=True)

    def _move_style_selection(self, direction: int) -> None:
        styles = styles_for_type(self._selected_type_id)
        ids = [style.id for style in styles]
        if self._selected_style_id not in ids:
            index = 0
        else:
            index = (ids.index(self._selected_style_id) + direction) % len(ids)
        self._select_style(ids[index], ensure_visible=True)

    def _open_m3_photo_viewer(self, path: Path) -> None:
        if self._closing:
            return
        self._close_m3_photo_viewer()
        try:
            with Image.open(path) as source:
                image = source.convert("RGB")
                image.thumbnail(
                    (
                        max(320, int(round(920 * self._m3_window_scale))),
                        max(240, int(round(650 * self._m3_window_scale))),
                    ),
                    Image.Resampling.LANCZOS,
                )
        except (OSError, ValueError) as exc:
            self._show_action_error("无法打开照片", str(exc))
            return
        try:
            window = tk.Toplevel(self.root)
        except tk.TclError:
            return
        window.title(f"照片预览 - {path.name}")
        window.configure(bg="#FFF3F1")
        window.resizable(False, False)
        window.transient(self.root)
        window.protocol("WM_DELETE_WINDOW", self._close_m3_photo_viewer)
        self._m3_viewer_window = window
        self._m3_viewer_photo = ImageTk.PhotoImage(image)
        pad_x = max(24, int(round(24 * self._m3_scale_x)))
        title_y = max(26, int(round(26 * self._m3_scale_y)))
        image_y = max(54, int(round(54 * self._m3_scale_y)))
        bottom_pad = max(28, int(round(28 * self._m3_scale_y)))
        title_size = max(12, int(round(12 * self._m3_window_scale)))
        canvas = tk.Canvas(
            window,
            width=image.width + pad_x * 2,
            height=image.height + image_y + bottom_pad,
            bg="#FFF3F1",
            highlightthickness=0,
        )
        canvas.pack(fill=tk.BOTH, expand=True)
        canvas.create_text(
            pad_x,
            title_y,
            anchor="w",
            text=path.name,
            fill="#743449",
            font=("Microsoft YaHei UI", title_size, "bold"),
        )
        canvas.create_image(pad_x, image_y, anchor="nw", image=self._m3_viewer_photo)
        window.bind("<Escape>", lambda _event: self._close_m3_photo_viewer())
        window.bind("<Button-1>", lambda _event: self._close_m3_photo_viewer())
        window.update_idletasks()
        try:
            root_width = self.root.winfo_width() or self._m3_window_width
            root_height = self.root.winfo_height() or self._m3_window_height
            x = max(0, self.root.winfo_rootx() + (root_width - window.winfo_width()) // 2)
            y = max(0, self.root.winfo_rooty() + (root_height - window.winfo_height()) // 2)
            window.geometry(f"+{x}+{y}")
        except tk.TclError:
            pass

    def _close_m3_photo_viewer(self) -> None:
        window = self._m3_viewer_window
        self._m3_viewer_window = None
        self._m3_viewer_photo = None
        if window is not None:
            try:
                if window.winfo_exists():
                    window.destroy()
            except tk.TclError:
                pass

    def _on_window_close(self) -> None:
        self._collage_executor.shutdown(wait=False, cancel_futures=True)
        self._draft = None
        self._close_m3_photo_viewer()
        super()._on_window_close()


def m3_ui_work_area(root: tk.Misc) -> tuple[int, int, int, int]:
    from studio.m1_app import get_screen_work_area

    return get_screen_work_area(root)

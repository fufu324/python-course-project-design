from __future__ import annotations

import ctypes
from ctypes import wintypes
import os
import queue
import sys
import threading
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import tkinter as tk
import numpy as np
from PIL import Image, ImageOps, ImageTk
from tkinter import filedialog, messagebox

from studio.image_io import read_image
from studio.app_metadata import HEADER_SUBTITLE, WINDOW_TITLE
from studio.camera import CameraError, CameraReader
from studio.collage import (
    COLLAGE_TEMPLATES,
    COLLAGE_OUTPUT_SCALE,
    MAX_COLLAGE_SLOTS,
    MAX_ZOOM,
    MIN_ZOOM,
    ZOOM_STEP,
    CollageSaveError,
    CollageStore,
    CollageTemplate,
    CollageView,
    clamp_opening_view,
    collage_slot_at_point,
    get_collage_template,
    render_collage_slots,
)
from studio.catalog import (
    ACCESSORIES,
    ACCESSORY_CATEGORIES,
    ACCESSORY_CATEGORY_LABELS,
    BACKGROUNDS,
    AccessoryOption,
    accessories_for_category,
    get_accessory,
    get_background,
)
from studio.m1_renderer import StudioRenderer, capture_size_for_frame
from studio.gestures import (
    GESTURE_LABELS,
    GESTURE_OPEN_PALM,
    GESTURE_VICTORY,
    GestureController,
    GestureFeedback,
)
from studio.m2_report import M2UsageTracker, write_m2_report
from studio.paths import (
    COLLAGES_DIR,
    FACE_MODEL_PATH,
    HAND_MODEL_PATH,
    M2_REPORT_PATH,
    PHOTOS_DIR,
    SEGMENTER_MODEL_PATH,
    SETTINGS_PATH,
    SHUTTER_SOUND_PATH,
)
from studio.performance import PerformanceTracker
from studio.photos import PhotoSaveError, PhotoStore
from studio.preview_buffer import PreviewMailbox
from studio.rendering import AccessoryOverlayBank, BackgroundCompositor, resize_cover
from studio.settings import (
    AppSettings,
    COUNTDOWN_OPTIONS,
    SettingsStore,
    UI_SCALES,
    active_accessory_ids,
    selected_accessory_ids,
    normalize_settings,
)
from studio.sound import ShutterSoundPlayer
from studio.vision import VisionProcessor

WORK_WIDTH = 960
WORK_HEIGHT = 540
CAMERA_REQUEST_WIDTH = 1280
CAMERA_REQUEST_HEIGHT = 720
PREVIEW_WIDTH = 800
PREVIEW_HEIGHT = 450
TARGET_FPS = 15.0
FLASH_ALPHAS = (0.95, 0.88, 0.68, 0.46, 0.26, 0.10)
FLASH_STEP_MS = 24
BURST_HOLD_MS = 350
BURST_INTERVAL_MS = 120
COUNTDOWN_TICK_MS = 1000
CAPTURE_READY_TEXT = "拍照保存  Space"
PREVIEW_MAX_WIDTH = 1280
RECENT_PHOTO_LIMIT = 3
RECENT_THUMB_SIZE = (68, 38)
BACKGROUND_MODE_CYCLE = ("replace", "blur", "original")
RAIL_WIDTH = 430
BACKGROUNDS_PER_PAGE = 3
RAIL_GAP = 24
WINDOW_MARGIN = 24
STATUS_STRIP_HEIGHT = 58
ACTION_BAR_HEIGHT = 70
HINT_BAR_HEIGHT = 50
HEADER_HEIGHT = 66
HELP_WIDTH = 700
HELP_SCREEN_MARGIN = 12
HELP_WINDOW_CHROME = 40
COLLAGE_WINDOW_WIDTH = 1080
COLLAGE_WINDOW_HEIGHT = 760
COLLAGE_WINDOW_CHROME = 44
COLLAGE_PANEL_WIDTH = 286
COLLAGE_ZOOM_RESOLUTION = 5
FONT_PIXEL_FACTOR = 1.55
WINDOW_GEOMETRY = "1280x700"
WINDOW_MIN_SIZE = (1040, 620)
DEFAULT_HINT = "短按拍照 · 长按连拍 · B 背景 · G 特效 · M 人物 · H 手势"
MODEL_LOAD_HINT = "正在加载 MediaPipe 模型…"
CAMERA_LOAD_HINT = "正在连接摄像头…"
ASSET_LOAD_HINT = "正在准备背景与 AR 特效素材…"
READY_HINT = "准备就绪，点击“拍照保存”或按空格键拍摄；长按可连续拍照。"

BG_COLOR = "#EEF2EF"
PANEL_COLOR = "#FFFFFF"
PREVIEW_BG = "#111917"
INK_COLOR = "#1F2A27"
MUTED_COLOR = "#66736E"
PRIMARY_COLOR = "#256F66"
PRIMARY_ACTIVE = "#1C5A53"
ACCENT_COLOR = "#D25A43"
ACCENT_ACTIVE = "#B74734"
AMBER_COLOR = "#AA711F"
LINE_COLOR = "#D8E0DC"
CARD_BG = "#F5F7F5"
CARD_DISABLED_BG = "#F0F2F0"
SOFT_PANEL = "#E8EFEA"
FONT_FAMILY = "Microsoft YaHei UI"
_FONT_SCALE = 1.0


def _font(
    size: int,
    weight: str = "normal",
    family: str = FONT_FAMILY,
) -> tuple[str, int, str]:
    pixels = max(10, int(round(size * FONT_PIXEL_FACTOR * _FONT_SCALE)))
    return (family, -pixels, weight)


def get_screen_work_area(root: tk.Misc) -> tuple[int, int, int, int]:
    """Return the usable desktop rectangle, excluding the Windows taskbar."""
    if os.name == "nt":
        try:
            rect = wintypes.RECT()
            if ctypes.windll.user32.SystemParametersInfoW(
                0x0030, 0, ctypes.byref(rect), 0
            ):
                if rect.right > rect.left and rect.bottom > rect.top:
                    return rect.left, rect.top, rect.right, rect.bottom
        except Exception:
            pass
    return 0, 0, int(root.winfo_screenwidth()), int(root.winfo_screenheight())


def describe_failure(error: BaseException) -> str:
    """Turn technical startup/runtime failures into concise Chinese guidance."""
    text = str(error).strip()
    lowered = text.lower()
    if isinstance(error, FileNotFoundError):
        if "background" in lowered or "backgrounds" in lowered:
            return "背景素材缺失或无法读取，请检查 assets/backgrounds 目录。"
        if "accessor" in lowered or "glasses" in lowered or "accessories" in lowered:
            return "AR 素材（眼镜素材、帽子贴纸等）缺失或无法读取，请检查 assets/accessories 目录。"
        if "model" in lowered or ".task" in lowered or ".tflite" in lowered:
            return "MediaPipe 模型文件缺失，请检查 assets/models 目录后重试。"
        return "所需文件缺失，请检查项目文件是否完整。"
    if isinstance(error, CameraError):
        return text or "摄像头无法打开，请检查权限和占用情况。"
    if isinstance(error, PermissionError):
        return "没有访问摄像头或文件目录的权限，请在系统设置中允许后重试。"
    if isinstance(error, PhotoSaveError):
        return text or "照片保存失败，请检查磁盘空间和目录权限。"
    if text:
        return text
    return f"发生未预期错误（{type(error).__name__}）。"


def close_vision_quietly(vision: VisionProcessor) -> None:
    """Best-effort release; MediaPipe native close can hang on offline threads."""
    try:
        vision.close()
    except Exception:
        pass




class M1Application:
    _COMPOSITION_LOCK_HINT = (
        "拍摄中已锁定背景、AR 与人物模式，取消或结束后再调整。"
    )

    def __init__(self) -> None:
        global _FONT_SCALE
        self._settings_lock = threading.Lock()
        self._settings_store = SettingsStore(SETTINGS_PATH)
        load_result = self._settings_store.load()
        self._settings = load_result.settings
        self._ui_scale = self._settings.ui_scale
        _FONT_SCALE = self._ui_scale
        self._startup_warning = load_result.warning
        self._photo_store = PhotoStore(PHOTOS_DIR)
        self._photo_count = self._photo_store.existing_count()
        self._m2_tracker = M2UsageTracker(initial_photo_count=self._photo_count)
        self._m2_tracker.record_settings(self._settings)
        self._last_photo_path: Path | None = None
        self._accessory_category = get_accessory(self._settings.accessory_id).category
        self._recent_photo_paths: list[Path] = []
        self._recent_photo_thumbnails: list[ImageTk.PhotoImage] = []
        self._recent_photo_buttons: list[tk.Label] = []
        self._photo_preview_window: tk.Toplevel | None = None
        self._photo_preview_photo: ImageTk.PhotoImage | None = None
        self._photo_preview_path: Path | None = None
        self._collage_store = CollageStore(COLLAGES_DIR)
        self._collage_window: tk.Toplevel | None = None
        self._collage_source_path: Path | None = None
        self._collage_source_image: Image.Image | None = None
        self._collage_template_id: str = COLLAGE_TEMPLATES[0].id
        self._collage_slot_paths: list[Path | None] = [None] * MAX_COLLAGE_SLOTS
        self._collage_slot_images: list[Image.Image | None] = [None] * MAX_COLLAGE_SLOTS
        self._collage_image_cache: dict[Path, Image.Image] = {}
        self._collage_selected_slot: int = 0
        self._collage_views: dict[str, list[CollageView]] = {}
        self._collage_preview_photo: ImageTk.PhotoImage | None = None
        self._collage_preview_canvas: tk.Canvas | None = None
        self._collage_preview_item: int | None = None
        self._collage_display_scale: float = 1.0
        self._collage_display_size: tuple[int, int] = (1, 1)
        self._collage_preview_area_size: tuple[int, int] = (1, 1)
        self._collage_template_cards: dict[str, dict[str, Any]] = {}
        self._collage_template_thumbnails: list[ImageTk.PhotoImage] = []
        self._collage_photo_choice_thumbnails: list[ImageTk.PhotoImage] = []
        self._collage_photo_choices: list[Path] = []
        self._collage_photo_choice_entries: dict[Path, dict[str, Any]] = {}
        self._collage_slot_var: tk.StringVar | None = None
        self._collage_panel_canvas: tk.Canvas | None = None
        self._collage_panel_scrollbar: tk.Scrollbar | None = None
        self._collage_panel_inner: tk.Frame | None = None
        self._collage_panel_window_id: int | None = None
        self._collage_local_photo_button: tk.Button | None = None
        self._collage_zoom_var: tk.DoubleVar | None = None
        self._collage_zoom_percent_var: tk.StringVar | None = None
        self._collage_zoom_scale: tk.Scale | None = None
        self._collage_zoom_in_button: tk.Button | None = None
        self._collage_zoom_out_button: tk.Button | None = None
        self._collage_status_var: tk.StringVar | None = None
        self._collage_save_button: tk.Button | None = None
        self._collage_open_folder_button: tk.Button | None = None
        self._collage_drag_start: tuple[int, int] | None = None
        self._collage_drag_origin: tuple[float, float] = (0.0, 0.0)
        self._collage_syncing_zoom = False
        self._last_collage_path: Path | None = None
        self._config_error_shown = False
        self._shutter_sound = ShutterSoundPlayer(SHUTTER_SOUND_PATH)

        self._events: queue.Queue[dict[str, Any]] = queue.Queue()
        self._mailbox = PreviewMailbox()
        self._stop_event = threading.Event()
        self._capture_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._worker_generation = 0
        self._worker_active = False
        self._worker_state = "idle"
        self._capture_pending = False
        self._capture_hold_source: str | None = None
        self._burst_active = False
        self._burst_stopping = False
        self._burst_count = 0
        self._burst_hold_job: str | None = None
        self._burst_next_job: str | None = None
        self._countdown_remaining: int | None = None
        self._countdown_job: str | None = None
        self._gesture_feedback_label: tk.Label | None = None
        self._gesture_feedback_hide_job: str | None = None
        self._suppress_capture_click = False
        self._closing = False
        self._close_after_worker = False
        self._close_deadline_job: str | None = None
        self._hint_job: str | None = None
        self._start_worker_job: str | None = None
        self._poll_events_job: str | None = None
        self._poll_preview_job: str | None = None
        self._layout_job: str | None = None
        self._layout_body_size: tuple[int, int] | None = None
        self._status_text = "准备启动"
        self._status_tone = "neutral"
        self._hint_text = MODEL_LOAD_HINT
        self._placeholder_text: str | None = None
        self._preview_size = (PREVIEW_WIDTH, PREVIEW_HEIGHT)
        self._last_preview_frame: np.ndarray | None = None

        self._photo: ImageTk.PhotoImage | None = None
        self._last_preview_image: Image.Image | None = None
        self._last_preview_photo: ImageTk.PhotoImage | None = None
        self._flash_active = False
        self._flash_base_image: Image.Image | None = None
        self._flash_white_image: Image.Image | None = None
        self._flash_index = 0
        self._flash_job: str | None = None
        self._thumbnails: list[ImageTk.PhotoImage] = []
        self._background_cards: dict[str, dict[str, Any]] = {}
        self._accessory_cards: dict[str, dict[str, Any]] = {}
        self._accessory_category_buttons: dict[str, tk.Button] = {}
        self._accessory_category_toggles: dict[str, tk.Button] = {}
        self._accessory_category_frames: dict[str, tk.Frame] = {}
        self._background_mode_buttons: dict[str, tk.Button] = {}
        self._person_mode_buttons: dict[str, tk.Button] = {}
        self._countdown_buttons: dict[int, tk.Button] = {}
        self._help_window: tk.Toplevel | None = None
        self._recent_strip: tk.Frame | None = None
        self._recent_photo_row: tk.Frame | None = None
        self._body: tk.Frame | None = None
        self._header: tk.Frame | None = None
        self._header_inner: tk.Frame | None = None
        self._workspace: tk.Frame | None = None
        self._preview_column: tk.Frame | None = None
        self._preview_shell: tk.Frame | None = None
        self._status_strip: tk.Frame | None = None
        self._action_bar: tk.Frame | None = None
        self._hint_label: tk.Label | None = None
        self._settings_rail: tk.Frame | None = None
        self._settings_canvas: tk.Canvas | None = None
        self._rail_scrollbar: tk.Scrollbar | None = None
        self._rail_inner: tk.Frame | None = None
        self._rail_window_id: int | None = None

        self.root = tk.Tk()
        self.root.title(WINDOW_TITLE)
        self.root.geometry(WINDOW_GEOMETRY)
        self.root.minsize(*WINDOW_MIN_SIZE)
        self.root.configure(bg=BG_COLOR)
        self.root.protocol("WM_DELETE_WINDOW", self._on_window_close)

        self._build_ui()
        self._refresh_controls()
        self._refresh_recent_photos()
        self._bind_shortcuts()
        self._start_worker_job = self.root.after(80, self._start_worker)
        self._poll_events_job = self.root.after(35, self._poll_events)
        self._poll_preview_job = self.root.after(30, self._poll_preview)
        self.root.after_idle(self._apply_window_layout)

    def _s(self, value: int) -> int:
        return max(1, int(round(value * self._ui_scale)))

    @classmethod
    def run(cls) -> None:
        if os.name == "nt":
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(1)
            except Exception:
                pass
        app = cls()
        app.root.mainloop()
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        os._exit(0)

    def _build_ui(self) -> None:
        self._build_header()
        self._body = tk.Frame(self.root, bg=BG_COLOR)
        self._body.pack(
            fill=tk.BOTH,
            expand=True,
            padx=self._s(WINDOW_MARGIN),
            pady=(self._s(4), self._s(14)),
        )
        self._body.bind("<Configure>", self._on_body_configure)
        self._workspace = tk.Frame(self._body, bg=BG_COLOR)
        self._workspace.pack(anchor="center", expand=True)
        self._build_settings_panel(self._workspace)
        self._build_preview_column(self._workspace)

    def _build_header(self) -> None:
        header = tk.Frame(self.root, bg=BG_COLOR, height=self._s(HEADER_HEIGHT))
        header.pack(fill=tk.X, pady=(self._s(10), 0))
        header.pack_propagate(False)
        self._header = header

        inner = tk.Frame(
            header,
            bg=BG_COLOR,
            width=self._s(PREVIEW_WIDTH + RAIL_GAP + RAIL_WIDTH),
            height=self._s(HEADER_HEIGHT),
        )
        inner.pack(anchor="center", fill=tk.Y)
        inner.pack_propagate(False)
        self._header_inner = inner

        brand = tk.Frame(inner, bg=BG_COLOR)
        brand.pack(side=tk.LEFT, fill=tk.Y)
        mark_size = self._s(38)
        mark = tk.Canvas(
            brand,
            width=mark_size,
            height=mark_size,
            bg=BG_COLOR,
            highlightthickness=0,
        )
        mark.create_oval(1, 1, mark_size - 1, mark_size - 1, fill=PRIMARY_COLOR, outline="")
        mark.create_text(
            mark_size // 2,
            mark_size // 2,
            text="镜",
            fill="#FFFFFF",
            font=_font(13, "bold"),
        )
        mark.pack(
            side=tk.LEFT,
            pady=max(0, (self._s(HEADER_HEIGHT) - mark_size) // 2),
            padx=(0, self._s(10)),
        )

        titles = tk.Frame(brand, bg=BG_COLOR)
        titles.pack(side=tk.LEFT)
        tk.Label(
            titles,
            text="镜界工作室",
            bg=BG_COLOR,
            fg=INK_COLOR,
            font=_font(18, "bold"),
        ).pack(anchor="w")
        tk.Label(
            titles,
            text=HEADER_SUBTITLE,
            bg=BG_COLOR,
            fg=MUTED_COLOR,
            font=_font(10),
        ).pack(anchor="w", pady=(1, 0))

        self.exit_button = tk.Button(
            inner,
            text="退出",
            command=self._on_window_close,
            bg=BG_COLOR,
            fg=MUTED_COLOR,
            activebackground="#E1E8E3",
            activeforeground=INK_COLOR,
            relief=tk.FLAT,
            bd=0,
            padx=self._s(12),
            pady=self._s(8),
            cursor="hand2",
            takefocus=0,
            font=_font(10, "bold"),
        )
        self.exit_button.pack(side=tk.RIGHT, pady=self._s(10))
        self.help_button = tk.Button(
            inner,
            text="操作说明  F1",
            command=self._show_help,
            bg="#FFFFFF",
            fg=INK_COLOR,
            activebackground="#E4EBE7",
            activeforeground=INK_COLOR,
            relief=tk.SOLID,
            bd=1,
            padx=self._s(12),
            pady=self._s(7),
            cursor="hand2",
            takefocus=0,
            font=_font(10, "bold"),
        )
        self.help_button.pack(side=tk.RIGHT, padx=(0, self._s(8)), pady=self._s(10))
        self.status_pill = tk.Label(
            inner,
            text="准备启动",
            bg="#E7ECE8",
            fg=PRIMARY_COLOR,
            font=_font(10, "bold"),
            padx=self._s(14),
            pady=self._s(7),
        )
        self.status_pill.pack(side=tk.RIGHT, padx=(0, self._s(12)), pady=self._s(10))

        zoom_group = tk.Frame(inner, bg=BG_COLOR)
        zoom_group.pack(side=tk.RIGHT, padx=(0, self._s(12)), pady=self._s(10))
        tk.Label(
            zoom_group,
            text="界面",
            bg=BG_COLOR,
            fg=MUTED_COLOR,
            font=_font(9, "bold"),
        ).pack(side=tk.LEFT, padx=(0, self._s(5)))
        zoom_button_style = {
            "bg": "#FFFFFF",
            "fg": INK_COLOR,
            "activebackground": "#E4EBE7",
            "activeforeground": INK_COLOR,
            "disabledforeground": "#A8B3AE",
            "relief": tk.SOLID,
            "bd": 1,
            "padx": self._s(8),
            "pady": self._s(5),
            "cursor": "hand2",
            "takefocus": 0,
            "font": _font(10, "bold"),
        }
        self.zoom_out_button = tk.Button(
            zoom_group,
            text="−",
            command=lambda: self._zoom_ui(-1),
            **zoom_button_style,
        )
        self.zoom_out_button.pack(side=tk.LEFT)
        self.zoom_percent_var = tk.StringVar(
            master=self.root,
            value=f"{round(self._ui_scale * 100)}%",
        )
        self.zoom_percent_button = tk.Button(
            zoom_group,
            textvariable=self.zoom_percent_var,
            command=self._reset_zoom,
            **zoom_button_style,
        )
        self.zoom_percent_button.pack(side=tk.LEFT, padx=self._s(4))
        self.zoom_in_button = tk.Button(
            zoom_group,
            text="+",
            command=lambda: self._zoom_ui(1),
            **zoom_button_style,
        )
        self.zoom_in_button.pack(side=tk.LEFT)

    def _build_preview_column(self, body: tk.Frame) -> None:
        column = tk.Frame(body, bg=BG_COLOR)
        column.pack(side=tk.LEFT, fill=tk.Y)
        self._preview_column = column

        preview_shell = tk.Frame(
            column,
            width=self._preview_size[0],
            height=self._preview_size[1],
            bg=PREVIEW_BG,
            highlightthickness=1,
            highlightbackground="#AEBDB6",
        )
        preview_shell.pack(anchor="n")
        preview_shell.pack_propagate(False)
        self._preview_shell = preview_shell
        self.preview_label = tk.Label(
            preview_shell,
            text=self._placeholder_text or "正在准备实时预览…",
            bg=PREVIEW_BG,
            fg="#D2DDD7",
            font=_font(14),
            justify="center",
        )
        self.preview_label.pack(fill=tk.BOTH, expand=True)

        self._countdown_overlay = tk.Label(
            preview_shell,
            text="",
            bg="#17211E",
            fg="#FFFFFF",
            font=_font(36, "bold"),
            padx=self._s(28),
            pady=self._s(14),
            highlightthickness=2,
            highlightbackground="#FFFFFF",
            bd=0,
        )
        self._gesture_feedback_label = tk.Label(
            preview_shell,
            text="",
            bg="#17211E",
            fg="#FFFFFF",
            font=_font(9, "bold"),
            padx=self._s(10),
            pady=self._s(6),
            highlightthickness=1,
            highlightbackground="#6E9188",
            bd=0,
        )
        self._build_recent_photo_strip(preview_shell)
        self.collage_entry_button = tk.Button(
            preview_shell,
            text="趣味拼贴",
            command=self._open_collage_window,
            bg="#F4F8F6",
            fg=INK_COLOR,
            activebackground="#DCE8E2",
            activeforeground=INK_COLOR,
            relief=tk.SOLID,
            bd=1,
            padx=self._s(12),
            pady=self._s(7),
            cursor="hand2",
            takefocus=0,
            font=_font(9, "bold"),
        )
        self.collage_entry_button.place(
            relx=1.0,
            rely=0.0,
            x=-self._s(10),
            y=self._s(10),
            anchor="ne",
        )

        status_strip = tk.Frame(column, bg=BG_COLOR, height=self._s(STATUS_STRIP_HEIGHT))
        status_strip.pack(fill=tk.X, pady=(self._s(5), 0))
        status_strip.pack_propagate(False)
        self._status_strip = status_strip
        self.face_var = tk.StringVar(value="人脸：等待识别")
        self.subject_var = tk.StringVar(value="人物：等待识别")
        self.mode_summary_var = tk.StringVar(value="")
        self.fps_var = tk.StringVar(value="实时性能：--")
        status_top = tk.Frame(status_strip, bg=BG_COLOR)
        status_top.pack(fill=tk.X)
        tk.Label(
            status_top,
            textvariable=self.face_var,
            bg=BG_COLOR,
            fg=MUTED_COLOR,
            font=_font(9, "bold"),
        ).pack(side=tk.LEFT)
        tk.Label(
            status_top,
            textvariable=self.subject_var,
            bg=BG_COLOR,
            fg=MUTED_COLOR,
            font=_font(9, "bold"),
        ).pack(side=tk.LEFT, padx=(self._s(16), 0))
        tk.Label(
            status_top,
            textvariable=self.fps_var,
            bg=BG_COLOR,
            fg=MUTED_COLOR,
            font=_font(9),
        ).pack(side=tk.RIGHT)
        tk.Label(
            status_strip,
            textvariable=self.mode_summary_var,
            bg=BG_COLOR,
            fg=PRIMARY_COLOR,
            font=_font(9),
            anchor="w",
        ).pack(fill=tk.X, pady=(self._s(1), 0))

        action_bar = tk.Frame(column, bg=BG_COLOR)
        action_bar.pack(fill=tk.X, pady=(self._s(6), 0))
        self._action_bar = action_bar

        button_row = tk.Frame(
            action_bar,
            bg=BG_COLOR,
            height=self._s(ACTION_BAR_HEIGHT),
        )
        button_row.pack(fill=tk.X)
        button_row.pack_propagate(False)
        self._action_button_row = button_row

        self.capture_button = tk.Button(
            button_row,
            text=CAPTURE_READY_TEXT,
            command=self._on_capture_click,
            bg=PRIMARY_COLOR,
            fg="#FFFFFF",
            activebackground=PRIMARY_ACTIVE,
            activeforeground="#FFFFFF",
            disabledforeground="#DCE6E2",
            relief=tk.FLAT,
            bd=0,
            padx=self._s(22),
            pady=self._s(11),
            cursor="hand2",
            takefocus=0,
            state=tk.DISABLED,
            font=_font(12, "bold"),
        )
        self.capture_button.pack(side=tk.LEFT, pady=self._s(3))
        self.capture_button.bind("<ButtonPress-1>", self._on_capture_button_press)
        self.capture_button.bind("<ButtonRelease-1>", self._on_capture_button_release)

        self.retry_button = tk.Button(
            button_row,
            text="重试",
            command=self._start_worker,
            bg=AMBER_COLOR,
            fg="#FFFFFF",
            activebackground="#8D5C17",
            activeforeground="#FFFFFF",
            relief=tk.FLAT,
            bd=0,
            padx=self._s(18),
            pady=self._s(11),
            cursor="hand2",
            takefocus=0,
            font=_font(11, "bold"),
        )

        self.open_folder_button = tk.Button(
            button_row,
            text="打开照片文件夹",
            command=self._open_photos_folder,
            bg="#FFFFFF",
            fg=INK_COLOR,
            activebackground="#E3EBE6",
            activeforeground=INK_COLOR,
            relief=tk.SOLID,
            bd=1,
            padx=self._s(14),
            pady=self._s(10),
            cursor="hand2",
            takefocus=0,
            font=_font(10, "bold"),
        )
        self.open_folder_button.pack(side=tk.RIGHT, pady=self._s(4))

        hint_bar = tk.Frame(
            action_bar,
            bg=BG_COLOR,
            height=self._s(HINT_BAR_HEIGHT),
        )
        hint_bar.pack(fill=tk.X)
        hint_bar.pack_propagate(False)
        self._hint_bar = hint_bar

        self.hint_var = tk.StringVar(value=MODEL_LOAD_HINT)
        self._hint_label = tk.Label(
            hint_bar,
            textvariable=self.hint_var,
            bg=BG_COLOR,
            fg=MUTED_COLOR,
            font=_font(9),
            anchor="w",
            justify="left",
            wraplength=300,
        )
        self._hint_label.pack(
            fill=tk.X,
            padx=self._s(2),
            pady=self._s(2),
        )

    def _build_recent_photo_strip(self, preview_shell: tk.Frame) -> None:
        strip = tk.Frame(
            preview_shell,
            bg="#17231F",
            highlightthickness=1,
            highlightbackground="#3A4B45",
        )
        strip.place(
            relx=0.0,
            rely=1.0,
            x=self._s(10),
            y=-self._s(10),
            anchor="sw",
        )
        self._recent_strip = strip
        tk.Label(
            strip,
            text="最近照片",
            bg="#17231F",
            fg="#DCE7E2",
            font=_font(8, "bold"),
        ).pack(side=tk.LEFT, padx=(self._s(8), self._s(6)), pady=self._s(7))
        row = tk.Frame(strip, bg="#17231F")
        row.pack(side=tk.LEFT, padx=(0, self._s(7)), pady=self._s(5))
        self._recent_photo_row = row

    def _refresh_recent_photos(self) -> None:
        row = self._recent_photo_row
        if row is None:
            return
        for child in row.winfo_children():
            child.destroy()
        self._recent_photo_paths = []
        self._recent_photo_thumbnails.clear()
        self._recent_photo_buttons.clear()
        paths = self._photo_store.list_photos(limit=RECENT_PHOTO_LIMIT)
        size = (self._s(RECENT_THUMB_SIZE[0]), self._s(RECENT_THUMB_SIZE[1]))
        for path in paths:
            try:
                thumbnail = self._make_photo_thumbnail(path, size)
            except (OSError, ValueError):
                continue
            label = tk.Label(
                row,
                image=thumbnail,
                bg="#17231F",
                bd=0,
                cursor="hand2",
            )
            label.pack(side=tk.LEFT, padx=(0, self._s(4)))
            label.bind("<Button-1>", lambda _event, value=path: self._show_photo_preview(value))
            self._recent_photo_paths.append(path)
            self._recent_photo_buttons.append(label)
        if self._recent_photo_buttons:
            return
        tk.Label(
            row,
            text="暂无照片，拍照后会显示在这里",
            bg="#17231F",
            fg="#AFC0B9",
            font=_font(8),
        ).pack(side=tk.LEFT)

    def _build_settings_panel(self, body: tk.Frame) -> None:
        rail = tk.Frame(
            body,
            width=self._s(RAIL_WIDTH),
            height=self._preview_size[1]
            + self._s(STATUS_STRIP_HEIGHT)
            + self._s(5)
            + self._s(6)
            + self._s(ACTION_BAR_HEIGHT)
            + self._s(HINT_BAR_HEIGHT),
            bg=PANEL_COLOR,
            highlightthickness=1,
            highlightbackground="#D2DCD6",
        )
        rail.pack(side=tk.RIGHT, anchor="n", padx=(self._s(RAIL_GAP), 0))
        rail.pack_propagate(False)
        self._settings_rail = rail

        canvas = tk.Canvas(rail, bg=PANEL_COLOR, highlightthickness=0, bd=0)
        scrollbar = tk.Scrollbar(
            rail,
            orient=tk.VERTICAL,
            command=canvas.yview,
            width=self._s(12),
        )
        canvas.configure(yscrollcommand=self._on_settings_scroll)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self._settings_canvas = canvas
        self._rail_scrollbar = scrollbar

        rail_inner = tk.Frame(canvas, bg=PANEL_COLOR)
        self._rail_inner = rail_inner
        self._rail_window_id = canvas.create_window(
            (0, 0),
            window=rail_inner,
            anchor="nw",
        )
        rail_inner.bind("<Configure>", self._on_rail_content_configure)
        canvas.bind("<Configure>", self._on_rail_canvas_configure)

        inner = tk.Frame(rail_inner, bg=PANEL_COLOR)
        inner.pack(
            fill=tk.BOTH,
            expand=True,
            padx=self._s(18),
            pady=self._s(4),
        )

        tk.Label(
            inner,
            text="拍摄设置",
            bg=PANEL_COLOR,
            fg=INK_COLOR,
            font=_font(13, "bold"),
        ).pack(anchor="w")
        tk.Label(
            inner,
            text="选择会立即应用到实时预览，并自动保存。",
            bg=PANEL_COLOR,
            fg=MUTED_COLOR,
            font=_font(9),
        ).pack(anchor="w", pady=(1, 4))

        self._build_background_section(inner)
        self._build_divider(inner)
        self._build_accessory_section(inner)
        self._build_divider(inner)
        self._build_person_section(inner)
        self._build_divider(inner)
        self._build_countdown_section(inner)
        self._build_help_strip(inner)

        self._bind_settings_wheel(rail)
        self.root.after_idle(self._update_rail_scrollbar)

    def _on_rail_canvas_configure(self, event: tk.Event) -> None:
        if self._settings_canvas is not None and self._rail_window_id is not None:
            self._settings_canvas.itemconfigure(self._rail_window_id, width=event.width)
            self.root.after_idle(self._update_rail_scrollbar)

    def _on_rail_content_configure(self, _event: tk.Event) -> None:
        self._update_rail_scrollbar()

    def _on_settings_scroll(self, first: str, last: str) -> None:
        scrollbar = self._rail_scrollbar
        if scrollbar is None:
            return
        scrollable = float(first) > 0.0001 or float(last) < 0.9999
        if scrollable:
            if not scrollbar.winfo_ismapped():
                scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        elif scrollbar.winfo_ismapped():
            scrollbar.pack_forget()

    def _update_rail_scrollbar(self) -> None:
        canvas = self._settings_canvas
        inner = self._rail_inner
        scrollbar = self._rail_scrollbar
        if canvas is None or inner is None or scrollbar is None:
            return
        try:
            content_height = max(1, inner.winfo_reqheight())
            view_height = canvas.winfo_height()
            canvas.configure(
                scrollregion=(0, 0, max(1, canvas.winfo_width()), content_height)
            )
            if view_height > 1 and content_height > view_height + 1:
                if not scrollbar.winfo_ismapped():
                    scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
            else:
                if scrollbar.winfo_ismapped():
                    scrollbar.pack_forget()
                canvas.yview_moveto(0.0)
        except tk.TclError:
            pass

    def _on_settings_mousewheel(self, event: tk.Event) -> str:
        canvas = self._settings_canvas
        scrollbar = self._rail_scrollbar
        if canvas is None or scrollbar is None or not scrollbar.winfo_ismapped():
            return "break"
        delta = int(getattr(event, "delta", 0))
        if delta:
            units = max(1, abs(delta) // 120)
            canvas.yview_scroll(-units if delta > 0 else units, "units")
        return "break"

    def _bind_settings_wheel(self, widget: tk.Widget) -> None:
        widget.bind("<MouseWheel>", self._on_settings_mousewheel, add="+")
        for child in widget.winfo_children():
            self._bind_settings_wheel(child)

    def _build_divider(self, parent: tk.Widget) -> None:
        tk.Frame(parent, height=1, bg=LINE_COLOR).pack(
            fill=tk.X,
            pady=self._s(1),
        )

    def _section_label(self, parent: tk.Widget, text: str) -> tk.Label:
        label = tk.Label(
            parent,
            text=text,
            bg=PANEL_COLOR,
            fg=INK_COLOR,
            font=_font(10, "bold"),
        )
        label.pack(anchor="w")
        return label

    def _build_background_section(self, parent: tk.Widget) -> None:
        heading = tk.Frame(parent, bg=PANEL_COLOR)
        heading.pack(fill=tk.X)
        tk.Label(
            heading, text="背景", bg=PANEL_COLOR, fg=INK_COLOR, font=_font(10, "bold"),
        ).pack(side=tk.LEFT)
        self._background_page_buttons: list[tk.Button] = []
        for start in range(0, len(BACKGROUNDS), BACKGROUNDS_PER_PAGE):
            end = min(start + BACKGROUNDS_PER_PAGE, len(BACKGROUNDS))
            page = start // BACKGROUNDS_PER_PAGE
            button = tk.Button(
                heading, text=f"{start + 1}–{end}", relief=tk.FLAT, bd=0,
                padx=self._s(8), pady=0, font=_font(8, "bold"), cursor="hand2",
                command=lambda index=page: self._show_background_page(index),
            )
            button.pack(side=tk.LEFT, padx=(self._s(8), 0))
            self._background_page_buttons.append(button)
        mode_row = tk.Frame(parent, bg=PANEL_COLOR)
        mode_row.pack(fill=tk.X, pady=(3, 4))
        for index, (mode, label) in enumerate(
            (
                ("original", "原始画面"),
                ("replace", "替换背景"),
                ("blur", "背景虚化"),
            )
        ):
            button = tk.Button(
                mode_row,
                text=label,
                command=lambda value=mode: self._change_background_mode(value),
                relief=tk.FLAT,
                bd=0,
                pady=self._s(7),
                cursor="hand2",
                takefocus=0,
                font=_font(10, "bold"),
            )
            button.pack(
                side=tk.LEFT,
                fill=tk.X,
                expand=True,
                padx=(0, self._s(6)) if index < 2 else 0,
            )
            self._background_mode_buttons[mode] = button

        cards = tk.Frame(parent, bg=PANEL_COLOR)
        cards.pack(fill=tk.X)
        for index, option in enumerate(BACKGROUNDS):
            column = index % BACKGROUNDS_PER_PAGE
            thumbnail = self._make_background_thumbnail(
                option.path,
                (self._s(102), self._s(55)),
            )
            card = tk.Frame(
                cards,
                bg=CARD_BG,
                highlightthickness=2,
                highlightbackground=LINE_COLOR,
                cursor="hand2",
            )
            card.grid(
                row=0,
                column=column,
                padx=(0, self._s(7)) if column < BACKGROUNDS_PER_PAGE - 1 else 0,
                sticky="nsew",
            )
            cards.grid_columnconfigure(column, weight=1, uniform="background-card")
            image_label = tk.Label(card, image=thumbnail, bg=CARD_BG, bd=0, cursor="hand2")
            image_label.pack(padx=self._s(2), pady=(self._s(2), 0))
            name_label = tk.Label(
                card,
                text=option.name,
                bg=CARD_BG,
                fg=INK_COLOR,
                font=_font(9, "bold"),
                cursor="hand2",
            )
            name_label.pack(pady=(0, self._s(2)))
            callback = lambda value=option.id: self._select_background(value)
            for widget in (card, image_label, name_label):
                widget.bind("<Button-1>", lambda _event, action=callback: action())
            self._background_cards[option.id] = {
                "card": card,
                "labels": (image_label, name_label),
                "name": name_label,
            }
        self._reveal_background(self._settings_snapshot().background_id)

    def _reveal_background(self, background_id: str) -> None:
        for index, option in enumerate(BACKGROUNDS):
            if option.id == background_id:
                self._show_background_page(index // BACKGROUNDS_PER_PAGE)
                break

    def _show_background_page(self, page: int) -> None:
        # grid_remove preserves the column, padding and bindings for each card.
        for index, option in enumerate(BACKGROUNDS):
            card = self._background_cards[option.id]["card"]
            if index // BACKGROUNDS_PER_PAGE == page:
                card.grid()
            else:
                card.grid_remove()
        for index, button in enumerate(self._background_page_buttons):
            button.configure(
                bg=PRIMARY_COLOR if index == page else CARD_BG,
                fg="#FFFFFF" if index == page else INK_COLOR,
            )

    def _build_accessory_section(self, parent: tk.Widget) -> None:
        heading = tk.Frame(parent, bg=PANEL_COLOR)
        heading.pack(fill=tk.X)
        tk.Label(
            heading,
            text="AR 特效",
            bg=PANEL_COLOR,
            fg=INK_COLOR,
            font=_font(10, "bold"),
        ).pack(side=tk.LEFT)
        self.glasses_enabled_var = tk.BooleanVar(value=self._settings.glasses_enabled)
        self.glasses_checkbox = tk.Checkbutton(
            heading,
            text="开启  G",
            variable=self.glasses_enabled_var,
            command=self._toggle_glasses,
            bg=PANEL_COLOR,
            fg=MUTED_COLOR,
            activebackground=PANEL_COLOR,
            activeforeground=INK_COLOR,
            selectcolor=PANEL_COLOR,
            bd=0,
            highlightthickness=0,
            cursor="hand2",
            takefocus=0,
            font=_font(9, "bold"),
        )
        self.glasses_checkbox.pack(side=tk.RIGHT)

        category_row = tk.Frame(parent, bg=PANEL_COLOR)
        category_row.pack(fill=tk.X, pady=(2, 2))
        for index, category in enumerate(ACCESSORY_CATEGORIES):
            label = ACCESSORY_CATEGORY_LABELS[category]
            count = len(accessories_for_category(category))
            slot = tk.Frame(category_row, bg=PANEL_COLOR)
            slot.pack(
                side=tk.LEFT,
                fill=tk.X,
                expand=True,
                padx=(
                    (0, self._s(4))
                    if index < len(ACCESSORY_CATEGORIES) - 1
                    else 0
                ),
            )
            button = tk.Button(
                slot,
                text=f"{label} {count}",
                command=lambda value=category: self._set_accessory_category(value),
                relief=tk.FLAT,
                bd=0,
                pady=self._s(4),
                cursor="hand2",
                takefocus=0,
                font=_font(8, "bold"),
            )
            button.pack(side=tk.LEFT, fill=tk.X, expand=True)
            toggle = tk.Button(
                slot,
                text="关",
                command=lambda value=category: self._toggle_accessory_category(value),
                relief=tk.FLAT,
                bd=0,
                width=2,
                padx=self._s(3),
                pady=self._s(4),
                cursor="hand2",
                takefocus=0,
                font=_font(8, "bold"),
            )
            toggle.pack(side=tk.LEFT, padx=(self._s(2), 0))
            self._accessory_category_buttons[category] = button
            self._accessory_category_toggles[category] = toggle

        # Leave room for the rail border, hidden scrollbar and card chrome.
        row_width = self._s(RAIL_WIDTH - 2 * 18 - 22)
        for category in ACCESSORY_CATEGORIES:
            options = accessories_for_category(category)
            cards = tk.Frame(parent, bg=PANEL_COLOR)
            self._accessory_category_frames[category] = cards
            count = max(1, len(options))
            gap = self._s(4)
            card_chrome = self._s(8)
            thumbnail_width = max(
                self._s(54),
                min(
                    self._s(88),
                    (row_width - gap * (count - 1)) // count - card_chrome,
                ),
            )
            thumbnail_height = max(self._s(28), int(round(thumbnail_width * 0.46)))
            for column, option in enumerate(options):
                thumbnail = self._make_accessory_thumbnail(
                    option,
                    (thumbnail_width, thumbnail_height),
                )
                card = tk.Frame(
                    cards,
                    bg=CARD_BG,
                    highlightthickness=2,
                    highlightbackground=LINE_COLOR,
                    cursor="hand2",
                )
                card.grid(
                    row=0,
                    column=column,
                    padx=(0, gap) if column < len(options) - 1 else 0,
                    sticky="nsew",
                )
                cards.grid_columnconfigure(column, weight=1, uniform="accessory-card")
                image_label = tk.Label(
                    card, image=thumbnail, bg=CARD_BG, bd=0, cursor="hand2"
                )
                image_label.pack(padx=self._s(2), pady=(self._s(2), 0))
                name_label = tk.Label(
                    card,
                    text=option.name,
                    bg=CARD_BG,
                    fg=INK_COLOR,
                    font=_font(8, "bold"),
                    cursor="hand2",
                )
                name_label.pack(pady=(0, self._s(2)))
                callback = lambda value=option.id: self._select_accessory(value)
                for widget in (card, image_label, name_label):
                    widget.bind("<Button-1>", lambda _event, action=callback: action())
                self._accessory_cards[option.id] = {
                    "card": card,
                    "labels": (image_label, name_label),
                    "name": name_label,
                }
        self._show_accessory_category(self._accessory_category)

    def _show_accessory_category(self, category: str) -> None:
        if category not in ACCESSORY_CATEGORY_LABELS:
            category = ACCESSORY_CATEGORIES[0]
        self._accessory_category = category
        for item, frame in self._accessory_category_frames.items():
            if item == category:
                frame.pack(fill=tk.X, pady=(1, 0))
            else:
                frame.pack_forget()

    def _set_accessory_category(self, category: str) -> None:
        if self._closing or category not in ACCESSORY_CATEGORY_LABELS:
            return
        self._show_accessory_category(category)
        if self._block_composition_change() or self._closing:
            self._refresh_controls()
            return
        current = self._settings_snapshot()
        selected_ids = selected_accessory_ids(current)
        category_options = accessories_for_category(category)
        target = next(
            (
                get_accessory(accessory_id)
                for accessory_id in selected_ids
                if get_accessory(accessory_id).category == category
            ),
            category_options[0],
        )
        if target.id == current.accessory_id:
            self._refresh_controls()
            return

        selected = list(selected_ids)
        disabled_categories = set(current.disabled_accessory_categories)
        if target.id not in selected:
            selected = [
                accessory_id
                for accessory_id in selected
                if get_accessory(accessory_id).category != category
            ]
            disabled_categories.discard(category)
            glasses_enabled = True
        else:
            glasses_enabled = current.glasses_enabled
        disabled_ids = tuple(
            item for item in ACCESSORY_CATEGORIES if item in disabled_categories
        )
        self._apply_settings(
            replace(
                current,
                accessory_id=target.id,
                extra_accessory_ids=tuple(
                    accessory_id for accessory_id in selected if accessory_id != target.id
                ),
                disabled_accessory_categories=disabled_ids,
                glasses_enabled=glasses_enabled,
            )
        )
        self._set_hint(
            f"当前主素材已设为{target.name}，比 V 将在该类内切换。",
            timeout_ms=2600,
        )


    def _build_person_section(self, parent: tk.Widget) -> None:
        self._section_label(parent, "人物模式")
        mode_row = tk.Frame(parent, bg=PANEL_COLOR)
        mode_row.pack(fill=tk.X, pady=(self._s(5), self._s(6)))
        for mode, label in (("single", "单人主体"), ("multi", "多人同框")):
            button = tk.Button(
                mode_row,
                text=label,
                command=lambda value=mode: self._change_person_mode(value),
                relief=tk.FLAT,
                bd=0,
                pady=self._s(7),
                cursor="hand2",
                takefocus=0,
                font=_font(10, "bold"),
            )
            button.pack(
                side=tk.LEFT,
                fill=tk.X,
                expand=True,
                padx=(0, self._s(6)) if mode == "single" else 0,
            )
            self._person_mode_buttons[mode] = button
        self.person_description_var = tk.StringVar()
        tk.Label(
            parent,
            textvariable=self.person_description_var,
            bg=PANEL_COLOR,
            fg=MUTED_COLOR,
            font=_font(9),
            justify="left",
            anchor="w",
            wraplength=self._s(RAIL_WIDTH - 2 * 18 - 16),
        ).pack(fill=tk.X)

    def _build_countdown_section(self, parent: tk.Widget) -> None:
        row = tk.Frame(parent, bg=PANEL_COLOR)
        row.pack(fill=tk.X, pady=(self._s(1), 0))
        tk.Label(
            row,
            text="倒计时拍摄",
            bg=PANEL_COLOR,
            fg=INK_COLOR,
            font=_font(10, "bold"),
        ).pack(side=tk.LEFT)
        self.gesture_enabled_var = tk.BooleanVar(
            value=self._settings.gesture_enabled
        )
        self.gesture_checkbox = tk.Checkbutton(
            row,
            text="手势  H",
            variable=self.gesture_enabled_var,
            command=self._toggle_gesture,
            bg=PANEL_COLOR,
            fg=MUTED_COLOR,
            activebackground=PANEL_COLOR,
            activeforeground=INK_COLOR,
            selectcolor=PANEL_COLOR,
            bd=0,
            highlightthickness=0,
            cursor="hand2",
            takefocus=0,
            font=_font(8, "bold"),
        )
        self.gesture_checkbox.pack(side=tk.LEFT, padx=(self._s(8), 0))
        for seconds, label in ((5, "5 秒"), (3, "3 秒"), (0, "关闭")):
            button = tk.Button(
                row,
                text=label,
                command=lambda value=seconds: self._select_countdown(value),
                relief=tk.FLAT,
                bd=0,
                padx=self._s(8),
                pady=self._s(5),
                cursor="hand2",
                takefocus=0,
                font=_font(9, "bold"),
            )
            button.pack(side=tk.RIGHT, padx=(self._s(4), 0))
            self._countdown_buttons[seconds] = button

    def _build_help_strip(self, parent: tk.Widget) -> None:
        strip = tk.Frame(parent, bg=SOFT_PANEL)
        strip.pack(fill=tk.X, pady=(self._s(5), 0))
        text_group = tk.Frame(strip, bg=SOFT_PANEL)
        text_group.pack(
            side=tk.LEFT,
            fill=tk.X,
            expand=True,
            padx=(self._s(10), self._s(4)),
            pady=self._s(5),
        )
        tk.Label(
            text_group,
            text="拍摄建议",
            bg=SOFT_PANEL,
            fg=INK_COLOR,
            font=_font(9, "bold"),
        ).pack(anchor="w")
        tk.Label(
            text_group,
            text="光线充足，正对镜头，保留头部与肩部。",
            bg=SOFT_PANEL,
            fg=MUTED_COLOR,
            font=_font(9),
        ).pack(anchor="w", pady=(self._s(1), 0))
        tk.Button(
            strip,
            text="完整说明",
            command=self._show_help,
            bg="#FFFFFF",
            fg=PRIMARY_COLOR,
            activebackground="#DCE8E2",
            activeforeground=PRIMARY_COLOR,
            relief=tk.SOLID,
            bd=1,
            padx=self._s(9),
            pady=self._s(6),
            cursor="hand2",
            takefocus=0,
            font=_font(9, "bold"),
        ).pack(
            side=tk.RIGHT,
            padx=(self._s(4), self._s(9)),
            pady=self._s(6),
        )

    def _make_photo_thumbnail(
        self, path: Path, size: tuple[int, int]
    ) -> ImageTk.PhotoImage:
        with Image.open(path) as source:
            image = ImageOps.fit(source.convert("RGB"), size, Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(image)
        self._recent_photo_thumbnails.append(photo)
        return photo

    def _make_background_thumbnail(self, path: Path, size: tuple[int, int]) -> ImageTk.PhotoImage:
        with Image.open(path) as source:
            image = ImageOps.fit(source.convert("RGB"), size, Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(image)
        self._thumbnails.append(photo)
        return photo

    def _make_accessory_thumbnail(
        self, option: AccessoryOption, size: tuple[int, int]
    ) -> ImageTk.PhotoImage:
        width, height = size
        canvas = Image.new("RGBA", (width, height), (245, 247, 245, 255))
        layers: list[tuple[Path, float, float, float]] = []
        if option.decoration_path is not None:
            layers.append(
                (
                    option.decoration_path,
                    option.decoration_width_to_eye_distance,
                    option.decoration_offset_x_eye_ratio,
                    option.decoration_offset_y_eye_ratio,
                )
            )
        layers.append(
            (
                option.path,
                option.width_to_eye_distance,
                option.offset_x_eye_ratio,
                option.offset_y_eye_ratio,
            )
        )

        bounds: list[tuple[float, float, float, float]] = []
        for path, width_to_eye_distance, offset_x, offset_y in layers:
            with Image.open(path) as source:
                layer_width, layer_height = source.size
            height_to_eye_distance = (
                width_to_eye_distance * layer_height / layer_width
            )
            bounds.append(
                (
                    offset_x - width_to_eye_distance * 0.5,
                    offset_y - height_to_eye_distance * 0.5,
                    offset_x + width_to_eye_distance * 0.5,
                    offset_y + height_to_eye_distance * 0.5,
                )
            )
        min_x = min(bound[0] for bound in bounds)
        min_y = min(bound[1] for bound in bounds)
        max_x = max(bound[2] for bound in bounds)
        max_y = max(bound[3] for bound in bounds)
        padding = max(1, self._s(2))
        pixels_per_eye_distance = max(
            1.0,
            min(
                max(1, width - 2 * padding) / max(max_x - min_x, 1e-6),
                max(1, height - 2 * padding) / max(max_y - min_y, 1e-6),
            ),
        )
        eye_x = width * 0.5 - (min_x + max_x) * 0.5 * pixels_per_eye_distance
        eye_y = height * 0.5 - (min_y + max_y) * 0.5 * pixels_per_eye_distance

        for path, width_to_eye_distance, offset_x, offset_y in layers:
            with Image.open(path) as source:
                layer = source.convert("RGBA")
            target_width = max(
                1, int(round(width_to_eye_distance * pixels_per_eye_distance))
            )
            target_height = max(
                1, int(round(layer.height * target_width / layer.width))
            )
            layer = layer.resize(
                (target_width, target_height), Image.Resampling.LANCZOS
            )
            x = int(
                round(eye_x + offset_x * pixels_per_eye_distance - target_width * 0.5)
            )
            y = int(
                round(eye_y + offset_y * pixels_per_eye_distance - target_height * 0.5)
            )
            canvas.paste(layer, (x, y), layer)
        photo = ImageTk.PhotoImage(canvas.convert("RGB"))
        self._thumbnails.append(photo)
        return photo

    def _bind_shortcuts(self) -> None:
        self.root.bind("<KeyPress-space>", self._on_space_key)
        self.root.bind("<KeyRelease-space>", self._on_space_release)
        self.root.bind("<KeyPress-b>", self._on_background_key)
        self.root.bind("<KeyPress-B>", self._on_background_key)
        self.root.bind("<KeyPress-g>", self._on_glasses_key)
        self.root.bind("<KeyPress-G>", self._on_glasses_key)
        self.root.bind("<KeyPress-m>", self._on_person_mode_key)
        self.root.bind("<KeyPress-M>", self._on_person_mode_key)
        self.root.bind("<KeyPress-h>", self._on_gesture_key)
        self.root.bind("<KeyPress-H>", self._on_gesture_key)
        self.root.bind("<Control-KeyPress-plus>", self._on_zoom_in_key)
        self.root.bind("<Control-KeyPress-equal>", self._on_zoom_in_key)
        self.root.bind("<Control-KeyPress-KP_Add>", self._on_zoom_in_key)
        self.root.bind("<Control-KeyPress-minus>", self._on_zoom_out_key)
        self.root.bind("<Control-KeyPress-KP_Subtract>", self._on_zoom_out_key)
        self.root.bind("<Control-KeyPress-0>", self._on_zoom_reset_key)
        self.root.bind("<Control-KeyPress-KP_0>", self._on_zoom_reset_key)
        self.root.bind("<F1>", self._on_help_key)
        self.root.bind("<Escape>", self._on_escape_key)
        for index in range(10):
            self.root.bind(f"<KeyPress-{index}>", lambda event: self._on_number_key(event))

    def _settings_snapshot(self) -> AppSettings:
        with self._settings_lock:
            return self._settings

    def _apply_settings(self, candidate: AppSettings) -> None:
        normalized, _issues = normalize_settings(candidate.to_dict())
        with self._settings_lock:
            self._settings = normalized
        self._m2_tracker.record_settings(normalized)
        self._refresh_controls()
        self._persist_settings(normalized)

    def _persist_settings(self, settings: AppSettings) -> None:
        try:
            saved = self._settings_store.save(settings)
            with self._settings_lock:
                self._settings = saved
            self._config_error_shown = False
        except OSError as exc:
            if not self._config_error_shown:
                self._config_error_shown = True
                self._show_action_error(
                    "设置保存失败",
                    f"当前选择仍会生效，但无法写入配置文件：\n{exc}",
                )

    def _refresh_controls(self) -> None:
        settings = self._settings_snapshot()
        selected_accessory_id_set = set(selected_accessory_ids(settings))
        active_accessory_id_set = (
            set(active_accessory_ids(settings))
            if settings.glasses_enabled
            else set()
        )
        for mode, button in self._background_mode_buttons.items():
            active = settings.background_mode == mode
            button.configure(
                bg=PRIMARY_COLOR if active else CARD_BG,
                fg="#FFFFFF" if active else INK_COLOR,
                activebackground=PRIMARY_ACTIVE if active else "#E4ECE7",
                activeforeground="#FFFFFF" if active else INK_COLOR,
            )

        for option in BACKGROUNDS:
            card_info = self._background_cards[option.id]
            selected = settings.background_id == option.id
            dimmed = settings.background_mode != "replace"
            background = CARD_DISABLED_BG if dimmed else CARD_BG
            card_info["card"].configure(
                bg=background,
                highlightbackground=PRIMARY_COLOR if selected and not dimmed else LINE_COLOR,
            )
            for label in card_info["labels"]:
                label.configure(bg=background)
            card_info["name"].configure(fg=INK_COLOR if not dimmed else MUTED_COLOR)

        self.glasses_enabled_var.set(settings.glasses_enabled)
        self._show_accessory_category(self._accessory_category)
        for category, button in self._accessory_category_buttons.items():
            active = category == self._accessory_category
            button.configure(
                bg=PRIMARY_COLOR if active else CARD_BG,
                fg="#FFFFFF" if active else INK_COLOR,
                activebackground=PRIMARY_ACTIVE if active else "#E4ECE7",
                activeforeground="#FFFFFF" if active else INK_COLOR,
            )
        selected_categories = {
            get_accessory(accessory_id).category
            for accessory_id in selected_accessory_id_set
        }
        disabled_categories = set(settings.disabled_accessory_categories)
        for category, button in self._accessory_category_toggles.items():
            has_selection = category in selected_categories
            category_on = has_selection and category not in disabled_categories
            interactive = settings.glasses_enabled and has_selection
            button.configure(
                text="开" if category_on else "关",
                state=tk.NORMAL if interactive else tk.DISABLED,
                bg=(
                    PRIMARY_COLOR
                    if category_on and settings.glasses_enabled
                    else CARD_DISABLED_BG
                ),
                fg=(
                    "#FFFFFF"
                    if category_on and settings.glasses_enabled
                    else MUTED_COLOR
                ),
                activebackground=PRIMARY_ACTIVE if category_on else "#E4ECE7",
                activeforeground="#FFFFFF" if category_on else MUTED_COLOR,
                disabledforeground=MUTED_COLOR,
            )
        for option in ACCESSORIES:
            card_info = self._accessory_cards[option.id]
            selected = option.id in selected_accessory_id_set
            visible = option.id in active_accessory_id_set
            background = (
                CARD_BG
                if settings.glasses_enabled and (not selected or visible)
                else CARD_DISABLED_BG
            )
            border = PRIMARY_COLOR if selected and settings.glasses_enabled else LINE_COLOR
            card_info["card"].configure(bg=background, highlightbackground=border)
            for label in card_info["labels"]:
                label.configure(bg=background)
            card_info["name"].configure(
                fg=(
                    INK_COLOR
                    if settings.glasses_enabled and (not selected or visible)
                    else MUTED_COLOR
                )
            )

        self.gesture_enabled_var.set(settings.gesture_enabled)

        for mode, button in self._person_mode_buttons.items():
            active = settings.glasses_mode == mode
            button.configure(
                bg=PRIMARY_COLOR if active else CARD_BG,
                fg="#FFFFFF" if active else INK_COLOR,
                activebackground=PRIMARY_ACTIVE if active else "#E4ECE7",
                activeforeground="#FFFFFF" if active else INK_COLOR,
            )

        if settings.glasses_mode == "multi":
            description = "为画面内检测到的每个人分别叠加 AR 特效，并保留各自的人物区域。"
        else:
            description = "只保留并装饰距离镜头最近的一人，适合单人自拍。"
        self.person_description_var.set(description)

        background_option = get_background(settings.background_id)
        background_text = {
            "original": "原始画面",
            "blur": "虚化",
        }.get(settings.background_mode, background_option.name)
        if settings.glasses_enabled:
            visible_accessory_ids = active_accessory_ids(settings)
            glasses_text = (
                " + ".join(
                    get_accessory(accessory_id).name
                    for accessory_id in visible_accessory_ids
                )
                if visible_accessory_ids
                else "无"
            )
        else:
            glasses_text = "关闭"
        person_text = "多人同框" if settings.glasses_mode == "multi" else "单人主体"
        self.mode_summary_var.set(f"背景：{background_text} · AR：{glasses_text} · {person_text}")
        self._refresh_zoom_controls()
        self._refresh_countdown_controls()

    def _refresh_countdown_controls(self) -> None:
        settings = self._settings_snapshot()
        countdown_running = self._countdown_remaining is not None
        for seconds, button in self._countdown_buttons.items():
            active = settings.countdown_seconds == seconds
            button.configure(
                bg=PRIMARY_COLOR if active else CARD_BG,
                fg="#FFFFFF" if active else INK_COLOR,
                activebackground=PRIMARY_ACTIVE if active else "#E4ECE7",
                activeforeground="#FFFFFF" if active else INK_COLOR,
                disabledforeground="#FFFFFF" if active else MUTED_COLOR,
                state=tk.DISABLED if countdown_running else tk.NORMAL,
            )

    def _select_countdown(self, seconds: int) -> None:
        if self._closing:
            return
        if self._countdown_remaining is not None:
            self._cancel_countdown(notify=False)
        self._apply_settings(
            replace(self._settings_snapshot(), countdown_seconds=int(seconds))
        )

    def _composition_change_locked(self) -> bool:
        return (
            self._countdown_remaining is not None
            or self._capture_pending
            or self._burst_active
            or self._capture_hold_source is not None
        )

    def _block_composition_change(self) -> bool:
        if not self._composition_change_locked():
            return False
        self._set_hint(self._COMPOSITION_LOCK_HINT, timeout_ms=2600)
        self._refresh_controls()
        return True

    def _change_background_mode(self, mode: str) -> None:
        if self._closing:
            return
        if self._block_composition_change():
            return
        self._apply_settings(replace(self._settings_snapshot(), background_mode=mode))

    def _select_background(self, background_id: str) -> None:
        if self._closing:
            return
        if self._block_composition_change():
            return
        self._reveal_background(background_id)
        self._apply_settings(
            replace(
                self._settings_snapshot(),
                background_id=background_id,
                background_mode="replace",
            )
        )

    def _toggle_glasses(self) -> None:
        if self._closing:
            return
        if self._block_composition_change():
            return
        self._apply_settings(
            replace(
                self._settings_snapshot(),
                glasses_enabled=not self._settings_snapshot().glasses_enabled,
            )
        )

    def _select_accessory(self, accessory_id: str) -> None:
        if self._closing:
            return
        option = get_accessory(accessory_id)
        if self._block_composition_change():
            return
        current = self._settings_snapshot()
        selected_ids = list(selected_accessory_ids(current))
        disabled_categories = set(current.disabled_accessory_categories)
        category_disabled = option.category in disabled_categories
        if accessory_id in selected_ids:
            primary_id = accessory_id
            retained_ids = selected_ids
            if category_disabled:
                disabled_categories.discard(option.category)
                glasses_enabled = True
            else:
                disabled_categories.add(option.category)
                glasses_enabled = current.glasses_enabled
        else:
            primary_id = accessory_id
            retained_ids = [
                item
                for item in selected_ids
                if get_accessory(item).category != option.category
            ]
            disabled_categories.discard(option.category)
            glasses_enabled = True
        extra_ids = tuple(item for item in retained_ids if item != primary_id)
        disabled_category_ids = tuple(
            category
            for category in ACCESSORY_CATEGORIES
            if category in disabled_categories
        )
        if option.category != self._accessory_category:
            self._accessory_category = option.category
            if self._accessory_category_frames:
                self._show_accessory_category(option.category)
        self._apply_settings(
            replace(
                current,
                accessory_id=primary_id,
                disabled_accessory_categories=disabled_category_ids,
                extra_accessory_ids=extra_ids,
                glasses_enabled=glasses_enabled,
            )
        )

    def _toggle_accessory_category(self, category: str) -> None:
        if self._closing or category not in ACCESSORY_CATEGORY_LABELS:
            return
        if self._block_composition_change():
            return
        current = self._settings_snapshot()
        selected_categories = {
            get_accessory(accessory_id).category
            for accessory_id in selected_accessory_ids(current)
        }
        if category not in selected_categories:
            return
        disabled = set(current.disabled_accessory_categories)
        if category in disabled:
            disabled.remove(category)
            glasses_enabled = True
        else:
            disabled.add(category)
            glasses_enabled = current.glasses_enabled
        ordered_disabled = tuple(
            item for item in ACCESSORY_CATEGORIES if item in disabled
        )
        self._apply_settings(
            replace(
                current,
                disabled_accessory_categories=ordered_disabled,
                glasses_enabled=glasses_enabled,
            )
        )

    def _toggle_gesture(self) -> None:
        if self._closing:
            return
        enabled = not self._settings_snapshot().gesture_enabled
        self._apply_settings(
            replace(self._settings_snapshot(), gesture_enabled=enabled)
        )
        if enabled:
            self._set_hint(
                "手势控制已开启：张开手掌切换背景，比 V 在当前主素材分类内切换 AR 特效。",
                timeout_ms=4500,
            )
        else:
            self._clear_gesture_feedback()
            self._set_hint("手势控制已关闭。", timeout_ms=2500)

    def _cycle_background_mode(self) -> str:
        current = self._settings_snapshot().background_mode
        if self._block_composition_change():
            return current
        index = (
            BACKGROUND_MODE_CYCLE.index(current)
            if current in BACKGROUND_MODE_CYCLE
            else 0
        )
        next_mode = BACKGROUND_MODE_CYCLE[(index + 1) % len(BACKGROUND_MODE_CYCLE)]
        self._change_background_mode(next_mode)
        return next_mode

    def _cycle_accessory(self) -> str:
        current_settings = self._settings_snapshot()
        current = current_settings.accessory_id
        current_name = get_accessory(current).name
        if self._block_composition_change():
            return current_name
        current_option = get_accessory(current)
        category_options = accessories_for_category(current_option.category)
        index = next(
            (
                item
                for item, option in enumerate(category_options)
                if option.id == current
            ),
            -1,
        )
        option = category_options[(index + 1) % len(category_options)]
        selected_ids = selected_accessory_ids(current_settings)
        retained_ids = [
            accessory_id
            for accessory_id in selected_ids
            if accessory_id != option.id
            and get_accessory(accessory_id).category != option.category
        ]
        disabled_categories = tuple(
            category
            for category in current_settings.disabled_accessory_categories
            if category != option.category
        )
        self._accessory_category = option.category
        if self._accessory_category_frames:
            self._show_accessory_category(option.category)
        self._apply_settings(
            replace(
                current_settings,
                accessory_id=option.id,
                extra_accessory_ids=tuple(retained_ids),
                disabled_accessory_categories=disabled_categories,
                glasses_enabled=True,
            )
        )
        return option.name

    def _change_person_mode(self, mode: str) -> None:
        if self._closing:
            return
        if self._block_composition_change():
            return
        self._apply_settings(replace(self._settings_snapshot(), glasses_mode=mode))

    def _refresh_zoom_controls(self) -> None:
        scale = self._settings_snapshot().ui_scale
        self.zoom_percent_var.set(f"{round(scale * 100)}%")
        index = min(range(len(UI_SCALES)), key=lambda item: abs(UI_SCALES[item] - scale))
        self.zoom_out_button.configure(
            state=tk.NORMAL if index > 0 else tk.DISABLED,
        )
        self.zoom_in_button.configure(
            state=tk.NORMAL if index < len(UI_SCALES) - 1 else tk.DISABLED,
        )

    def _zoom_ui(self, direction: int) -> None:
        if self._closing:
            return
        current = self._settings_snapshot().ui_scale
        index = min(range(len(UI_SCALES)), key=lambda item: abs(UI_SCALES[item] - current))
        target_index = max(0, min(len(UI_SCALES) - 1, index + int(direction)))
        target = UI_SCALES[target_index]
        if abs(target - current) < 1e-9:
            self._refresh_zoom_controls()
            return
        self._set_ui_scale(target)

    def _reset_zoom(self) -> None:
        if self._closing:
            return
        if abs(self._settings_snapshot().ui_scale - 1.0) < 1e-9:
            self._refresh_zoom_controls()
            return
        self._set_ui_scale(1.0)

    def _set_ui_scale(self, scale: float) -> None:
        global _FONT_SCALE
        normalized, _issues = normalize_settings(
            replace(self._settings_snapshot(), ui_scale=scale).to_dict()
        )
        self._cancel_job("_layout_job")
        self._cancel_job("_flash_job")
        self._cancel_job("_hint_job")
        self._cancel_countdown()
        self._reset_burst_state()
        self._flash_active = False
        self._flash_base_image = None
        self._flash_white_image = None
        if self._help_window is not None and self._help_window.winfo_exists():
            self._close_help()
        if self._photo_preview_window is not None and self._photo_preview_window.winfo_exists():
            self._close_photo_preview()
        if self._collage_window is not None and self._collage_window.winfo_exists():
            self._close_collage_window()
        for child in self.root.winfo_children():
            child.destroy()
        self._thumbnails.clear()
        self._recent_photo_thumbnails.clear()
        self._recent_photo_paths.clear()
        self._recent_photo_buttons.clear()
        self._background_cards.clear()
        self._accessory_cards.clear()
        self._accessory_category_buttons.clear()
        self._accessory_category_toggles.clear()
        self._accessory_category_frames.clear()
        self._background_mode_buttons.clear()
        self._person_mode_buttons.clear()
        self._countdown_buttons.clear()
        self._recent_strip = None
        self._recent_photo_row = None
        self._photo = None
        self._last_preview_image = None
        self._last_preview_photo = None
        self._layout_body_size = None
        self._cancel_job("_gesture_feedback_hide_job")
        self._gesture_feedback_label = None
        with self._settings_lock:
            self._settings = normalized
        self._m2_tracker.record_settings(normalized)
        self._ui_scale = normalized.ui_scale
        _FONT_SCALE = self._ui_scale
        self._build_ui()
        self._refresh_controls()
        self._refresh_recent_photos()
        self._restore_ui_state()
        self._bind_shortcuts()
        self._persist_settings(normalized)
        self.root.after_idle(self._apply_window_layout)

    def _sync_capture_button(self) -> None:
        if self._countdown_remaining is not None and not self._closing:
            self.capture_button.configure(
                state=tk.NORMAL,
                text=f"取消倒计时  {self._countdown_remaining} 秒",
                bg=AMBER_COLOR,
                activebackground="#8D5C17",
            )
            return
        if self._burst_active:
            self.capture_button.configure(
                state=tk.NORMAL,
                text=f"连拍中 · {self._burst_count} 张",
                bg=ACCENT_COLOR,
                activebackground=ACCENT_ACTIVE,
            )
            return
        self.capture_button.configure(
            bg=PRIMARY_COLOR,
            activebackground=PRIMARY_ACTIVE,
        )
        if self._closing:
            self.capture_button.configure(
                state=tk.DISABLED,
                text=CAPTURE_READY_TEXT,
            )
        elif self._capture_pending:
            self.capture_button.configure(state=tk.DISABLED, text="正在保存…")
        elif self._worker_state == "running":
            self.capture_button.configure(state=tk.NORMAL, text=CAPTURE_READY_TEXT)
        else:
            self.capture_button.configure(state=tk.DISABLED, text=CAPTURE_READY_TEXT)

    def _sync_primary_action(self) -> None:
        if self._worker_state == "error":
            if self.capture_button.winfo_manager():
                self.capture_button.pack_forget()
            if not self.retry_button.winfo_manager():
                self.retry_button.pack(
                    side=tk.LEFT,
                    pady=self._s(3),
                    before=self.open_folder_button,
                )
        else:
            if self.retry_button.winfo_manager():
                self.retry_button.pack_forget()
            if not self.capture_button.winfo_manager():
                self.capture_button.pack(
                    side=tk.LEFT,
                    pady=self._s(3),
                    before=self.open_folder_button,
                )

    def _restore_ui_state(self) -> None:
        self._set_status(self._status_text, self._status_tone)
        self._set_hint(self._hint_text)
        self._sync_capture_button()
        self._sync_primary_action()
        if self._last_preview_frame is not None:
            self._update_preview_display(self._last_preview_frame, force=True)
        else:
            self.preview_label.configure(
                image="",
                text=self._placeholder_text or "正在准备实时预览…",
            )

    def _on_body_configure(self, event: tk.Event) -> None:
        if self._closing or event.widget is not self._body:
            return
        if event.width <= 1 or event.height <= 1:
            return
        self._layout_body_size = (int(event.width), int(event.height))
        self._cancel_job("_layout_job")
        try:
            self._layout_job = self.root.after(30, self._apply_window_layout)
        except tk.TclError:
            self._layout_job = None

    def _apply_window_layout(self) -> None:
        self._layout_job = None
        if self._closing or self._body is None:
            return
        if self._layout_body_size is not None:
            body_width, body_height = self._layout_body_size
        else:
            body_width = self._body.winfo_width()
            body_height = self._body.winfo_height()
        self._fit_preview_to_window(body_width=body_width, body_height=body_height)

    def _fit_preview_to_window(
        self,
        *,
        body_width: int | None = None,
        body_height: int | None = None,
    ) -> tuple[int, int] | None:
        if (
            self._closing
            or self._body is None
            or self._preview_shell is None
        ):
            return None
        width = int(body_width if body_width is not None else self._body.winfo_width())
        height = int(body_height if body_height is not None else self._body.winfo_height())
        if width <= 1 or height <= 1:
            return None
        rail_width = self._s(RAIL_WIDTH)
        rail_gap = self._s(RAIL_GAP)
        vertical_extra = (
            self._s(STATUS_STRIP_HEIGHT)
            + self._s(5)
            + self._s(ACTION_BAR_HEIGHT)
            + self._s(6)
            + self._s(HINT_BAR_HEIGHT)
        )
        available_width = max(1, width - rail_width - rail_gap)
        available_height = max(1, height - vertical_extra)
        target_width = min(
            available_width,
            int(available_height * 16 / 9),
            PREVIEW_MAX_WIDTH,
        )
        preview_width = max(min(self._s(320), available_width), target_width)
        preview_width = min(preview_width, available_width)
        preview_height = max(1, int(round(preview_width * 9 / 16)))
        if preview_height > available_height:
            preview_height = max(1, available_height)
            preview_width = max(1, int(round(preview_height * 16 / 9)))
        new_size = (preview_width, preview_height)
        changed = new_size != self._preview_size
        self._preview_size = new_size
        self._preview_shell.configure(width=preview_width, height=preview_height)
        if self._settings_rail is not None:
            self._settings_rail.configure(
                height=max(self._s(160), preview_height + vertical_extra)
            )
        if self._header_inner is not None:
            self._header_inner.configure(width=preview_width + rail_gap + rail_width)
        self._hint_label.configure(
            wraplength=max(self._s(160), preview_width - self._s(20))
        )
        if changed:
            self._cancel_job("_flash_job")
            self._flash_active = False
            self._flash_base_image = None
            self._flash_white_image = None
            if self._last_preview_frame is not None:
                self._update_preview_display(self._last_preview_frame, force=True)
        self.root.after_idle(self._update_rail_scrollbar)
        return new_size

    def _set_status(self, text: str, tone: str = "neutral") -> None:
        palette = {
            "neutral": ("#E7ECE8", PRIMARY_COLOR),
            "ok": ("#DDEDE6", PRIMARY_COLOR),
            "warning": ("#F4E8D3", AMBER_COLOR),
            "error": ("#F8E2DD", "#A63A2B"),
        }
        background, foreground = palette.get(tone, palette["neutral"])
        self.status_pill.configure(text=text, bg=background, fg=foreground)
        self._status_text = text
        self._status_tone = tone if tone in palette else "neutral"

    def _set_hint(self, text: str, timeout_ms: int | None = None) -> None:
        if self._hint_job is not None:
            try:
                self.root.after_cancel(self._hint_job)
            except tk.TclError:
                pass
            self._hint_job = None
        self.hint_var.set(text)
        self._hint_text = text
        if timeout_ms is not None:
            shown = text
            self._hint_job = self.root.after(
                timeout_ms,
                lambda: self._restore_hint_if(shown),
            )

    def _restore_hint_if(self, shown_text: str) -> None:
        self._hint_job = None
        if self._closing:
            return
        if self._worker_state == "running" and self.hint_var.get() == shown_text:
            self._set_default_hint()

    def _set_default_hint(self) -> None:
        if self._worker_state == "running":
            if self._startup_warning:
                warning = self._startup_warning
                self._startup_warning = None
                self._set_hint(warning, timeout_ms=7000)
            else:
                self._set_hint(DEFAULT_HINT)
        else:
            self._set_hint(DEFAULT_HINT)

    def _show_action_error(
        self,
        title: str,
        message: str,
        *,
        parent: tk.Misc | None = None,
    ) -> None:
        if self._closing:
            return
        messagebox.showerror(title, message, parent=parent or self.root)

    def _placeholder(self, text: str) -> None:
        self._cancel_job("_flash_job")
        self._flash_active = False
        self._flash_base_image = None
        self._flash_white_image = None
        self._placeholder_text = text
        self._last_preview_frame = None
        self._last_preview_image = None
        self._last_preview_photo = None
        self._photo = None
        self.preview_label.configure(image="", text=text)

    def _start_worker(self) -> None:
        self._start_worker_job = None
        if self._worker_active or self._closing:
            return
        self._worker_generation += 1
        generation = self._worker_generation
        self._stop_event.clear()
        self._capture_event.clear()
        self._capture_pending = False
        self._reset_burst_state()
        self._mailbox = PreviewMailbox()
        self._worker_active = True
        self._worker_state = "starting"
        self._close_after_worker = False
        self._sync_capture_button()
        self._sync_primary_action()
        self._set_status("正在启动", "warning")
        self._set_hint(MODEL_LOAD_HINT)
        self._placeholder("正在启动摄像头与识别模型…")
        self._worker_thread = threading.Thread(
            target=self._worker_main,
            args=(generation,),
            name=f"m1-worker-{generation}",
            daemon=True,
        )
        self._worker_thread.start()

    def _post(self, kind: str, generation: int, **payload: Any) -> None:
        self._events.put({"kind": kind, "generation": generation, **payload})

    def _cancel_job(self, attribute: str) -> None:
        job = getattr(self, attribute, None)
        if job is None:
            return
        setattr(self, attribute, None)
        try:
            self.root.after_cancel(job)
        except tk.TclError:
            pass

    def _cancel_polling(self, *, keep_events: bool) -> None:
        self._cancel_job("_start_worker_job")
        self._cancel_job("_poll_preview_job")
        self._cancel_job("_hint_job")
        self._cancel_job("_flash_job")
        self._cancel_job("_layout_job")
        self._cancel_job("_gesture_feedback_hide_job")
        self._clear_countdown_state()
        self._reset_burst_state()
        self._flash_active = False
        if not keep_events:
            self._cancel_job("_poll_events_job")

    def _worker_main(self, generation: int) -> None:
        tracker = PerformanceTracker(target_fps=TARGET_FPS)
        vision: VisionProcessor | None = None
        camera: CameraReader | None = None
        runtime_ready = False
        started_at = datetime.now()
        model_init_seconds: float | None = None
        camera_info: dict[str, Any] = {}
        camera_read_failures = 0
        report_status = "completed"
        report_error: str | None = None
        gesture_controller = GestureController()
        last_gesture_feedback: GestureFeedback | None = None
        try:
            self._post("status", generation, text=MODEL_LOAD_HINT)
            vision = VisionProcessor(FACE_MODEL_PATH, SEGMENTER_MODEL_PATH, HAND_MODEL_PATH)
            model_started = time.perf_counter()
            vision.load()
            model_init_seconds = time.perf_counter() - model_started
            if self._stop_event.is_set():
                return

            self._post("status", generation, text=CAMERA_LOAD_HINT)
            camera = CameraReader(
                index=0,
                width=CAMERA_REQUEST_WIDTH,
                height=CAMERA_REQUEST_HEIGHT,
                fps=30.0,
            )
            camera_info_value = getattr(camera, "info", None)
            if camera_info_value is not None and hasattr(camera_info_value, "to_dict"):
                camera_info = dict(camera_info_value.to_dict())
            if self._stop_event.is_set():
                return

            self._post("status", generation, text=ASSET_LOAD_HINT)
            compositors: dict[str, BackgroundCompositor] = {}
            for option in BACKGROUNDS:
                replacement = read_image(option.path, cv2.IMREAD_COLOR)
                if replacement is None:
                    raise FileNotFoundError(f"Unable to load background asset: {option.path}")
                compositors[option.id] = BackgroundCompositor(
                    replacement, WORK_WIDTH, WORK_HEIGHT
                )
            overlay_banks: dict[str, AccessoryOverlayBank] = {}
            for option in ACCESSORIES:
                overlay_banks[option.id] = AccessoryOverlayBank(
                    option.path,
                    max_wearers=4,
                    overlay_options=option.overlay_options(),
                )
            renderer = StudioRenderer(
                compositors,
                overlay_banks,
                width=WORK_WIDTH,
                height=WORK_HEIGHT,
            )

            runtime_ready = True
            self._post("runtime_ready", generation)
            consecutive_failures = 0

            while not self._stop_event.is_set():
                ok, raw_frame = camera.read()
                if not ok or raw_frame is None:
                    camera_read_failures += 1
                    consecutive_failures += 1
                    if consecutive_failures >= 25:
                        raise RuntimeError("摄像头连续读取失败，请检查连接或是否被其他程序占用。")
                    time.sleep(0.01)
                    continue
                consecutive_failures = 0

                settings = self._settings_snapshot()
                process_started = time.perf_counter()
                frame = cv2.flip(
                    resize_cover(raw_frame, WORK_WIDTH, WORK_HEIGHT),
                    1,
                )
                vision_result = vision.process(frame)
                render_now = time.perf_counter()
                render_output = renderer.render(
                    frame,
                    vision_result,
                    settings,
                    render_now,
                )
                processing_seconds = time.perf_counter() - process_started
                if settings.gesture_enabled:
                    gesture = gesture_controller.update(
                        vision_result.hand_landmarks,
                        render_now,
                    )
                    feedback = gesture_controller.feedback
                    if feedback != last_gesture_feedback:
                        self._post(
                            "gesture_feedback",
                            generation,
                            phase=feedback.phase,
                            gesture=feedback.gesture,
                            candidate_frames=feedback.candidate_frames,
                            confirm_frames=feedback.confirm_frames,
                        )
                        last_gesture_feedback = feedback
                    if gesture is not None:
                        self._post("gesture", generation, gesture=gesture)
                else:
                    gesture_controller.reset()
                    feedback = gesture_controller.feedback
                    if feedback != last_gesture_feedback:
                        self._post(
                            "gesture_feedback",
                            generation,
                            phase=feedback.phase,
                            gesture=feedback.gesture,
                            candidate_frames=feedback.candidate_frames,
                            confirm_frames=feedback.confirm_frames,
                        )
                        last_gesture_feedback = feedback
                tracker.record_frame(
                    time.perf_counter(),
                    processing_seconds,
                    face_present=render_output.face_present,
                    subject_present=render_output.subject_present,
                    background_mode=settings.background_mode,
                    glasses_enabled=settings.glasses_enabled,
                )
                live = tracker.live_snapshot()

                if self._capture_event.is_set():
                    self._capture_event.clear()
                    try:
                        capture_width, capture_height = capture_size_for_frame(
                            raw_frame.shape[1], raw_frame.shape[0]
                        )
                        capture_frame = cv2.flip(
                            resize_cover(raw_frame, capture_width, capture_height),
                            1,
                        )
                        capture_image = renderer.render_capture(
                            capture_frame,
                            vision_result,
                            settings,
                            render_output.normalized_poses_by_accessory,
                        )
                        saved_path = self._photo_store.save(capture_image)
                    except Exception as exc:
                        self._post(
                            "photo_failed",
                            generation,
                            message=describe_failure(exc),
                        )
                    else:
                        self._post(
                            "photo_saved",
                            generation,
                            path=str(saved_path),
                            width=int(capture_image.shape[1]),
                            height=int(capture_image.shape[0]),
                        )

                self._mailbox.publish(
                    render_output.frame,
                    {
                        "fps": live.fps,
                        "average_ms": live.average_ms,
                        "p95_ms": live.p95_ms,
                        "face_present": render_output.face_present,
                        "subject_present": render_output.subject_present,
                        "face_count": render_output.face_count,
                        "glasses_pose_count": render_output.glasses_pose_count,
                        "background_mode": settings.background_mode,
                        "glasses_enabled": settings.glasses_enabled,
                        "glasses_mode": settings.glasses_mode,
                    },
                )
        except Exception as exc:
            report_status = "error"
            report_error = describe_failure(exc)
            if not self._stop_event.is_set():
                self._post(
                    "worker_error",
                    generation,
                    message=report_error,
                    running=runtime_ready,
                    detail=f"{type(exc).__name__}: {exc}",
                )
        finally:
            if camera is not None:
                try:
                    camera.close()
                except Exception:
                    pass
            if vision is not None:
                threading.Thread(
                    target=close_vision_quietly,
                    args=(vision,),
                    name="m1-vision-close",
                    daemon=True,
                ).start()
            try:
                report = tracker.build_report(
                    status=report_status,
                    started_at=started_at,
                    ended_at=datetime.now(),
                    error=report_error,
                    model_init_seconds=model_init_seconds,
                    camera_info=camera_info,
                    camera_read_failures=camera_read_failures,
                    skipped_preview_updates=self._mailbox.skipped_updates,
                )
                write_m2_report(M2_REPORT_PATH, report, self._m2_tracker)
            except Exception:
                pass
            self._post("worker_stopped", generation)

    def _poll_events(self) -> None:
        self._poll_events_job = None
        try:
            while True:
                event = self._events.get_nowait()
                if int(event.get("generation", -1)) != self._worker_generation:
                    continue
                kind = event.get("kind")
                if kind == "status":
                    if self._worker_state == "starting":
                        self._set_status(str(event.get("text", "正在启动")), "warning")
                        self._set_hint(str(event.get("text", MODEL_LOAD_HINT)))
                elif kind == "runtime_ready":
                    self._handle_runtime_ready()
                elif kind == "worker_error":
                    self._handle_worker_error(event)
                elif kind == "photo_saved":
                    self._handle_photo_saved(event)
                elif kind == "photo_failed":
                    self._handle_photo_failed(event)
                elif kind == "gesture":
                    self._handle_gesture(str(event.get("gesture", "")))
                elif kind == "gesture_feedback":
                    self._handle_gesture_feedback(event)
                elif kind == "worker_stopped":
                    self._handle_worker_stopped()
        except queue.Empty:
            pass
        try:
            self._poll_events_job = self.root.after(35, self._poll_events)
        except tk.TclError:
            pass

    def _handle_runtime_ready(self) -> None:
        if self._closing:
            return
        self._worker_state = "running"
        self._set_status("预览中", "ok")
        self._sync_capture_button()
        self._sync_primary_action()
        self._set_default_hint()

    def _handle_worker_error(self, event: dict[str, Any]) -> None:
        self._clear_countdown_state()
        self._worker_state = "error"
        self._clear_gesture_feedback()
        self._capture_pending = False
        self._capture_event.clear()
        self._reset_burst_state()
        was_running = bool(event.get("running"))
        message = str(event.get("message", "预览启动失败。"))
        self._sync_capture_button()
        self._sync_primary_action()
        self._refresh_countdown_controls()
        self._set_status("预览中断" if was_running else "启动失败", "error")
        self._placeholder(
            f"{'预览已中断' if was_running else '无法启动实时预览'}\n\n"
            f"{message}\n\n请检查设备或素材后点击“重试”。"
        )
        self._set_hint(f"错误：{message}")

    def _handle_worker_stopped(self) -> None:
        self._worker_active = False
        if self._close_after_worker and self._closing:
            self._cancel_close_deadline()
            self._cancel_polling(keep_events=False)
            try:
                self.root.destroy()
            except tk.TclError:
                pass

    def _clear_countdown_state(self) -> None:
        self._cancel_job("_countdown_job")
        self._countdown_remaining = None
        overlay = getattr(self, "_countdown_overlay", None)
        if overlay is not None:
            try:
                overlay.place_forget()
            except tk.TclError:
                pass

    def _sync_countdown_overlay(self) -> None:
        overlay = getattr(self, "_countdown_overlay", None)
        if overlay is None:
            return
        if self._countdown_remaining is None:
            try:
                overlay.place_forget()
            except tk.TclError:
                pass
            return
        overlay.configure(text=str(self._countdown_remaining))
        overlay.place(relx=0.5, rely=0.5, anchor="center")
        overlay.lift()

    def _hide_gesture_feedback_label(self) -> None:
        label = self._gesture_feedback_label
        if label is None:
            return
        try:
            label.place_forget()
        except tk.TclError:
            pass

    def _expire_gesture_feedback(self) -> None:
        self._gesture_feedback_hide_job = None
        self._hide_gesture_feedback_label()

    def _clear_gesture_feedback(self) -> None:
        self._cancel_job("_gesture_feedback_hide_job")
        self._hide_gesture_feedback_label()

    def _show_gesture_feedback(self, text: str, *, hold_ms: int | None = None) -> None:
        if self._closing:
            return
        label = self._gesture_feedback_label
        if label is None:
            return
        self._cancel_job("_gesture_feedback_hide_job")
        try:
            label.configure(text=text)
            label.place(
                relx=0.0,
                rely=0.0,
                x=self._s(10),
                y=self._s(10),
                anchor="nw",
            )
            label.lift()
            if hold_ms is not None:
                self._gesture_feedback_hide_job = self.root.after(
                    max(1, int(hold_ms)),
                    self._expire_gesture_feedback,
                )
        except tk.TclError:
            self._gesture_feedback_hide_job = None

    def _handle_gesture_feedback(self, event: dict[str, Any]) -> None:
        if self._closing or not self._settings_snapshot().gesture_enabled:
            self._clear_gesture_feedback()
            return
        phase = str(event.get("phase", "idle"))
        gesture = str(event.get("gesture") or "")
        label = GESTURE_LABELS.get(gesture)

        if phase == "recognizing" and label is not None:
            try:
                frames = max(0, int(event.get("candidate_frames", 0)))
                total = max(1, int(event.get("confirm_frames", 1)))
            except (TypeError, ValueError):
                frames, total = 0, 1
            self._show_gesture_feedback(
                f"手势识别中：{label} · {min(frames, total)}/{total}"
            )
            return
        if phase == "triggered" and label is not None:
            self._show_gesture_feedback(f"已识别：{label}", hold_ms=1800)
            return
        if phase == "cooldown":
            self._show_gesture_feedback("手势冷却中 · 稍候再试", hold_ms=900)
            return
        if self._gesture_feedback_hide_job is None:
            self._hide_gesture_feedback_label()

    def _cancel_countdown(self, *, notify: bool = True) -> bool:
        was_active = (
            self._countdown_remaining is not None or self._countdown_job is not None
        )
        self._clear_countdown_state()
        if self._closing:
            return was_active
        if was_active:
            self._sync_capture_button()
            self._refresh_countdown_controls()
            if notify and self._worker_state == "running":
                self._set_status("就绪", "ok")
                self._set_hint("已取消倒计时", timeout_ms=2500)
        return was_active

    def _start_countdown(self, seconds: int) -> bool:
        if (
            self._closing
            or self._worker_state != "running"
            or self._capture_pending
            or self._burst_active
            or self._capture_hold_source is not None
            or self._countdown_remaining is not None
            or seconds not in COUNTDOWN_OPTIONS
            or seconds <= 0
        ):
            return False
        self._countdown_remaining = int(seconds)
        self._sync_countdown_overlay()
        self._sync_capture_button()
        self._refresh_countdown_controls()
        self._set_status(f"倒计时 · {seconds} 秒", "warning")
        self._set_hint(f"{seconds} 秒后自动拍照，点击按钮或按 Esc 取消")
        try:
            self._countdown_job = self.root.after(
                COUNTDOWN_TICK_MS,
                self._tick_countdown,
            )
        except tk.TclError:
            self._countdown_job = None
            self._clear_countdown_state()
            self._sync_capture_button()
            self._refresh_countdown_controls()
            return False
        self._m2_tracker.record_countdown_started(seconds)
        return True

    def _tick_countdown(self) -> None:
        self._countdown_job = None
        if self._closing or self._countdown_remaining is None:
            return
        if self._worker_state != "running":
            self._clear_countdown_state()
            self._sync_capture_button()
            self._refresh_countdown_controls()
            return
        if self._countdown_remaining <= 1:
            self._finish_countdown()
            return
        self._countdown_remaining -= 1
        self._sync_countdown_overlay()
        self._sync_capture_button()
        self._set_status(f"倒计时 · {self._countdown_remaining} 秒", "warning")
        self._set_hint(
            f"{self._countdown_remaining} 秒后自动拍照，点击按钮或按 Esc 取消"
        )
        try:
            self._countdown_job = self.root.after(
                COUNTDOWN_TICK_MS,
                self._tick_countdown,
            )
        except tk.TclError:
            self._countdown_job = None
            self._clear_countdown_state()
            self._sync_capture_button()
            self._refresh_countdown_controls()

    def _finish_countdown(self) -> None:
        self._clear_countdown_state()
        if self._closing:
            return
        self._sync_capture_button()
        self._refresh_countdown_controls()
        if self._worker_state != "running":
            self._set_default_hint()
            return
        if self._request_capture():
            self._set_status("正在拍照", "warning")
        else:
            self._set_status("就绪", "ok")
            self._set_hint("现在无法拍照，请确认摄像头已就绪。", timeout_ms=3000)

    def _request_single_capture(self) -> bool:
        if (
            self._closing
            or self._worker_state != "running"
            or self._capture_pending
            or self._burst_active
            or self._capture_hold_source is not None
        ):
            return False
        seconds = int(self._settings_snapshot().countdown_seconds)
        if seconds in COUNTDOWN_OPTIONS and seconds > 0:
            return self._start_countdown(seconds)
        return self._request_capture()

    def _reset_burst_state(self) -> None:
        self._cancel_job("_burst_hold_job")
        self._cancel_job("_burst_next_job")
        self._capture_hold_source = None
        self._burst_active = False
        self._burst_stopping = False
        self._burst_count = 0
        self._suppress_capture_click = False

    def _begin_capture_hold(self, source: str) -> bool:
        if (
            self._closing
            or self._worker_state != "running"
            or self._capture_pending
            or self._burst_active
            or self._countdown_remaining is not None
            or self._capture_hold_source is not None
        ):
            return False
        self._cancel_job("_burst_hold_job")
        self._capture_hold_source = source
        self._burst_stopping = False
        self._burst_count = 0
        self._suppress_capture_click = False
        try:
            self._burst_hold_job = self.root.after(BURST_HOLD_MS, self._begin_burst)
        except tk.TclError:
            self._burst_hold_job = None
            self._capture_hold_source = None
            return False
        return True

    def _begin_burst(self) -> None:
        self._burst_hold_job = None
        if (
            self._closing
            or self._worker_state != "running"
            or self._capture_hold_source is None
            or self._burst_active
            or self._capture_pending
        ):
            return
        self._burst_active = True
        self._burst_stopping = False
        self._burst_count = 0
        self._sync_capture_button()
        self._request_burst_capture()

    def _request_burst_capture(self) -> bool:
        if (
            self._closing
            or self._worker_state != "running"
            or self._capture_pending
            or not self._burst_active
            or self._burst_stopping
        ):
            return False
        self._capture_pending = True
        self._capture_event.set()
        self._sync_capture_button()
        self._set_status(f"连拍中 · {self._burst_count} 张", "warning")
        self._set_hint(f"连拍中：已拍 {self._burst_count} 张，松开结束")
        return True

    def _schedule_next_burst_capture(self) -> None:
        self._cancel_job("_burst_next_job")
        if self._closing or not self._burst_active or self._burst_stopping:
            return
        try:
            self._burst_next_job = self.root.after(
                BURST_INTERVAL_MS,
                self._run_scheduled_burst_capture,
            )
        except tk.TclError:
            self._burst_next_job = None
            self._complete_burst()

    def _run_scheduled_burst_capture(self) -> None:
        self._burst_next_job = None
        if self._closing or not self._burst_active or self._burst_stopping:
            return
        if not self._request_burst_capture():
            self._complete_burst()

    def _stop_burst(self) -> None:
        self._cancel_job("_burst_hold_job")
        self._cancel_job("_burst_next_job")
        self._capture_hold_source = None
        if not self._burst_active:
            self._sync_capture_button()
            return
        if self._capture_pending:
            self._burst_stopping = True
            self._sync_capture_button()
            self._set_hint(f"连拍收尾中：已保存 {self._burst_count} 张…")
            return
        self._complete_burst()

    def _complete_burst(self) -> None:
        count = self._burst_count
        self._cancel_job("_burst_hold_job")
        self._cancel_job("_burst_next_job")
        self._capture_hold_source = None
        self._burst_active = False
        self._burst_stopping = False
        if self._closing:
            return
        self._sync_capture_button()
        if self._worker_state == "running":
            self._set_status("预览中", "ok")
        if count > 0:
            self._set_hint(f"连拍完成：共 {count} 张", timeout_ms=4500)
        else:
            self._set_hint("长按已结束，本次未保存照片。", timeout_ms=3000)

    def _abort_burst(self) -> int:
        count = self._burst_count
        self._cancel_job("_burst_hold_job")
        self._cancel_job("_burst_next_job")
        self._capture_hold_source = None
        self._burst_active = False
        self._burst_stopping = False
        return count

    def _on_capture_button_press(self, _event: tk.Event) -> None:
        self._begin_capture_hold("button")

    def _on_capture_button_release(self, _event: tk.Event) -> None:
        if self._capture_hold_source != "button":
            return
        if self._burst_active:
            self._suppress_capture_click = True
            self._stop_burst()
            return
        self._cancel_job("_burst_hold_job")
        self._capture_hold_source = None

    def _on_capture_click(self) -> None:
        if self._countdown_remaining is not None:
            self._cancel_countdown()
            return
        if self._suppress_capture_click:
            self._suppress_capture_click = False
            return
        if (
            self._closing
            or self._worker_state != "running"
            or self._capture_pending
            or self._burst_active
            or self._capture_hold_source is not None
        ):
            return
        self._request_single_capture()

    def _request_capture(self) -> bool:
        if self._closing or self._worker_state != "running" or self._capture_pending:
            return False
        self._capture_pending = True
        self._capture_event.set()
        self._sync_capture_button()
        self._set_hint("正在保存当前画面…")
        return True

    def _handle_photo_saved(self, event: dict[str, Any]) -> None:
        self._capture_pending = False
        if self._closing:
            return
        path = Path(str(event.get("path", "")))
        self._photo_count += 1
        self._last_photo_path = path
        try:
            width = int(event.get("width", 0) or 0)
            height = int(event.get("height", 0) or 0)
        except (TypeError, ValueError):
            width = 0
            height = 0
        self._m2_tracker.record_photo(path, width=width, height=height)
        self._refresh_recent_photos()
        self._shutter_sound.play()
        self._trigger_capture_flash()
        if self._burst_active:
            self._burst_count += 1
            self._sync_capture_button()
            self._set_status(f"连拍中 · {self._burst_count} 张", "warning")
            self._set_hint(f"连拍中：已拍 {self._burst_count} 张，松开结束")
            if self._burst_stopping:
                self._complete_burst()
            else:
                self._schedule_next_burst_capture()
            return
        self._sync_capture_button()
        self._set_status("预览中", "ok")
        resolution = f"{width}×{height}，" if width > 0 and height > 0 else ""
        self._set_hint(
            f"照片已保存（{resolution}第 {self._photo_count} 张）：{path.name}",
            timeout_ms=4500,
        )

    def _trigger_capture_flash(self) -> None:
        if self._closing:
            return
        self._cancel_job("_flash_job")
        if self._last_preview_image is None:
            base = Image.new("RGB", self._preview_size, PREVIEW_BG)
        else:
            base = self._last_preview_image.copy()
        self._flash_base_image = base
        self._flash_white_image = Image.new("RGB", base.size, (255, 255, 255))
        self._flash_index = 0
        self._flash_active = True
        self._draw_flash_step()

    def _draw_flash_step(self) -> None:
        self._flash_job = None
        base = self._flash_base_image
        white = self._flash_white_image
        if self._closing or base is None or white is None:
            self._flash_active = False
            return
        alpha = FLASH_ALPHAS[self._flash_index]
        frame = Image.blend(base, white, alpha)
        self._photo = ImageTk.PhotoImage(frame)
        self.preview_label.configure(image=self._photo, text="")
        self._flash_index += 1
        try:
            if self._flash_index < len(FLASH_ALPHAS):
                self._flash_job = self.root.after(FLASH_STEP_MS, self._draw_flash_step)
            else:
                self._flash_job = self.root.after(FLASH_STEP_MS, self._finish_capture_flash)
        except tk.TclError:
            self._flash_active = False

    def _finish_capture_flash(self) -> None:
        self._flash_job = None
        self._flash_active = False
        self._flash_base_image = None
        self._flash_white_image = None
        if self._closing or self._last_preview_photo is None:
            return
        self._photo = self._last_preview_photo
        self.preview_label.configure(image=self._photo, text="")

    def _handle_photo_failed(self, event: dict[str, Any]) -> None:
        was_burst = self._burst_active
        self._capture_pending = False
        self._m2_tracker.record_capture_failure()
        if was_burst:
            saved_before_failure = self._abort_burst()
        else:
            saved_before_failure = self._burst_count
            self._cancel_job("_burst_hold_job")
            self._capture_hold_source = None
        if self._closing:
            return
        self._sync_capture_button()
        message = str(event.get("message", "照片保存失败。"))
        if self._worker_state == "running":
            self._set_status("预览中", "ok")
        if was_burst and saved_before_failure > 0:
            self._set_hint(
                f"连拍已停止：已保存 {saved_before_failure} 张；保存失败：{message}"
            )
        else:
            self._set_hint(f"保存失败：{message}")
        self._show_action_error("拍照保存失败", message)

    def _open_photos_folder(self) -> None:
        try:
            directory = self._photo_store.ensure_directory()
            if os.name == "nt":
                os.startfile(str(directory))
            else:
                import webbrowser

                webbrowser.open(directory.resolve().as_uri())
        except Exception as exc:
            self._show_action_error("无法打开照片文件夹", describe_failure(exc))

    def _poll_preview(self) -> None:
        self._poll_preview_job = None
        item = self._mailbox.take()
        if item is not None and not self._closing:
            frame, meta = item
            self._update_preview_display(frame)
            face_count = int(meta.get("face_count", 0))
            if face_count > 0:
                self.face_var.set(f"人脸：检测到 {face_count} 人")
            else:
                self.face_var.set("人脸：未检测到")
            self.subject_var.set(
                "人物：已分割" if meta.get("subject_present") else "人物：未识别"
            )
            self.fps_var.set(
                f"实时性能：{float(meta.get('fps', 0.0)):.1f} FPS · "
                f"{float(meta.get('average_ms', 0.0)):.0f} ms"
            )
        if not self._closing:
            try:
                self._poll_preview_job = self.root.after(30, self._poll_preview)
            except tk.TclError:
                pass

    def _update_preview_display(
        self,
        frame_bgr: np.ndarray,
        *,
        force: bool = False,
    ) -> None:
        if self._closing:
            return
        width, height = self._preview_size
        interpolation = (
            cv2.INTER_AREA if width <= frame_bgr.shape[1] else cv2.INTER_LINEAR
        )
        preview = cv2.resize(frame_bgr, (width, height), interpolation=interpolation)
        rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
        preview_image = Image.fromarray(rgb)
        preview_photo = ImageTk.PhotoImage(preview_image)
        self._last_preview_frame = frame_bgr
        self._last_preview_image = preview_image
        self._last_preview_photo = preview_photo
        self._placeholder_text = None
        if force or not self._flash_active:
            self._photo = preview_photo
            self.preview_label.configure(image=self._photo, text="")

    def _show_photo_preview(self, path: Path) -> None:
        if self._closing:
            return
        if self._photo_preview_window is not None:
            self._close_photo_preview()
        if self._collage_window is not None:
            self._close_collage_window()
        path = Path(path)
        try:
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
        except (OSError, ValueError) as exc:
            self._show_action_error(
                "无法打开照片",
                f"照片文件无法读取：{path.name}\n{exc}",
            )
            return

        if self._capture_hold_source is not None or self._burst_active:
            self._stop_burst()
        if self._countdown_remaining is not None:
            self._cancel_countdown()
        work_left, work_top, work_right, work_bottom = get_screen_work_area(
            self.root
        )
        work_width = max(1, work_right - work_left)
        work_height = max(1, work_bottom - work_top)
        margin = self._s(12)
        window_chrome = 44
        horizontal_padding = self._s(28)
        header_height = self._s(56)
        footer_height = self._s(54)
        max_image_width = max(1, work_width - 2 * margin - horizontal_padding)
        max_image_height = max(
            1,
            work_height
            - 2 * margin
            - header_height
            - footer_height
            - self._s(18)
            - window_chrome,
        )
        fit_scale = min(
            1.0,
            max_image_width / max(1, image.width),
            max_image_height / max(1, image.height),
        )
        display_width = max(1, int(round(image.width * fit_scale)))
        display_height = max(1, int(round(image.height * fit_scale)))
        display_image = (
            image.resize((display_width, display_height), Image.Resampling.LANCZOS)
            if (display_width, display_height) != image.size
            else image
        )
        preview_photo = ImageTk.PhotoImage(display_image)
        window_width = display_width + horizontal_padding
        window_height = header_height + display_height + footer_height

        try:
            window = tk.Toplevel(self.root)
            window.withdraw()
            self._photo_preview_window = window
            self._photo_preview_photo = preview_photo
            self._photo_preview_path = path
            window.title(f"照片预览 - {path.name}")
            window.configure(bg=PREVIEW_BG)
            window.resizable(False, False)
            window.transient(self.root)
            window.protocol("WM_DELETE_WINDOW", self._close_photo_preview)

            header = tk.Frame(window, bg=PANEL_COLOR, height=header_height)
            header.pack(fill=tk.X)
            header.pack_propagate(False)
            tk.Label(
                header,
                text=path.name,
                bg=PANEL_COLOR,
                fg=INK_COLOR,
                font=_font(11, "bold"),
                anchor="w",
            ).pack(fill=tk.X, padx=self._s(14), pady=(self._s(7), 0))
            tk.Label(
                header,
                text=f"{image.width} × {image.height} px",
                bg=PANEL_COLOR,
                fg=MUTED_COLOR,
                font=_font(9),
                anchor="w",
            ).pack(fill=tk.X, padx=self._s(14), pady=(self._s(1), 0))

            image_frame = tk.Frame(
                window,
                width=display_width,
                height=display_height,
                bg=PREVIEW_BG,
            )
            image_frame.pack(fill=tk.BOTH)
            image_frame.pack_propagate(False)
            tk.Label(
                image_frame,
                image=preview_photo,
                bg=PREVIEW_BG,
                bd=0,
            ).pack(fill=tk.BOTH, expand=True)

            footer = tk.Frame(window, bg=PANEL_COLOR, height=footer_height)
            footer.pack(fill=tk.X)
            footer.pack_propagate(False)
            tk.Button(
                footer,
                text="关闭",
                command=self._close_photo_preview,
                bg="#FFFFFF",
                fg=INK_COLOR,
                activebackground="#E3EBE6",
                activeforeground=INK_COLOR,
                relief=tk.SOLID,
                bd=1,
                padx=self._s(16),
                pady=self._s(7),
                cursor="hand2",
                takefocus=0,
                font=_font(10, "bold"),
            ).pack(side=tk.RIGHT, padx=(0, self._s(14)), pady=self._s(9))
            tk.Button(
                footer,
                text="制作拼贴",
                command=lambda value=path: self._open_collage_window(value),
                bg=PRIMARY_COLOR,
                fg="#FFFFFF",
                activebackground=PRIMARY_ACTIVE,
                activeforeground="#FFFFFF",
                relief=tk.FLAT,
                bd=0,
                padx=self._s(18),
                pady=self._s(7),
                cursor="hand2",
                takefocus=0,
                font=_font(10, "bold"),
            ).pack(side=tk.RIGHT, padx=(0, self._s(8)), pady=self._s(9))

            desired_x = self.root.winfo_rootx() + (
                self.root.winfo_width() - window_width
            ) // 2
            desired_y = self.root.winfo_rooty() + (
                self.root.winfo_height() - window_height
            ) // 2
            x = max(
                work_left + margin,
                min(desired_x, work_right - window_width - margin),
            )
            y = max(
                work_top + margin,
                min(
                    desired_y,
                    work_bottom - window_height - window_chrome - margin,
                ),
            )
            window.geometry(f"{window_width}x{window_height}+{x}+{y}")

            def close_on_escape(_event: tk.Event) -> str:
                self._close_photo_preview()
                return "break"

            window.bind("<Escape>", close_on_escape)
            window.update_idletasks()
            window.deiconify()
            window.grab_set()
            window.focus_force()
        except tk.TclError as exc:
            self._close_photo_preview()
            self._show_action_error("无法打开照片", f"照片预览窗口创建失败：{exc}")

    def _close_photo_preview(self) -> None:
        window = self._photo_preview_window
        self._photo_preview_window = None
        self._photo_preview_photo = None
        self._photo_preview_path = None
        if window is not None:
            try:
                window.grab_release()
                window.destroy()
            except tk.TclError:
                pass
        if not self._closing:
            try:
                self.root.focus_force()
            except tk.TclError:
                pass

    def _load_collage_image(self, path: Path) -> Image.Image:
        source_path = Path(path)
        cached = self._collage_image_cache.get(source_path)
        if cached is not None:
            return cached
        try:
            with Image.open(source_path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
        except (OSError, ValueError) as exc:
            raise OSError(f"无法读取图片 {source_path.name}：{exc}") from exc
        self._collage_image_cache[source_path] = image
        return image

    def _open_collage_window(self, path: Path | None = None) -> None:
        if self._closing:
            return
        initial_path: Path | None = None
        initial_image: Image.Image | None = None
        if path is not None:
            initial_path = Path(path)
            try:
                initial_image = self._load_collage_image(initial_path)
            except (OSError, ValueError) as exc:
                self._show_action_error(
                    "无法制作拼贴",
                    f"照片文件无法读取：{initial_path.name}\n{exc}",
                )
                return

        if self._capture_hold_source is not None or self._burst_active:
            self._stop_burst()
        if self._countdown_remaining is not None:
            self._cancel_countdown()
        if self._photo_preview_window is not None:
            self._close_photo_preview()
        if self._collage_window is not None:
            self._close_collage_window()

        work_left, work_top, work_right, work_bottom = get_screen_work_area(
            self.root
        )
        work_width = max(1, work_right - work_left)
        work_height = max(1, work_bottom - work_top)
        margin = self._s(12)
        header_height = self._s(60)
        panel_width = self._s(COLLAGE_PANEL_WIDTH)
        window_width = min(
            self._s(COLLAGE_WINDOW_WIDTH),
            max(self._s(760), work_width - 2 * margin),
        )
        window_height = min(
            self._s(COLLAGE_WINDOW_HEIGHT),
            max(self._s(520), work_height - 2 * margin - COLLAGE_WINDOW_CHROME),
        )
        window_width = max(window_width, panel_width + self._s(360))
        content_height = max(1, window_height - header_height - 1)
        preview_area_size = (max(1, window_width - panel_width), content_height)

        try:
            window = tk.Toplevel(self.root)
        except tk.TclError as exc:
            self._show_action_error("无法制作拼贴", f"拼贴编辑窗口创建失败：{exc}")
            return

        window.withdraw()
        window_title = (f"趣味拼贴 - {initial_path.name}" if initial_path else "趣味拼贴 - 多照片拼贴")
        window.title(window_title)
        window.configure(bg=PANEL_COLOR)
        window.resizable(False, False)
        window.transient(self.root)
        window.protocol("WM_DELETE_WINDOW", self._close_collage_window)
        self._collage_window = window
        self._collage_template_id = COLLAGE_TEMPLATES[0].id
        self._collage_slot_paths = [None] * MAX_COLLAGE_SLOTS
        self._collage_slot_images = [None] * MAX_COLLAGE_SLOTS
        self._collage_image_cache = {}
        self._collage_selected_slot = 0
        self._collage_views = {
            template.id: [CollageView() for _ in template.openings]
            for template in COLLAGE_TEMPLATES
        }
        filled_count = 0
        if initial_path is not None and initial_image is not None:
            self._collage_image_cache[initial_path] = initial_image
            self._collage_slot_paths[0] = initial_path
            self._collage_slot_images[0] = initial_image
            filled_count = 1
            title_detail = f"{initial_path.name} · 已放入第 1 格，请选择其余槽位"
        else:
            for recent_path in self._photo_store.list_photos(limit=MAX_COLLAGE_SLOTS):
                try:
                    recent_image = self._load_collage_image(recent_path)
                except (OSError, ValueError):
                    continue
                if filled_count >= MAX_COLLAGE_SLOTS:
                    break
                self._collage_slot_paths[filled_count] = recent_path
                self._collage_slot_images[filled_count] = recent_image
                filled_count += 1
            title_detail = (
                f"已自动填入 {filled_count} 张最近照片 · 点击槽位后单独调整"
                if filled_count
                else "逐槽选图 · 点击左侧槽位后单独拖动与缩放"
            )

        self._collage_source_path = self._collage_slot_paths[0]
        self._collage_source_image = self._collage_slot_images[0]
        self._collage_preview_area_size = preview_area_size
        self._collage_display_scale = 1.0
        self._collage_display_size = (1, 1)
        self._collage_preview_item = None
        self._collage_preview_photo = None
        self._collage_template_cards = {}
        self._collage_template_thumbnails = []
        self._collage_photo_choice_thumbnails = []
        self._collage_photo_choices = []
        self._collage_photo_choice_entries = {}
        self._collage_drag_start = None
        self._collage_syncing_zoom = False
        self._last_collage_path = None
        self._collage_zoom_var = None
        self._collage_zoom_percent_var = None
        self._collage_zoom_scale = None
        self._collage_zoom_in_button = None
        self._collage_zoom_out_button = None
        self._collage_status_var = None
        self._collage_save_button = None
        self._collage_open_folder_button = None
        self._collage_slot_var = None
        self._collage_local_photo_button = None
        self._collage_preview_canvas = None
        self._collage_panel_canvas = None
        self._collage_panel_scrollbar = None
        self._collage_panel_inner = None
        self._collage_panel_window_id = None

        try:
            self._build_collage_window(
                window,
                title_detail=title_detail,
                header_height=header_height,
                panel_width=panel_width,
                preview_area_size=preview_area_size,
            )
        except (tk.TclError, OSError, ValueError) as exc:
            self._close_collage_window()
            self._show_action_error("无法制作拼贴", f"拼贴编辑窗口创建失败：{exc}")
            return

        desired_x = self.root.winfo_rootx() + (
            self.root.winfo_width() - window_width
        ) // 2
        desired_y = self.root.winfo_rooty() + (
            self.root.winfo_height() - window_height
        ) // 2
        x = max(
            work_left + margin,
            min(desired_x, work_right - window_width - margin),
        )
        y = max(
            work_top + margin,
            min(
                desired_y,
                work_bottom - window_height - COLLAGE_WINDOW_CHROME - margin,
            ),
        )

        def close_on_escape(_event: tk.Event) -> str:
            self._close_collage_window()
            return "break"

        try:
            window.bind("<Escape>", close_on_escape)
            window.geometry(f"{window_width}x{window_height}+{x}+{y}")
            window.update_idletasks()
            window.deiconify()
            window.grab_set()
            window.focus_force()
        except tk.TclError as exc:
            self._close_collage_window()
            self._show_action_error("无法制作拼贴", f"拼贴编辑窗口显示失败：{exc}")

    def _build_collage_window(
        self,
        window: tk.Toplevel,
        *,
        title_detail: str,
        header_height: int,
        panel_width: int,
        preview_area_size: tuple[int, int],
    ) -> None:
        header = tk.Frame(window, bg=PANEL_COLOR, height=header_height)
        header.pack(fill=tk.X)
        header.pack_propagate(False)
        title_group = tk.Frame(header, bg=PANEL_COLOR)
        title_group.pack(side=tk.LEFT, padx=(self._s(18), 0), pady=self._s(8))
        tk.Label(
            title_group,
            text="照片拼贴",
            bg=PANEL_COLOR,
            fg=INK_COLOR,
            font=_font(14, "bold"),
            anchor="w",
        ).pack(anchor="w")
        tk.Label(
            title_group,
            text=title_detail,
            bg=PANEL_COLOR,
            fg=MUTED_COLOR,
            font=_font(9),
            anchor="w",
        ).pack(anchor="w", pady=(self._s(1), 0))
        tk.Button(
            header,
            text="关闭",
            command=self._close_collage_window,
            bg="#FFFFFF",
            fg=INK_COLOR,
            activebackground="#E3EBE6",
            activeforeground=INK_COLOR,
            relief=tk.SOLID,
            bd=1,
            padx=self._s(14),
            pady=self._s(7),
            cursor="hand2",
            takefocus=0,
            font=_font(10, "bold"),
        ).pack(side=tk.RIGHT, padx=self._s(18), pady=self._s(11))
        tk.Frame(window, height=1, bg=LINE_COLOR).pack(fill=tk.X)

        body = tk.Frame(window, bg=PANEL_COLOR)
        body.pack(fill=tk.BOTH, expand=True)
        preview_width, preview_height = preview_area_size
        preview_area = tk.Frame(
            body,
            bg=PREVIEW_BG,
            width=preview_width,
            height=preview_height,
            highlightthickness=0,
        )
        preview_area.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        preview_area.pack_propagate(False)
        canvas = tk.Canvas(
            preview_area,
            bg=PREVIEW_BG,
            highlightthickness=0,
            bd=0,
            cursor="fleur",
        )
        canvas.pack(fill=tk.BOTH, expand=True)
        self._collage_preview_canvas = canvas
        canvas.bind("<ButtonPress-1>", self._on_collage_drag_start)
        canvas.bind("<B1-Motion>", self._on_collage_drag_motion)
        canvas.bind("<ButtonRelease-1>", self._on_collage_drag_end)
        canvas.bind("<MouseWheel>", self._on_collage_mouse_wheel)

        panel = tk.Frame(
            body,
            bg=PANEL_COLOR,
            width=panel_width,
            highlightthickness=1,
            highlightbackground=LINE_COLOR,
        )
        panel.pack(side=tk.RIGHT, fill=tk.Y)
        panel.pack_propagate(False)
        footer = tk.Frame(panel, bg=PANEL_COLOR)
        footer.pack(side=tk.BOTTOM, fill=tk.X, padx=self._s(16), pady=(self._s(8), self._s(12)))

        scroll_host = tk.Frame(panel, bg=PANEL_COLOR)
        scroll_host.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        panel_canvas = tk.Canvas(
            scroll_host,
            bg=PANEL_COLOR,
            highlightthickness=0,
            bd=0,
        )
        panel_scrollbar = tk.Scrollbar(
            scroll_host,
            orient=tk.VERTICAL,
            command=panel_canvas.yview,
        )
        panel_canvas.configure(yscrollcommand=panel_scrollbar.set)
        panel_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        panel_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self._collage_panel_canvas = panel_canvas
        self._collage_panel_scrollbar = panel_scrollbar

        inner = tk.Frame(panel_canvas, bg=PANEL_COLOR)
        self._collage_panel_inner = inner
        panel_padding = self._s(16)
        self._collage_panel_window_id = panel_canvas.create_window(
            (panel_padding, self._s(12)),
            window=inner,
            anchor="nw",
        )

        def update_scrollregion(_event: tk.Event) -> None:
            panel_canvas.configure(scrollregion=panel_canvas.bbox("all"))

        def resize_inner(event: tk.Event) -> None:
            width = max(1, int(event.width) - 2 * panel_padding)
            panel_canvas.itemconfigure(self._collage_panel_window_id, width=width)

        inner.bind("<Configure>", update_scrollregion)
        panel_canvas.bind("<Configure>", resize_inner)
        panel_canvas.bind("<MouseWheel>", self._on_collage_panel_mouse_wheel)
        inner_width = max(self._s(150), panel_width - self._s(54))

        def add_separator() -> None:
            tk.Frame(inner, height=1, bg=LINE_COLOR).pack(
                fill=tk.X,
                pady=self._s(11),
            )

        tk.Label(
            inner,
            text="选择模板",
            bg=PANEL_COLOR,
            fg=INK_COLOR,
            font=_font(10, "bold"),
            anchor="w",
        ).pack(fill=tk.X)
        cards = tk.Frame(inner, bg=PANEL_COLOR)
        cards.pack(fill=tk.X, pady=(self._s(6), 0))
        gap = self._s(6)
        card_width = max(
            self._s(64),
            (inner_width - 2 * gap) // len(COLLAGE_TEMPLATES),
        )
        for index, template in enumerate(COLLAGE_TEMPLATES):
            card = tk.Frame(
                cards,
                width=card_width,
                height=self._s(112),
                bg=CARD_BG,
                highlightthickness=2,
                highlightbackground=LINE_COLOR,
                cursor="hand2",
            )
            card.pack(
                side=tk.LEFT,
                padx=(0, gap if index < len(COLLAGE_TEMPLATES) - 1 else 0),
            )
            card.pack_propagate(False)
            thumbnail = self._make_collage_template_thumbnail(
                template,
                (max(self._s(32), card_width - self._s(16)), self._s(78)),
            )
            image_label = tk.Label(
                card,
                image=thumbnail,
                bg=CARD_BG,
                bd=0,
                cursor="hand2",
            )
            image_label.pack(anchor="center", pady=(self._s(6), self._s(2)))
            name_label = tk.Label(
                card,
                text=template.name,
                bg=CARD_BG,
                fg=INK_COLOR,
                font=_font(8, "bold"),
                cursor="hand2",
            )
            name_label.pack(anchor="center")
            for widget in (card, image_label, name_label):
                widget.bind(
                    "<Button-1>",
                    lambda _event, template_id=template.id: self._select_collage_template(
                        template_id
                    ),
                )
            self._collage_template_cards[template.id] = {
                "card": card,
                "widgets": (card, image_label, name_label),
                "name": name_label,
            }

        add_separator()
        tk.Label(
            inner,
            text="槽位照片",
            bg=PANEL_COLOR,
            fg=INK_COLOR,
            font=_font(10, "bold"),
            anchor="w",
        ).pack(fill=tk.X)
        self._collage_slot_var = tk.StringVar(
            master=window,
            value="当前槽位：第 1 格 · 未选择照片",
        )
        slot_label = tk.Label(
            inner,
            textvariable=self._collage_slot_var,
            bg=PANEL_COLOR,
            fg=PRIMARY_COLOR,
            font=_font(9, "bold"),
            justify="left",
            anchor="w",
            wraplength=max(self._s(140), inner_width - self._s(4)),
        )
        slot_label.pack(fill=tk.X, pady=(self._s(5), 0))
        tk.Label(
            inner,
            text="先点预览中的槽位，再点照片替换该格；每格可独立拖动和缩放。",
            bg=PANEL_COLOR,
            fg=MUTED_COLOR,
            font=_font(8),
            justify="left",
            anchor="w",
            wraplength=max(self._s(140), inner_width - self._s(4)),
        ).pack(fill=tk.X, pady=(self._s(3), self._s(7)))
        self._build_collage_photo_choices(inner, window, inner_width)
        self._collage_local_photo_button = tk.Button(
            inner,
            text="选择本地图片…",
            command=self._choose_collage_local_photo,
            bg="#FFFFFF",
            fg=INK_COLOR,
            activebackground="#E3EBE6",
            activeforeground=INK_COLOR,
            relief=tk.SOLID,
            bd=1,
            padx=self._s(12),
            pady=self._s(6),
            cursor="hand2",
            takefocus=0,
            font=_font(9, "bold"),
        )
        self._collage_local_photo_button.pack(fill=tk.X, pady=(self._s(7), 0))

        add_separator()

        add_separator()
        zoom_header = tk.Frame(inner, bg=PANEL_COLOR)
        zoom_header.pack(fill=tk.X)
        tk.Label(
            zoom_header,
            text="照片缩放",
            bg=PANEL_COLOR,
            fg=INK_COLOR,
            font=_font(10, "bold"),
            anchor="w",
        ).pack(side=tk.LEFT)
        self._collage_zoom_percent_var = tk.StringVar(master=window, value="100%")
        tk.Label(
            zoom_header,
            textvariable=self._collage_zoom_percent_var,
            bg=PANEL_COLOR,
            fg=PRIMARY_COLOR,
            font=_font(10, "bold"),
            anchor="e",
        ).pack(side=tk.RIGHT)

        controls = tk.Frame(inner, bg=PANEL_COLOR)
        controls.pack(fill=tk.X, pady=(self._s(7), 0))
        control_style = dict(
            bg=CARD_BG,
            fg=INK_COLOR,
            activebackground="#E3EBE6",
            activeforeground=INK_COLOR,
            disabledforeground="#A7B2AD",
            relief=tk.SOLID,
            bd=1,
            cursor="hand2",
            takefocus=0,
            font=_font(9, "bold"),
            pady=self._s(6),
        )
        self._collage_zoom_out_button = tk.Button(
            controls,
            text="缩小",
            command=lambda: self._zoom_collage(-1),
            padx=self._s(10),
            **control_style,
        )
        self._collage_zoom_out_button.pack(side=tk.LEFT)
        self._collage_zoom_in_button = tk.Button(
            controls,
            text="放大",
            command=lambda: self._zoom_collage(1),
            padx=self._s(10),
            **control_style,
        )
        self._collage_zoom_in_button.pack(side=tk.LEFT, padx=(self._s(5), 0))
        tk.Button(
            controls,
            text="重置",
            command=self._reset_collage_view,
            padx=self._s(10),
            **control_style,
        ).pack(side=tk.RIGHT)

        self._collage_zoom_var = tk.DoubleVar(master=window, value=MIN_ZOOM * 100.0)
        self._collage_zoom_scale = tk.Scale(
            inner,
            from_=MIN_ZOOM * 100.0,
            to=MAX_ZOOM * 100.0,
            orient=tk.HORIZONTAL,
            resolution=COLLAGE_ZOOM_RESOLUTION,
            showvalue=False,
            variable=self._collage_zoom_var,
            command=self._on_collage_zoom_scale,
            bg=PANEL_COLOR,
            fg=MUTED_COLOR,
            troughcolor="#DCE6E1",
            activebackground=PRIMARY_COLOR,
            highlightthickness=0,
            bd=0,
            sliderrelief=tk.FLAT,
            length=inner_width,
            sliderlength=self._s(14),
            width=self._s(8),
            cursor="hand2",
        )
        self._collage_zoom_scale.pack(fill=tk.X, pady=(self._s(4), 0))
        tk.Label(
            inner,
            text="在左侧照片上按住拖动可取景，滚轮或滑杆可缩放。",
            bg=PANEL_COLOR,
            fg=MUTED_COLOR,
            font=_font(8),
            justify="left",
            anchor="w",
            bd=0,
            wraplength=max(self._s(150), inner_width - self._s(4)),
        ).pack(fill=tk.X, pady=(self._s(3), 0))

        self._collage_status_var = tk.StringVar(
            master=window,
            value="调整好取景后，点击“保存拼贴”。",
        )
        tk.Label(
            footer,
            textvariable=self._collage_status_var,
            bg=PANEL_COLOR,
            fg=MUTED_COLOR,
            font=_font(9),
            justify="left",
            anchor="w",
            bd=0,
            wraplength=max(self._s(150), inner_width - self._s(4)),
        ).pack(fill=tk.X, pady=(0, self._s(8)))
        self._collage_save_button = tk.Button(
            footer,
            text="保存拼贴",
            command=self._save_collage,
            bg=PRIMARY_COLOR,
            fg="#FFFFFF",
            activebackground=PRIMARY_ACTIVE,
            activeforeground="#FFFFFF",
            relief=tk.FLAT,
            bd=0,
            padx=self._s(16),
            pady=self._s(9),
            cursor="hand2",
            takefocus=0,
            font=_font(11, "bold"),
        )
        self._collage_save_button.pack(fill=tk.X)
        self._collage_open_folder_button = tk.Button(
            footer,
            text="打开拼贴文件夹",
            command=self._open_collages_folder,
            bg="#FFFFFF",
            fg=INK_COLOR,
            activebackground="#E3EBE6",
            activeforeground=INK_COLOR,
            relief=tk.SOLID,
            bd=1,
            padx=self._s(14),
            pady=self._s(7),
            cursor="hand2",
            takefocus=0,
            font=_font(9, "bold"),
        )
        self._collage_open_folder_button.pack(fill=tk.X, pady=(self._s(7), 0))

        self._apply_collage_template_layout()
        self._sync_collage_controls()
        self._render_collage_preview(raise_errors=True)

    def _make_collage_template_thumbnail(
        self,
        template: CollageTemplate,
        size: tuple[int, int],
    ) -> ImageTk.PhotoImage:
        box_width = max(1, int(size[0]))
        box_height = max(1, int(size[1]))
        try:
            with Image.open(template.path) as source:
                template_image = source.convert("RGBA")
        except (OSError, ValueError) as exc:
            raise OSError(f"无法读取拼贴模板 {template.path.name}：{exc}") from exc
        background = Image.new(
            "RGBA",
            template_image.size,
            (242, 245, 243, 255),
        )
        preview = Image.alpha_composite(background, template_image).convert("RGB")
        preview.thumbnail((box_width, box_height), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (box_width, box_height), (242, 245, 243))
        canvas.paste(
            preview,
            (
                (box_width - preview.width) // 2,
                (box_height - preview.height) // 2,
            ),
        )
        photo = ImageTk.PhotoImage(canvas)
        self._collage_template_thumbnails.append(photo)
        return photo

    def _build_collage_photo_choices(
        self,
        parent: tk.Widget,
        window: tk.Toplevel,
        inner_width: int,
    ) -> None:
        grid = tk.Frame(parent, bg=PANEL_COLOR)
        grid.pack(fill=tk.X)
        gap = self._s(7)
        cell_width = max(self._s(68), (inner_width - gap) // 2)
        thumb_height = max(self._s(44), int(cell_width * 0.56))
        cell_height = thumb_height + self._s(23)
        recent_paths = self._photo_store.list_photos(limit=8)
        for path in recent_paths:
            try:
                thumbnail = self._make_collage_photo_choice_thumbnail(
                    path,
                    (max(self._s(40), cell_width - self._s(6)), thumb_height),
                )
            except (OSError, ValueError):
                continue
            index = len(self._collage_photo_choices)
            row, column = divmod(index, 2)
            cell = tk.Frame(
                grid,
                width=cell_width,
                height=cell_height,
                bg=CARD_BG,
                highlightthickness=2,
                highlightbackground=LINE_COLOR,
                cursor="hand2",
            )
            cell.grid(
                row=row,
                column=column,
                padx=(0, gap if column == 0 else 0),
                pady=(0, gap),
                sticky="nsew",
            )
            cell.grid_propagate(False)
            grid.grid_columnconfigure(column, weight=1)
            button = tk.Button(
                cell,
                image=thumbnail,
                command=lambda selected=path: self._assign_collage_photo(selected),
                bg=CARD_BG,
                activebackground=CARD_BG,
                relief=tk.FLAT,
                bd=0,
                highlightthickness=0,
                padx=0,
                pady=0,
                cursor="hand2",
                takefocus=0,
            )
            button.pack(pady=(self._s(3), 0))
            display_name = path.name if len(path.name) <= 20 else path.stem[:17] + "…"
            label = tk.Label(
                cell,
                text=display_name,
                bg=CARD_BG,
                fg=MUTED_COLOR,
                font=_font(8),
                cursor="hand2",
            )
            label.pack(pady=(self._s(1), 0))
            for widget in (cell, button, label):
                widget.bind(
                    "<MouseWheel>",
                    self._on_collage_panel_mouse_wheel,
                    add="+",
                )
            label.bind(
                "<Button-1>",
                lambda _event, selected=path: self._assign_collage_photo(selected),
            )
            self._collage_photo_choices.append(path)
            self._collage_photo_choice_entries[path] = {
                "cell": cell,
                "button": button,
                "label": label,
            }
        if not self._collage_photo_choices:
            tk.Label(
                grid,
                text="暂无已拍照片，可点下方“选择本地图片”。",
                bg=PANEL_COLOR,
                fg=MUTED_COLOR,
                font=_font(8),
                justify="left",
                anchor="w",
                wraplength=max(self._s(140), inner_width - self._s(4)),
            ).pack(fill=tk.X)

    def _make_collage_photo_choice_thumbnail(
        self,
        path: Path,
        size: tuple[int, int],
    ) -> ImageTk.PhotoImage:
        box_width = max(1, int(size[0]))
        box_height = max(1, int(size[1]))
        try:
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
        except (OSError, ValueError) as exc:
            raise OSError(f"无法读取图片 {Path(path).name}：{exc}") from exc
        image.thumbnail((box_width, box_height), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (box_width, box_height), (219, 228, 223))
        canvas.paste(
            image,
            (
                (box_width - image.width) // 2,
                (box_height - image.height) // 2,
            ),
        )
        photo = ImageTk.PhotoImage(canvas)
        self._collage_photo_choice_thumbnails.append(photo)
        return photo


    def _collage_views_for(self, template_id: str) -> list[CollageView]:
        template = get_collage_template(template_id)
        views = self._collage_views.get(template_id)
        if not isinstance(views, list) or len(views) != len(template.openings):
            views = [CollageView() for _ in template.openings]
            self._collage_views[template_id] = views
        return views

    def _current_collage_slot(self) -> int:
        template = get_collage_template(self._collage_template_id)
        maximum = max(0, len(template.openings) - 1)
        self._collage_selected_slot = min(maximum, max(0, self._collage_selected_slot))
        return self._collage_selected_slot

    def _current_collage_view(self) -> CollageView:
        views = self._collage_views_for(self._collage_template_id)
        return views[self._current_collage_slot()]

    def _current_collage_image(self) -> Image.Image | None:
        slot = self._current_collage_slot()
        if slot >= len(self._collage_slot_images):
            return None
        return self._collage_slot_images[slot]

    def _apply_collage_template_layout(self) -> None:
        template = get_collage_template(self._collage_template_id)
        area_width, area_height = self._collage_preview_area_size
        padding = self._s(18)
        available_width = max(1, area_width - 2 * padding)
        available_height = max(1, area_height - 2 * padding)
        template_width, template_height = template.size
        scale = min(
            available_width / max(1, template_width),
            available_height / max(1, template_height),
        )
        scale = max(0.05, scale)
        self._collage_display_scale = scale
        self._collage_display_size = (
            max(1, int(round(template_width * scale))),
            max(1, int(round(template_height * scale))),
        )

    def _sync_collage_controls(self) -> None:
        if self._collage_window is None:
            return
        template = get_collage_template(self._collage_template_id)
        slot = self._current_collage_slot()
        views = self._collage_views_for(self._collage_template_id)
        source = self._current_collage_image()
        view = views[slot]
        if source is not None:
            view = clamp_opening_view(view, source.size, template.openings[slot])
            views[slot] = view
        if self._collage_zoom_percent_var is not None:
            self._collage_zoom_percent_var.set(f"{int(round(view.zoom * 100))}%")
        self._collage_syncing_zoom = True
        try:
            if self._collage_zoom_var is not None:
                self._collage_zoom_var.set(view.zoom * 100.0)
        finally:
            self._collage_syncing_zoom = False
        has_photo = source is not None
        if self._collage_zoom_scale is not None:
            self._collage_zoom_scale.configure(
                state=tk.NORMAL if has_photo else tk.DISABLED
            )
        if self._collage_zoom_in_button is not None:
            self._collage_zoom_in_button.configure(
                state=(
                    tk.DISABLED
                    if not has_photo or view.zoom >= MAX_ZOOM - 1e-6
                    else tk.NORMAL
                )
            )
        if self._collage_zoom_out_button is not None:
            self._collage_zoom_out_button.configure(
                state=(
                    tk.DISABLED
                    if not has_photo or view.zoom <= MIN_ZOOM + 1e-6
                    else tk.NORMAL
                )
            )
        for template_id, card_info in self._collage_template_cards.items():
            selected = template_id == self._collage_template_id
            background = "#E6F0EC" if selected else CARD_BG
            border = PRIMARY_COLOR if selected else LINE_COLOR
            card = card_info["card"]
            try:
                card.configure(bg=background, highlightbackground=border)
                for widget in card_info["widgets"]:
                    if widget is not card:
                        widget.configure(bg=background)
                card_info["name"].configure(
                    fg=PRIMARY_COLOR if selected else INK_COLOR
                )
            except tk.TclError:
                pass
        if self._collage_slot_var is not None:
            selected_path = (
                self._collage_slot_paths[slot] if slot < len(self._collage_slot_paths) else None
            )
            detail = selected_path.name if selected_path is not None else "未选择照片"
            self._collage_slot_var.set(f"当前槽位：第 {slot + 1} 格 · {detail}")
            for path, entry in self._collage_photo_choice_entries.items():
                chosen = path == selected_path
                background = "#E6F0EC" if chosen else CARD_BG
                border = PRIMARY_COLOR if chosen else LINE_COLOR
                try:
                    entry["cell"].configure(
                        bg=background,
                        highlightbackground=border,
                    )
                    entry["button"].configure(bg=background)
                    entry["label"].configure(bg=background)
                except tk.TclError:
                    pass

    def _select_collage_template(self, template_id: str) -> None:
        if self._closing or self._collage_window is None:
            return
        try:
            template = get_collage_template(template_id)
        except KeyError:
            return
        self._collage_template_id = template.id
        self._collage_views_for(template.id)
        self._collage_selected_slot = min(
            self._current_collage_slot(),
            len(template.openings) - 1,
        )
        self._collage_drag_start = None
        self._apply_collage_template_layout()
        self._sync_collage_controls()
        self._render_collage_preview()

    def _select_collage_slot(self, slot: int) -> None:
        if self._closing or self._collage_window is None:
            return
        template = get_collage_template(self._collage_template_id)
        if slot < 0 or slot >= len(template.openings):
            return
        self._collage_selected_slot = slot
        self._collage_drag_start = None
        self._sync_collage_controls()
        self._render_collage_preview()

    def _assign_collage_photo(self, path: Path, slot: int | None = None) -> bool:
        if self._closing or self._collage_window is None:
            return False
        selected = self._current_collage_slot() if slot is None else int(slot)
        if selected < 0 or selected >= MAX_COLLAGE_SLOTS:
            return False
        source_path = Path(path)
        try:
            image = self._load_collage_image(source_path)
        except (OSError, ValueError) as exc:
            if self._collage_status_var is not None:
                self._collage_status_var.set(f"照片无法读取：{source_path.name}")
            self._show_action_error(
                "无法读取照片",
                f"无法将这张图片放入第 {selected + 1} 格：\n{exc}",
                parent=self._collage_window,
            )
            return False
        self._collage_slot_paths[selected] = source_path
        self._collage_slot_images[selected] = image
        if selected == 0:
            self._collage_source_path = source_path
            self._collage_source_image = image
        for template_id, views in self._collage_views.items():
            if isinstance(views, list) and selected < len(views):
                views[selected] = CollageView()
        self._collage_selected_slot = selected
        self._collage_drag_start = None
        self._sync_collage_controls()
        self._render_collage_preview()
        if self._collage_status_var is not None:
            self._collage_status_var.set(f"第 {selected + 1} 格已选择：{source_path.name}")
        return True

    def _choose_collage_local_photo(self) -> None:
        if self._closing or self._collage_window is None:
            return
        selected = filedialog.askopenfilename(
            parent=self._collage_window,
            title="选择拼贴照片",
            filetypes=(
                ("图片文件", "*.png *.jpg *.jpeg *.bmp *.webp"),
                ("所有文件", "*.*"),
            ),
        )
        if selected:
            self._assign_collage_photo(Path(selected))

    def _on_collage_panel_mouse_wheel(self, event: tk.Event) -> str:
        canvas = self._collage_panel_canvas
        if canvas is None:
            return "break"
        try:
            delta = int(getattr(event, "delta", 0))
        except (TypeError, ValueError):
            delta = 0
        if delta != 0:
            direction = -1 if delta > 0 else 1
            canvas.yview_scroll(direction, "units")
        return "break"

    def _collage_slot_from_event(self, event: tk.Event) -> int | None:
        template = get_collage_template(self._collage_template_id)
        try:
            x = float(event.x)
            y = float(event.y)
        except (AttributeError, TypeError, ValueError):
            return None
        area_width, area_height = self._collage_preview_area_size
        display_width, display_height = self._collage_display_size
        if display_width <= 0 or display_height <= 0:
            return None
        scale_x = display_width / template.size[0]
        scale_y = display_height / template.size[1]
        left = area_width // 2 - display_width // 2
        top = area_height // 2 - display_height // 2
        template_x = (x - left) / scale_x
        template_y = (y - top) / scale_y
        return collage_slot_at_point(template, template_x, template_y)

    def _set_collage_zoom(self, zoom: float) -> None:
        if self._collage_window is None:
            return
        source = self._current_collage_image()
        if source is None:
            return
        template = get_collage_template(self._collage_template_id)
        slot = self._current_collage_slot()
        views = self._collage_views_for(self._collage_template_id)
        updated = clamp_opening_view(
            replace(views[slot], zoom=zoom),
            source.size,
            template.openings[slot],
        )
        views[slot] = updated
        self._sync_collage_controls()
        self._render_collage_preview()

    def _zoom_collage(self, direction: int) -> None:
        current = self._current_collage_view()
        step = ZOOM_STEP if direction > 0 else -ZOOM_STEP
        self._set_collage_zoom(current.zoom + step)

    def _reset_collage_view(self) -> None:
        if self._collage_window is None:
            return
        views = self._collage_views_for(self._collage_template_id)
        slot = self._current_collage_slot()
        views[slot] = CollageView()
        self._collage_drag_start = None
        self._sync_collage_controls()
        self._render_collage_preview()

    def _set_collage_pan(self, pan_x: float, pan_y: float) -> None:
        if self._collage_window is None:
            return
        source = self._current_collage_image()
        if source is None:
            return
        template = get_collage_template(self._collage_template_id)
        slot = self._current_collage_slot()
        views = self._collage_views_for(self._collage_template_id)
        current = views[slot]
        updated = clamp_opening_view(
            replace(current, pan_x=pan_x, pan_y=pan_y),
            source.size,
            template.openings[slot],
        )
        if updated == current:
            return
        views[slot] = updated
        self._render_collage_preview()

    def _on_collage_zoom_scale(self, value: str) -> None:
        if self._closing or self._collage_syncing_zoom:
            return
        try:
            zoom = float(value) / 100.0
        except (TypeError, ValueError):
            return
        self._set_collage_zoom(zoom)

    def _on_collage_drag_start(self, event: tk.Event) -> str:
        if self._collage_window is None:
            return "break"
        slot = self._collage_slot_from_event(event)
        if slot is None:
            self._collage_drag_start = None
            return "break"
        self._select_collage_slot(slot)
        if self._current_collage_image() is None:
            return "break"
        self._collage_drag_start = (int(event.x), int(event.y))
        view = self._current_collage_view()
        self._collage_drag_origin = (view.pan_x, view.pan_y)
        return "break"

    def _on_collage_drag_motion(self, event: tk.Event) -> str:
        if self._collage_drag_start is None or self._current_collage_image() is None:
            return "break"
        start_x, start_y = self._collage_drag_start
        scale = self._collage_display_scale
        if scale <= 1e-6:
            scale = 1.0
        delta_x = (int(event.x) - start_x) / scale
        delta_y = (int(event.y) - start_y) / scale
        self._set_collage_pan(
            self._collage_drag_origin[0] + delta_x,
            self._collage_drag_origin[1] + delta_y,
        )
        return "break"

    def _on_collage_drag_end(self, _event: tk.Event) -> str:
        self._collage_drag_start = None
        return "break"

    def _on_collage_mouse_wheel(self, event: tk.Event) -> str:
        if self._collage_window is None:
            return "break"
        slot = self._collage_slot_from_event(event)
        if slot is not None and slot != self._current_collage_slot():
            self._select_collage_slot(slot)
        if self._current_collage_image() is None:
            return "break"
        try:
            delta = int(getattr(event, "delta", 0))
        except (TypeError, ValueError):
            delta = 0
        if delta == 0:
            return "break"
        steps = delta / 120.0
        if abs(steps) < 1.0:
            steps = 1.0 if steps > 0 else -1.0
        current = self._current_collage_view()
        self._set_collage_zoom(current.zoom + steps * ZOOM_STEP)
        return "break"

    def _render_collage_preview(self, *, raise_errors: bool = False) -> None:
        canvas = self._collage_preview_canvas
        window = self._collage_window
        if canvas is None or window is None:
            return
        try:
            template = get_collage_template(self._collage_template_id)
            views = self._collage_views_for(template.id)
            slot_count = len(template.openings)
            slot_photos = list(self._collage_slot_images[:slot_count])
            while len(slot_photos) < slot_count:
                slot_photos.append(None)
            rendered = render_collage_slots(
                slot_photos,
                template,
                views,
                output_scale=COLLAGE_OUTPUT_SCALE,
            )
        except (OSError, ValueError) as exc:
            if raise_errors:
                raise
            if self._collage_status_var is not None:
                self._collage_status_var.set(f"预览失败：{exc}")
            return
        display_size = self._collage_display_size
        display_image = (
            rendered.resize(display_size, Image.Resampling.LANCZOS)
            if rendered.size != display_size
            else rendered
        )
        preview_photo = ImageTk.PhotoImage(display_image)
        self._collage_preview_photo = preview_photo
        canvas_width, canvas_height = self._collage_preview_area_size
        left = canvas_width // 2 - display_size[0] // 2
        top = canvas_height // 2 - display_size[1] // 2
        scale_x = display_size[0] / template.size[0]
        scale_y = display_size[1] / template.size[1]
        selected_slot = self._current_collage_slot()
        try:
            canvas.delete("collage-render")
            canvas.create_rectangle(
                left - 1,
                top - 1,
                left + display_size[0],
                top + display_size[1],
                outline="#42544D",
                tags=("collage-render",),
            )
            self._collage_preview_item = canvas.create_image(
                left,
                top,
                image=preview_photo,
                anchor="nw",
                tags=("collage-render",),
            )
            for index, opening in enumerate(template.openings):
                x0 = left + opening.x * scale_x
                y0 = top + opening.y * scale_y
                x1 = x0 + opening.width * scale_x
                y1 = y0 + opening.height * scale_y
                if slot_photos[index] is None:
                    canvas.create_text(
                        (x0 + x1) / 2.0,
                        (y0 + y1) / 2.0,
                        text=f"第 {index + 1} 格\n点击选图",
                        fill="#4B6058",
                        font=_font(9, "bold"),
                        justify="center",
                        tags=("collage-render",),
                    )
                if index == selected_slot:
                    canvas.create_rectangle(
                        x0 + 1,
                        y0 + 1,
                        x1 - 1,
                        y1 - 1,
                        outline=PRIMARY_COLOR,
                        width=max(2, self._s(3)),
                        tags=("collage-render",),
                    )
        except tk.TclError:
            pass

    def _save_collage(self) -> Path | None:
        if self._closing or self._collage_window is None:
            return None
        template = get_collage_template(self._collage_template_id)
        slot_count = len(template.openings)
        slot_photos = list(self._collage_slot_images[:slot_count])
        while len(slot_photos) < slot_count:
            slot_photos.append(None)
        missing = [
            str(index + 1)
            for index, photo in enumerate(slot_photos)
            if photo is None
        ]
        if missing:
            message = f"第 {'、'.join(missing)} 格还没有照片，请先完成所有槽位。"
            if self._collage_status_var is not None:
                self._collage_status_var.set(f"无法保存：{message}")
            self._show_action_error(
                "还缺照片",
                message,
                parent=self._collage_window,
            )
            return None
        try:
            views = self._collage_views_for(template.id)
            rendered = render_collage_slots(
                slot_photos,
                template,
                views,
                output_scale=COLLAGE_OUTPUT_SCALE,
            )
            saved = self._collage_store.save(rendered)
        except (CollageSaveError, OSError, ValueError) as exc:
            if self._collage_status_var is not None:
                self._collage_status_var.set(f"保存失败：{exc}")
            self._show_action_error(
                "保存拼贴失败",
                str(exc),
                parent=self._collage_window,
            )
            return None
        self._last_collage_path = saved
        if self._collage_status_var is not None:
            self._collage_status_var.set(
                f"已保存：{saved.name}（{rendered.width}×{rendered.height}）"
            )
        self._set_hint(f"拼贴已保存：{saved.name}", timeout_ms=4000)
        return saved

    def _open_collages_folder(self) -> None:
        try:
            directory = self._collage_store.ensure_directory()
            if os.name == "nt":
                os.startfile(str(directory))
            else:
                import webbrowser

                webbrowser.open(directory.resolve().as_uri())
        except Exception as exc:
            self._show_action_error(
                "无法打开拼贴文件夹",
                describe_failure(exc),
                parent=self._collage_window or self.root,
            )

    def _close_collage_window(self) -> None:
        window = self._collage_window
        self._collage_window = None
        self._collage_source_path = None
        self._collage_source_image = None
        self._collage_preview_photo = None
        self._collage_preview_canvas = None
        self._collage_preview_item = None
        self._collage_template_cards = {}
        self._collage_template_thumbnails.clear()
        self._collage_zoom_var = None
        self._collage_zoom_percent_var = None
        self._collage_zoom_scale = None
        self._collage_zoom_in_button = None
        self._collage_zoom_out_button = None
        self._collage_status_var = None
        self._collage_save_button = None
        self._collage_open_folder_button = None
        self._collage_slot_var = None
        self._collage_local_photo_button = None
        self._collage_panel_canvas = None
        self._collage_panel_scrollbar = None
        self._collage_panel_inner = None
        self._collage_panel_window_id = None
        self._collage_drag_start = None
        self._collage_syncing_zoom = False
        self._collage_views = {}
        self._collage_slot_paths = [None] * MAX_COLLAGE_SLOTS
        self._collage_slot_images = [None] * MAX_COLLAGE_SLOTS
        self._collage_image_cache = {}
        self._collage_selected_slot = 0
        self._collage_display_scale = 1.0
        self._collage_display_size = (1, 1)
        self._collage_preview_area_size = (1, 1)
        self._collage_photo_choices.clear()
        self._collage_photo_choice_thumbnails.clear()
        self._collage_photo_choice_entries = {}
        if window is not None:
            try:
                window.grab_release()
            except tk.TclError:
                pass
            try:
                window.destroy()
            except tk.TclError:
                pass
        if not self._closing:
            try:
                self.root.focus_force()
            except tk.TclError:
                pass

    def _shortcut_blocked(self) -> bool:
        help_open = bool(self._help_window is not None and self._help_window.winfo_exists())
        photo_open = bool(
            self._photo_preview_window is not None
            and self._photo_preview_window.winfo_exists()
        )
        collage_open = bool(
            self._collage_window is not None
            and self._collage_window.winfo_exists()
        )
        return help_open or photo_open or collage_open

    def _on_space_key(self, _event: tk.Event) -> str:
        if not self._shortcut_blocked():
            self._begin_capture_hold("space")
        return "break"

    def _on_space_release(self, _event: tk.Event) -> str:
        if self._shortcut_blocked():
            return "break"
        if self._capture_hold_source != "space":
            return "break"
        if self._burst_active:
            self._stop_burst()
            return "break"
        self._cancel_job("_burst_hold_job")
        self._capture_hold_source = None
        self._request_single_capture()
        return "break"

    def _on_background_key(self, _event: tk.Event) -> str:
        if not self._shortcut_blocked() and not self._closing:
            self._cycle_background_mode()
        return "break"

    def _on_glasses_key(self, _event: tk.Event) -> str:
        if not self._shortcut_blocked():
            self._toggle_glasses()
        return "break"

    def _on_gesture_key(self, _event: tk.Event) -> str:
        if not self._shortcut_blocked():
            self._toggle_gesture()
        return "break"

    def _handle_gesture(self, gesture: str) -> None:
        if (
            self._closing
            or self._shortcut_blocked()
            or not self._settings_snapshot().gesture_enabled
        ):
            return
        if self._composition_change_locked():
            self._show_gesture_feedback("拍摄中 · 特效已锁定", hold_ms=1600)
            return
        label = GESTURE_LABELS.get(gesture, "手势")
        if gesture == GESTURE_OPEN_PALM:
            mode = self._cycle_background_mode()
            mode_name = {
                "original": "原始画面",
                "replace": "替换背景",
                "blur": "背景虚化",
            }.get(mode, mode)
            self._set_hint(f"手势识别：{label}，已切换为{mode_name}", timeout_ms=3000)
            self._m2_tracker.record_gesture(gesture)
        elif gesture == GESTURE_VICTORY:
            accessory_name = self._cycle_accessory()
            self._set_hint(
                f"手势识别：{label}，已切换 AR 特效为{accessory_name}",
                timeout_ms=3000,
            )
            self._m2_tracker.record_gesture(gesture)

    def _on_person_mode_key(self, _event: tk.Event) -> str:
        if not self._shortcut_blocked() and not self._closing:
            current = self._settings_snapshot().glasses_mode
            self._change_person_mode("multi" if current == "single" else "single")
        return "break"

    def _on_number_key(self, event: tk.Event) -> str:
        if self._shortcut_blocked() or self._closing:
            return "break"
        key = str(getattr(event, "keysym", ""))
        if key == "0":
            option_index = len(BACKGROUNDS) + 6
            if option_index < len(ACCESSORIES):
                self._select_accessory(ACCESSORIES[option_index].id)
            return "break"
        try:
            index = int(key) - 1
        except (ValueError, TypeError):
            return "break"
        if 0 <= index < len(BACKGROUNDS):
            self._select_background(BACKGROUNDS[index].id)
        elif len(BACKGROUNDS) <= index < len(BACKGROUNDS) + min(6, len(ACCESSORIES)):
            self._select_accessory(ACCESSORIES[index - len(BACKGROUNDS)].id)
        return "break"

    def _on_help_key(self, _event: tk.Event) -> str:
        if not self._shortcut_blocked():
            self._show_help()
        return "break"

    def _on_zoom_in_key(self, _event: tk.Event) -> str:
        if not self._shortcut_blocked():
            self._zoom_ui(1)
        return "break"

    def _on_zoom_out_key(self, _event: tk.Event) -> str:
        if not self._shortcut_blocked():
            self._zoom_ui(-1)
        return "break"

    def _on_zoom_reset_key(self, _event: tk.Event) -> str:
        if not self._shortcut_blocked():
            self._reset_zoom()
        return "break"

    def _on_escape_key(self, _event: tk.Event) -> str:
        collage_open = bool(
            self._collage_window is not None
            and self._collage_window.winfo_exists()
        )
        photo_open = bool(
            self._photo_preview_window is not None
            and self._photo_preview_window.winfo_exists()
        )
        help_open = bool(self._help_window is not None and self._help_window.winfo_exists())
        if collage_open:
            self._close_collage_window()
        elif photo_open:
            self._close_photo_preview()
        elif help_open:
            self._close_help()
        elif self._countdown_remaining is not None:
            self._cancel_countdown()
        else:
            self._on_window_close()
        return "break"

    def _show_help(self) -> None:
        if self._help_window is not None and self._help_window.winfo_exists():
            self._help_window.lift()
            return
        if self._capture_hold_source is not None or self._burst_active:
            self._stop_burst()
        if self._countdown_remaining is not None:
            self._cancel_countdown()
        window = tk.Toplevel(self.root)
        self._help_window = window
        window.title("操作说明")
        window.configure(bg=PANEL_COLOR)
        window.resizable(False, False)
        window.transient(self.root)
        window.protocol("WM_DELETE_WINDOW", self._close_help)

        header = tk.Frame(window, bg=PRIMARY_COLOR, height=self._s(72))
        header.pack(fill=tk.X)
        header.pack_propagate(False)
        tk.Label(
            header,
            text="操作说明",
            bg=PRIMARY_COLOR,
            fg="#FFFFFF",
            font=_font(17, "bold"),
        ).pack(
            anchor="w",
            padx=self._s(24),
            pady=(self._s(12), 0),
        )
        tk.Label(
            header,
            text="按顺序设置效果、完成拍摄并查看照片。",
            bg=PRIMARY_COLOR,
            fg="#DCEBE5",
            font=_font(10),
        ).pack(anchor="w", padx=self._s(24))

        body = tk.Frame(window, bg=PANEL_COLOR)
        canvas = tk.Canvas(
            body,
            bg=PANEL_COLOR,
            highlightthickness=0,
            bd=0,
            yscrollincrement=self._s(18),
        )
        scrollbar = tk.Scrollbar(
            body,
            orient=tk.VERTICAL,
            command=canvas.yview,
            width=self._s(12),
        )

        def sync_scrollbar(first: str, last: str) -> None:
            scrollable = float(first) > 0.0001 or float(last) < 0.9999
            if scrollable:
                if not scrollbar.winfo_ismapped():
                    scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
            elif scrollbar.winfo_ismapped():
                scrollbar.pack_forget()
                canvas.yview_moveto(0.0)

        def update_scroll_region() -> None:
            try:
                canvas.configure(
                    scrollregion=(
                        0,
                        0,
                        max(1, canvas.winfo_width()),
                        max(1, inner.winfo_reqheight()),
                    )
                )
            except tk.TclError:
                pass

        def on_canvas_configure(event: tk.Event) -> None:
            canvas.itemconfigure(inner_window, width=event.width)
            update_scroll_region()

        canvas.configure(yscrollcommand=sync_scrollbar)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        inner = tk.Frame(canvas, bg=PANEL_COLOR)
        inner_window = canvas.create_window((0, 0), window=inner, anchor="nw")
        content = tk.Frame(inner, bg=PANEL_COLOR)
        content.pack(
            fill=tk.BOTH,
            expand=True,
            padx=self._s(24),
            pady=self._s(10),
        )
        inner.bind("<Configure>", lambda _event: update_scroll_region())
        canvas.bind("<Configure>", on_canvas_configure)
        wrap_labels: list[tk.Label] = []

        tk.Label(
            content,
            text="拍摄流程",
            bg=PANEL_COLOR,
            fg=INK_COLOR,
            font=_font(11, "bold"),
        ).pack(anchor="w")
        steps = (
            "1. 允许摄像头权限，等待实时预览出现；右侧选择原始画面、替换背景或背景虚化。",
            "2. 在“AR 特效”中可按类别组合，每类“开/关”可单独关闭；并选择单人主体或多人同框。",
            "3. 按 H 开启手势：点眼镜/帽子/贴纸分类标签即设主素材，比 V 在该类内切换；张开手掌循环背景。",
            "4. 短按单拍、长按连拍；点击“趣味拼贴”或大图预览制作拼贴，点选预览槽位后逐格选图、拖动缩放并保存到 output/collages/。",
        )
        for line in steps:
            label = tk.Label(
                content,
                text=line,
                bg=PANEL_COLOR,
                fg=MUTED_COLOR,
                font=_font(10),
                justify="left",
                anchor="w",
                wraplength=self._s(640),
            )
            label.pack(fill=tk.X, pady=(self._s(5), 0))
            wrap_labels.append(label)

        tk.Frame(content, height=1, bg=LINE_COLOR).pack(
            fill=tk.X,
            pady=self._s(8),
        )
        tk.Label(
            content,
            text="快捷键",
            bg=PANEL_COLOR,
            fg=INK_COLOR,
            font=_font(11, "bold"),
        ).pack(anchor="w")
        shortcuts = (
            ("Space", "短按拍照 / 长按连拍"),
            ("B", "切换背景：替换 / 虚化 / 原始画面"),
            ("G", "开启或关闭 AR 特效"),
            ("H", "开启或关闭手势控制"),
            ("M", "切换单人主体 / 多人同框"),
            ("1 - 3", "选择背景，并切回替换模式"),
            ("4 - 9 / 0", "选择 AR 特效，并自动开启"),
            ("Ctrl + / - / 0", "放大或缩小界面 / 恢复 100%"),
            ("F1 / Esc", "打开说明 / 关闭弹窗或倒计时，无弹窗时退出"),
        )
        grid = tk.Frame(content, bg=PANEL_COLOR)
        grid.pack(fill=tk.X, pady=(self._s(5), 0))
        for row, (key, action) in enumerate(shortcuts):
            key_label = tk.Label(
                grid,
                text=key,
                bg=SOFT_PANEL,
                fg=INK_COLOR,
                font=_font(10, "bold", family="Consolas"),
                padx=self._s(8),
                pady=self._s(3),
                width=16,
            )
            key_label.grid(row=row, column=0, sticky="w", pady=self._s(2))
            tk.Label(
                grid,
                text=action,
                bg=PANEL_COLOR,
                fg=MUTED_COLOR,
                font=_font(10),
            ).grid(
                row=row,
                column=1,
                sticky="w",
                padx=(self._s(12), 0),
                pady=self._s(2),
            )

        tk.Frame(content, height=1, bg=LINE_COLOR).pack(
            fill=tk.X,
            pady=self._s(8),
        )
        usage_label = tk.Label(
            content,
            text="使用提示：保持室内光线均匀，人物距离镜头约 0.6–1.2 米；"
            "窗口大小变化时预览会自动保持 16:9 比例。手势控制开启后，请将手掌完整伸入画面并稍作停顿；"
            "配置会自动保存，下次启动继续沿用。",
            bg=PANEL_COLOR,
            fg=MUTED_COLOR,
            font=_font(10),
            justify="left",
            anchor="w",
            wraplength=self._s(640),
        )
        usage_label.pack(fill=tk.X)
        wrap_labels.append(usage_label)

        footer = tk.Frame(window, bg=PANEL_COLOR)
        footer.pack(
            side=tk.BOTTOM,
            fill=tk.X,
            padx=self._s(24),
            pady=(0, self._s(20)),
        )
        tk.Button(
            footer,
            text="知道了  Esc",
            command=self._close_help,
            bg=PRIMARY_COLOR,
            fg="#FFFFFF",
            activebackground=PRIMARY_ACTIVE,
            activeforeground="#FFFFFF",
            relief=tk.FLAT,
            bd=0,
            padx=self._s(20),
            pady=self._s(9),
            cursor="hand2",
            takefocus=0,
            font=_font(10, "bold"),
        ).pack(side=tk.RIGHT)

        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        def on_help_wheel(event: tk.Event) -> str:
            if not scrollbar.winfo_ismapped():
                return "break"
            delta = int(getattr(event, "delta", 0))
            if delta:
                units = max(1, abs(delta) // 120)
                canvas.yview_scroll(-units if delta > 0 else units, "units")
            return "break"

        def bind_help_wheel(widget: tk.Widget) -> None:
            widget.bind("<MouseWheel>", on_help_wheel, add="+")
            for child in widget.winfo_children():
                bind_help_wheel(child)

        bind_help_wheel(inner)
        bind_help_wheel(canvas)

        work_left, work_top, work_right, work_bottom = get_screen_work_area(self.root)
        work_width = max(1, work_right - work_left)
        work_height = max(1, work_bottom - work_top)
        screen_margin = self._s(HELP_SCREEN_MARGIN)
        width = min(self._s(HELP_WIDTH), max(1, work_width - 2 * screen_margin))
        wrap = max(self._s(160), width - self._s(68))
        for label in wrap_labels:
            label.configure(wraplength=wrap)
        canvas.itemconfigure(inner_window, width=width)
        window.update_idletasks()
        inner_height = max(1, inner.winfo_reqheight())
        canvas.configure(scrollregion=(0, 0, width, inner_height))
        footer_bottom_pad = self._s(20)
        natural_height = (
            header.winfo_reqheight()
            + footer.winfo_reqheight()
            + footer_bottom_pad
            + inner_height
        )
        max_height = max(
            1,
            work_height - HELP_WINDOW_CHROME - 2 * screen_margin,
        )
        height = min(max(self._s(520), natural_height), max_height)
        outer_height = height + HELP_WINDOW_CHROME
        desired_x = self.root.winfo_rootx() + (self.root.winfo_width() - width) // 2
        desired_y = self.root.winfo_rooty() + (
            self.root.winfo_height() - outer_height
        ) // 2
        x = max(
            work_left + screen_margin,
            min(desired_x, work_right - width - screen_margin),
        )
        y = max(
            work_top + screen_margin,
            min(desired_y, work_bottom - outer_height - screen_margin),
        )
        window.geometry(f"{width}x{height}+{x}+{y}")
        window.update_idletasks()
        sync_scrollbar(*canvas.yview())
        window.grab_set()
        window.focus_force()

    def _close_help(self) -> None:
        window = self._help_window
        self._help_window = None
        if window is not None:
            try:
                window.grab_release()
                window.destroy()
            except tk.TclError:
                pass
        if not self._closing:
            try:
                self.root.focus_force()
            except tk.TclError:
                pass

    def _cancel_close_deadline(self) -> None:
        if self._close_deadline_job is not None:
            try:
                self.root.after_cancel(self._close_deadline_job)
            except tk.TclError:
                pass
            self._close_deadline_job = None

    def _force_window_close(self) -> None:
        self._close_deadline_job = None
        self._cancel_polling(keep_events=False)
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def _on_window_close(self) -> None:
        if self._closing:
            return
        self._closing = True
        self._reset_burst_state()
        self._capture_pending = False
        self._capture_event.clear()
        if self._photo_preview_window is not None:
            self._close_photo_preview()
        if self._collage_window is not None:
            self._close_collage_window()
        if self._help_window is not None:
            self._close_help()
        if self._worker_active:
            self._stop_event.set()
            self._close_after_worker = True
            self._cancel_polling(keep_events=True)
            self.capture_button.configure(state=tk.DISABLED)
            self.retry_button.configure(state=tk.DISABLED)
            self._set_status("正在退出", "warning")
            self._set_hint("正在关闭摄像头与识别模型…")
            self._close_deadline_job = self.root.after(2500, self._force_window_close)
            return
        self._cancel_polling(keep_events=False)
        self.root.destroy()

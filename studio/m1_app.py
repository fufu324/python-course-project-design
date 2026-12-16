from __future__ import annotations

import ctypes
from ctypes import wintypes
import os
import queue
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import tkinter as tk
import numpy as np
from PIL import Image, ImageOps, ImageTk
from tkinter import messagebox

from studio.camera import CameraError, CameraReader
from studio.catalog import (
    ACCESSORIES,
    BACKGROUNDS,
    AccessoryOption,
    get_accessory,
    get_background,
)
from studio.m1_renderer import StudioRenderer, capture_size_for_frame
from studio.paths import (
    FACE_MODEL_PATH,
    HAND_MODEL_PATH,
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
    SettingsStore,
    UI_SCALES,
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
CAPTURE_READY_TEXT = "拍照保存  Space"
PREVIEW_MAX_WIDTH = 1280
BACKGROUND_MODE_CYCLE = ("replace", "blur", "original")
RAIL_WIDTH = 430
RAIL_GAP = 24
WINDOW_MARGIN = 24
STATUS_STRIP_HEIGHT = 58
ACTION_BAR_HEIGHT = 70
HINT_BAR_HEIGHT = 50
HEADER_HEIGHT = 66
HELP_WIDTH = 700
HELP_SCREEN_MARGIN = 12
HELP_WINDOW_CHROME = 40
FONT_PIXEL_FACTOR = 1.55
WINDOW_TITLE = "镜界 · 虚拟背景与 AR 试戴摄影工作室"
WINDOW_GEOMETRY = "1280x700"
WINDOW_MIN_SIZE = (1040, 620)
DEFAULT_HINT = "短按拍照 · 长按连拍 · B 背景 · G 眼镜 · M 人物 · Ctrl +/- 缩放"
MODEL_LOAD_HINT = "正在加载 MediaPipe 模型…"
CAMERA_LOAD_HINT = "正在连接摄像头…"
ASSET_LOAD_HINT = "正在准备背景与眼镜素材…"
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
            return "眼镜素材缺失或无法读取，请检查 assets/accessories 目录。"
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
        self._last_photo_path: Path | None = None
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
        self._background_mode_buttons: dict[str, tk.Button] = {}
        self._person_mode_buttons: dict[str, tk.Button] = {}
        self._help_window: tk.Toplevel | None = None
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
            text="虚拟背景 · AR 试戴 · 互动拍照",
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
            pady=self._s(8),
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
            pady=self._s(4),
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
        self._section_label(parent, "背景")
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
        for column, option in enumerate(BACKGROUNDS):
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
                padx=(0, self._s(7)) if column < len(BACKGROUNDS) - 1 else 0,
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

    def _build_accessory_section(self, parent: tk.Widget) -> None:
        heading = tk.Frame(parent, bg=PANEL_COLOR)
        heading.pack(fill=tk.X)
        tk.Label(
            heading,
            text="AR 眼镜",
            bg=PANEL_COLOR,
            fg=INK_COLOR,
            font=_font(10, "bold"),
        ).pack(side=tk.LEFT)
        self.glasses_enabled_var = tk.BooleanVar(value=self._settings.glasses_enabled)
        self.glasses_checkbox = tk.Checkbutton(
            heading,
            text="佩戴眼镜  G",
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

        cards = tk.Frame(parent, bg=PANEL_COLOR)
        cards.pack(fill=tk.X, pady=(3, 0))
        for column, option in enumerate(ACCESSORIES):
            thumbnail = self._make_accessory_thumbnail(
                option,
                (self._s(102), self._s(46)),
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
                padx=(0, self._s(7)) if column < len(ACCESSORIES) - 1 else 0,
                sticky="nsew",
            )
            cards.grid_columnconfigure(column, weight=1, uniform="accessory-card")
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
            callback = lambda value=option.id: self._select_accessory(value)
            for widget in (card, image_label, name_label):
                widget.bind("<Button-1>", lambda _event, action=callback: action())
            self._accessory_cards[option.id] = {
                "card": card,
                "labels": (image_label, name_label),
                "name": name_label,
            }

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
        self.root.bind("<Control-KeyPress-plus>", self._on_zoom_in_key)
        self.root.bind("<Control-KeyPress-equal>", self._on_zoom_in_key)
        self.root.bind("<Control-KeyPress-KP_Add>", self._on_zoom_in_key)
        self.root.bind("<Control-KeyPress-minus>", self._on_zoom_out_key)
        self.root.bind("<Control-KeyPress-KP_Subtract>", self._on_zoom_out_key)
        self.root.bind("<Control-KeyPress-0>", self._on_zoom_reset_key)
        self.root.bind("<Control-KeyPress-KP_0>", self._on_zoom_reset_key)
        self.root.bind("<F1>", self._on_help_key)
        self.root.bind("<Escape>", self._on_escape_key)
        for index in range(1, len(BACKGROUNDS) + len(ACCESSORIES) + 1):
            self.root.bind(f"<KeyPress-{index}>", lambda event: self._on_number_key(event))

    def _settings_snapshot(self) -> AppSettings:
        with self._settings_lock:
            return self._settings

    def _apply_settings(self, candidate: AppSettings) -> None:
        normalized, _issues = normalize_settings(candidate.to_dict())
        with self._settings_lock:
            self._settings = normalized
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
        for option in ACCESSORIES:
            card_info = self._accessory_cards[option.id]
            selected = settings.accessory_id == option.id
            background = CARD_BG if settings.glasses_enabled else CARD_DISABLED_BG
            border = PRIMARY_COLOR if selected and settings.glasses_enabled else LINE_COLOR
            card_info["card"].configure(bg=background, highlightbackground=border)
            for label in card_info["labels"]:
                label.configure(bg=background)
            card_info["name"].configure(fg=INK_COLOR if settings.glasses_enabled else MUTED_COLOR)

        for mode, button in self._person_mode_buttons.items():
            active = settings.glasses_mode == mode
            button.configure(
                bg=PRIMARY_COLOR if active else CARD_BG,
                fg="#FFFFFF" if active else INK_COLOR,
                activebackground=PRIMARY_ACTIVE if active else "#E4ECE7",
                activeforeground="#FFFFFF" if active else INK_COLOR,
            )

        if settings.glasses_mode == "multi":
            description = "为画面内检测到的每个人分别佩戴眼镜，并保留各自的人物区域。"
        else:
            description = "只保留并装饰距离镜头最近的一人，适合单人自拍。"
        self.person_description_var.set(description)

        background_option = get_background(settings.background_id)
        accessory_option = get_accessory(settings.accessory_id)
        background_text = {
            "original": "原始画面",
            "blur": "虚化",
        }.get(settings.background_mode, background_option.name)
        if settings.glasses_enabled:
            glasses_text = accessory_option.name
        else:
            glasses_text = "关闭"
        person_text = "多人同框" if settings.glasses_mode == "multi" else "单人主体"
        self.mode_summary_var.set(f"背景：{background_text} · 眼镜：{glasses_text} · {person_text}")
        self._refresh_zoom_controls()

    def _change_background_mode(self, mode: str) -> None:
        if self._closing:
            return
        self._apply_settings(replace(self._settings_snapshot(), background_mode=mode))

    def _select_background(self, background_id: str) -> None:
        if self._closing:
            return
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
        self._apply_settings(
            replace(
                self._settings_snapshot(),
                glasses_enabled=not self._settings_snapshot().glasses_enabled,
            )
        )

    def _select_accessory(self, accessory_id: str) -> None:
        if self._closing:
            return
        self._apply_settings(
            replace(
                self._settings_snapshot(),
                accessory_id=accessory_id,
                glasses_enabled=True,
            )
        )

    def _change_person_mode(self, mode: str) -> None:
        if self._closing:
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
        self._reset_burst_state()
        self._flash_active = False
        self._flash_base_image = None
        self._flash_white_image = None
        if self._help_window is not None and self._help_window.winfo_exists():
            self._close_help()
        for child in self.root.winfo_children():
            child.destroy()
        self._thumbnails.clear()
        self._background_cards.clear()
        self._accessory_cards.clear()
        self._background_mode_buttons.clear()
        self._person_mode_buttons.clear()
        self._photo = None
        self._last_preview_image = None
        self._last_preview_photo = None
        self._layout_body_size = None
        with self._settings_lock:
            self._settings = normalized
        self._ui_scale = normalized.ui_scale
        _FONT_SCALE = self._ui_scale
        self._build_ui()
        self._refresh_controls()
        self._restore_ui_state()
        self._bind_shortcuts()
        self._persist_settings(normalized)
        self.root.after_idle(self._apply_window_layout)

    def _sync_capture_button(self) -> None:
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

    def _show_action_error(self, title: str, message: str) -> None:
        if self._closing:
            return
        messagebox.showerror(title, message, parent=self.root)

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
        self._reset_burst_state()
        self._flash_active = False
        if not keep_events:
            self._cancel_job("_poll_events_job")

    def _worker_main(self, generation: int) -> None:
        tracker = PerformanceTracker(target_fps=TARGET_FPS)
        vision: VisionProcessor | None = None
        camera: CameraReader | None = None
        runtime_ready = False
        try:
            self._post("status", generation, text=MODEL_LOAD_HINT)
            vision = VisionProcessor(FACE_MODEL_PATH, SEGMENTER_MODEL_PATH, HAND_MODEL_PATH)
            vision.load()
            if self._stop_event.is_set():
                return

            self._post("status", generation, text=CAMERA_LOAD_HINT)
            camera = CameraReader(
                index=0,
                width=CAMERA_REQUEST_WIDTH,
                height=CAMERA_REQUEST_HEIGHT,
                fps=30.0,
            )
            if self._stop_event.is_set():
                return

            self._post("status", generation, text=ASSET_LOAD_HINT)
            compositors: dict[str, BackgroundCompositor] = {}
            for option in BACKGROUNDS:
                replacement = cv2.imread(str(option.path), cv2.IMREAD_COLOR)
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
                render_output = renderer.render(
                    frame,
                    vision_result,
                    settings,
                    time.perf_counter(),
                )
                processing_seconds = time.perf_counter() - process_started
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
                            render_output.normalized_poses,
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
            if not self._stop_event.is_set():
                self._post(
                    "worker_error",
                    generation,
                    message=describe_failure(exc),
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
        self._worker_state = "error"
        self._capture_pending = False
        self._capture_event.clear()
        self._reset_burst_state()
        was_running = bool(event.get("running"))
        message = str(event.get("message", "预览启动失败。"))
        self._sync_capture_button()
        self._sync_primary_action()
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
        self._request_capture()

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
        try:
            width = int(event.get("width", 0) or 0)
            height = int(event.get("height", 0) or 0)
        except (TypeError, ValueError):
            width = 0
            height = 0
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

    def _shortcut_blocked(self) -> bool:
        return bool(self._help_window is not None and self._help_window.winfo_exists())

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
        self._request_capture()
        return "break"

    def _on_background_key(self, _event: tk.Event) -> str:
        if not self._shortcut_blocked() and not self._closing:
            current = self._settings_snapshot().background_mode
            index = (
                BACKGROUND_MODE_CYCLE.index(current)
                if current in BACKGROUND_MODE_CYCLE
                else 0
            )
            next_mode = BACKGROUND_MODE_CYCLE[(index + 1) % len(BACKGROUND_MODE_CYCLE)]
            self._change_background_mode(next_mode)
        return "break"

    def _on_glasses_key(self, _event: tk.Event) -> str:
        if not self._shortcut_blocked():
            self._toggle_glasses()
        return "break"

    def _on_person_mode_key(self, _event: tk.Event) -> str:
        if not self._shortcut_blocked() and not self._closing:
            current = self._settings_snapshot().glasses_mode
            self._change_person_mode("multi" if current == "single" else "single")
        return "break"

    def _on_number_key(self, event: tk.Event) -> str:
        if self._shortcut_blocked() or self._closing:
            return "break"
        try:
            index = int(event.keysym) - 1
        except (ValueError, TypeError):
            return "break"
        if 0 <= index < len(BACKGROUNDS):
            self._select_background(BACKGROUNDS[index].id)
        elif len(BACKGROUNDS) <= index < len(BACKGROUNDS) + len(ACCESSORIES):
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
        if self._shortcut_blocked():
            self._close_help()
        else:
            self._on_window_close()
        return "break"

    def _show_help(self) -> None:
        if self._help_window is not None and self._help_window.winfo_exists():
            self._help_window.lift()
            return
        if self._capture_hold_source is not None or self._burst_active:
            self._stop_burst()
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
            text="从选择效果到保存照片，只需三步。",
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
            pady=self._s(18),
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
            "2. 选择 AR 眼镜与单人/多人模式；可用右上角 − / + 或 Ctrl + / - 调整界面大小。",
            "3. 短按“拍照保存”或空格键拍一张；长按连拍并实时显示本次张数，松开结束；保存成功会有闪屏和快门声音。",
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
            pady=self._s(12),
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
            ("G", "开启或关闭 AR 眼镜"),
            ("M", "切换单人主体 / 多人同框"),
            ("1 - 3", "选择背景，并切回替换模式"),
            ("4 - 6", "选择眼镜样式，并开启眼镜"),
            ("Ctrl + / - / 0", "放大或缩小界面 / 恢复 100%"),
            ("F1 / Esc", "打开说明 / 关闭说明，无弹窗时退出"),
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
                pady=self._s(4),
                width=16,
            )
            key_label.grid(row=row, column=0, sticky="w", pady=self._s(3))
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
                pady=self._s(3),
            )

        tk.Frame(content, height=1, bg=LINE_COLOR).pack(
            fill=tk.X,
            pady=self._s(12),
        )
        usage_label = tk.Label(
            content,
            text="使用提示：保持室内光线均匀，人物距离镜头约 0.6–1.2 米；"
            "窗口大小变化时预览会自动保持 16:9 比例。配置会自动保存，下次启动继续沿用。",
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

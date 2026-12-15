from __future__ import annotations

import ctypes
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
from PIL import Image, ImageOps, ImageTk
from tkinter import messagebox

from studio.camera import CameraError, CameraReader
from studio.catalog import ACCESSORIES, BACKGROUNDS, get_accessory, get_background
from studio.paths import (
    FACE_MODEL_PATH,
    HAND_MODEL_PATH,
    PHOTOS_DIR,
    SEGMENTER_MODEL_PATH,
    SETTINGS_PATH,
)
from studio.performance import PerformanceTracker
from studio.photos import PhotoSaveError, PhotoStore
from studio.preview_buffer import PreviewMailbox
from studio.rendering import AccessoryOverlayBank, BackgroundCompositor, resize_cover
from studio.settings import AppSettings, SettingsStore, normalize_settings
from studio.m1_renderer import StudioRenderer
from studio.vision import VisionProcessor

WORK_WIDTH = 960
WORK_HEIGHT = 540
PREVIEW_WIDTH = 800
PREVIEW_HEIGHT = 450
TARGET_FPS = 15.0
FLASH_ALPHAS = (0.95, 0.88, 0.68, 0.46, 0.26, 0.10)
FLASH_STEP_MS = 24
WINDOW_TITLE = "镜界 · 虚拟背景与 AR 试戴摄影工作室"
WINDOW_GEOMETRY = "1280x700"
WINDOW_MIN_SIZE = (1260, 680)
DEFAULT_HINT = "空格拍照  ·  B 背景模式  ·  G 眼镜开关  ·  M 人物模式"
MODEL_LOAD_HINT = "正在加载 MediaPipe 模型…"
CAMERA_LOAD_HINT = "正在连接摄像头…"
ASSET_LOAD_HINT = "正在准备背景与眼镜素材…"
READY_HINT = "准备就绪，点击“拍照保存”或按空格键拍摄。"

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


def _font(size: int, weight: str = "normal") -> tuple[str, int, str]:
    return (FONT_FAMILY, size, weight)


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
        self._settings_lock = threading.Lock()
        self._settings_store = SettingsStore(SETTINGS_PATH)
        load_result = self._settings_store.load()
        self._settings = load_result.settings
        self._startup_warning = load_result.warning
        self._photo_store = PhotoStore(PHOTOS_DIR)
        self._photo_count = self._photo_store.existing_count()
        self._last_photo_path: Path | None = None
        self._config_error_shown = False

        self._events: queue.Queue[dict[str, Any]] = queue.Queue()
        self._mailbox = PreviewMailbox()
        self._stop_event = threading.Event()
        self._capture_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._worker_generation = 0
        self._worker_active = False
        self._worker_state = "idle"
        self._capture_pending = False
        self._closing = False
        self._close_after_worker = False
        self._close_deadline_job: str | None = None
        self._hint_job: str | None = None
        self._start_worker_job: str | None = None
        self._poll_events_job: str | None = None
        self._poll_preview_job: str | None = None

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
        body = tk.Frame(self.root, bg=BG_COLOR)
        body.pack(fill=tk.BOTH, expand=True, padx=24, pady=(6, 18))
        self._build_preview_column(body)
        self._build_settings_panel(body)

    def _build_header(self) -> None:
        header = tk.Frame(self.root, bg=BG_COLOR, height=62)
        header.pack(fill=tk.X, padx=24, pady=(12, 0))
        header.pack_propagate(False)

        brand = tk.Frame(header, bg=BG_COLOR)
        brand.pack(side=tk.LEFT, fill=tk.Y)
        mark = tk.Canvas(brand, width=38, height=38, bg=BG_COLOR, highlightthickness=0)
        mark.create_oval(1, 1, 37, 37, fill=PRIMARY_COLOR, outline="")
        mark.create_text(19, 19, text="镜", fill="#FFFFFF", font=_font(13, "bold"))
        mark.pack(side=tk.LEFT, pady=4, padx=(0, 10))

        titles = tk.Frame(brand, bg=BG_COLOR)
        titles.pack(side=tk.LEFT)
        tk.Label(
            titles,
            text="镜界工作室",
            bg=BG_COLOR,
            fg=INK_COLOR,
            font=_font(17, "bold"),
        ).pack(anchor="w")
        tk.Label(
            titles,
            text="虚拟背景 · AR 试戴 · 互动拍照",
            bg=BG_COLOR,
            fg=MUTED_COLOR,
            font=_font(9),
        ).pack(anchor="w", pady=(1, 0))

        self.exit_button = tk.Button(
            header,
            text="退出",
            command=self._on_window_close,
            bg=BG_COLOR,
            fg=MUTED_COLOR,
            activebackground="#E1E8E3",
            activeforeground=INK_COLOR,
            relief=tk.FLAT,
            bd=0,
            padx=12,
            pady=8,
            cursor="hand2",
            takefocus=0,
            font=_font(9, "bold"),
        )
        self.exit_button.pack(side=tk.RIGHT, pady=10)
        self.help_button = tk.Button(
            header,
            text="操作说明  F1",
            command=self._show_help,
            bg="#FFFFFF",
            fg=INK_COLOR,
            activebackground="#E4EBE7",
            activeforeground=INK_COLOR,
            relief=tk.SOLID,
            bd=1,
            padx=12,
            pady=7,
            cursor="hand2",
            takefocus=0,
            font=_font(9, "bold"),
        )
        self.help_button.pack(side=tk.RIGHT, padx=(0, 8), pady=10)
        self.status_pill = tk.Label(
            header,
            text="准备启动",
            bg="#E7ECE8",
            fg=PRIMARY_COLOR,
            font=_font(9, "bold"),
            padx=14,
            pady=7,
        )
        self.status_pill.pack(side=tk.RIGHT, padx=(0, 12), pady=10)

    def _build_preview_column(self, body: tk.Frame) -> None:
        left = tk.Frame(body, bg=BG_COLOR)
        left.pack(side=tk.LEFT, fill=tk.Y)

        preview_shell = tk.Frame(
            left,
            width=PREVIEW_WIDTH,
            height=PREVIEW_HEIGHT,
            bg=PREVIEW_BG,
            highlightthickness=1,
            highlightbackground="#AEBDB6",
        )
        preview_shell.pack()
        preview_shell.pack_propagate(False)
        self.preview_label = tk.Label(
            preview_shell,
            text="正在准备实时预览…",
            bg=PREVIEW_BG,
            fg="#D2DDD7",
            font=_font(13),
            justify="center",
        )
        self.preview_label.pack(fill=tk.BOTH, expand=True)

        status_strip = tk.Frame(left, bg=BG_COLOR, height=30)
        status_strip.pack(fill=tk.X, pady=(5, 0))
        status_strip.pack_propagate(False)
        self.face_var = tk.StringVar(value="人脸：等待识别")
        self.subject_var = tk.StringVar(value="人物：等待识别")
        self.mode_summary_var = tk.StringVar(value="")
        self.fps_var = tk.StringVar(value="实时性能：--")
        tk.Label(
            status_strip,
            textvariable=self.face_var,
            bg=BG_COLOR,
            fg=MUTED_COLOR,
            font=_font(9, "bold"),
        ).pack(side=tk.LEFT)
        tk.Label(
            status_strip,
            textvariable=self.subject_var,
            bg=BG_COLOR,
            fg=MUTED_COLOR,
            font=_font(9, "bold"),
        ).pack(side=tk.LEFT, padx=(16, 0))
        tk.Label(
            status_strip,
            textvariable=self.mode_summary_var,
            bg=BG_COLOR,
            fg=PRIMARY_COLOR,
            font=_font(9),
        ).pack(side=tk.LEFT, padx=(16, 0))
        tk.Label(
            status_strip,
            textvariable=self.fps_var,
            bg=BG_COLOR,
            fg=MUTED_COLOR,
            font=_font(9),
        ).pack(side=tk.RIGHT)

        action_bar = tk.Frame(left, bg=BG_COLOR, height=64)
        action_bar.pack(fill=tk.X, pady=(6, 0))
        action_bar.pack_propagate(False)

        self.capture_button = tk.Button(
            action_bar,
            text="拍照保存  Space",
            command=self._request_capture,
            bg=PRIMARY_COLOR,
            fg="#FFFFFF",
            activebackground=PRIMARY_ACTIVE,
            activeforeground="#FFFFFF",
            disabledforeground="#DCE6E2",
            relief=tk.FLAT,
            bd=0,
            padx=22,
            pady=11,
            cursor="hand2",
            takefocus=0,
            state=tk.DISABLED,
            font=_font(11, "bold"),
        )
        self.capture_button.pack(side=tk.LEFT, pady=7)

        self.retry_button = tk.Button(
            action_bar,
            text="重试",
            command=self._start_worker,
            bg=AMBER_COLOR,
            fg="#FFFFFF",
            activebackground="#8D5C17",
            activeforeground="#FFFFFF",
            relief=tk.FLAT,
            bd=0,
            padx=18,
            pady=11,
            cursor="hand2",
            takefocus=0,
            font=_font(10, "bold"),
        )

        self.open_folder_button = tk.Button(
            action_bar,
            text="打开照片文件夹",
            command=self._open_photos_folder,
            bg="#FFFFFF",
            fg=INK_COLOR,
            activebackground="#E3EBE6",
            activeforeground=INK_COLOR,
            relief=tk.SOLID,
            bd=1,
            padx=14,
            pady=10,
            cursor="hand2",
            takefocus=0,
            font=_font(9, "bold"),
        )
        self.open_folder_button.pack(side=tk.RIGHT, pady=8)

        self.hint_var = tk.StringVar(value=MODEL_LOAD_HINT)
        self.hint_label = tk.Label(
            action_bar,
            textvariable=self.hint_var,
            bg=BG_COLOR,
            fg=MUTED_COLOR,
            font=_font(9),
            anchor="w",
            justify="left",
            wraplength=365,
        )
        self.hint_label.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(16, 8))

    def _build_settings_panel(self, body: tk.Frame) -> None:
        rail = tk.Frame(
            body,
            width=380,
            bg=PANEL_COLOR,
            highlightthickness=1,
            highlightbackground="#D2DCD6",
        )
        rail.pack(side=tk.LEFT, fill=tk.Y, padx=(24, 0))
        rail.pack_propagate(False)
        inner = tk.Frame(rail, bg=PANEL_COLOR)
        inner.pack(fill=tk.BOTH, expand=True, padx=18, pady=14)

        tk.Label(
            inner,
            text="拍摄设置",
            bg=PANEL_COLOR,
            fg=INK_COLOR,
            font=_font(12, "bold"),
        ).pack(anchor="w")
        tk.Label(
            inner,
            text="选择会立即应用到实时预览，并自动保存。",
            bg=PANEL_COLOR,
            fg=MUTED_COLOR,
            font=_font(8),
        ).pack(anchor="w", pady=(2, 8))

        self._build_background_section(inner)
        self._build_divider(inner)
        self._build_accessory_section(inner)
        self._build_divider(inner)
        self._build_person_section(inner)
        self._build_help_strip(inner)

    def _build_divider(self, parent: tk.Widget) -> None:
        tk.Frame(parent, height=1, bg=LINE_COLOR).pack(fill=tk.X, pady=9)

    def _section_label(self, parent: tk.Widget, text: str) -> tk.Label:
        label = tk.Label(
            parent,
            text=text,
            bg=PANEL_COLOR,
            fg=INK_COLOR,
            font=_font(9, "bold"),
        )
        label.pack(anchor="w")
        return label

    def _build_background_section(self, parent: tk.Widget) -> None:
        self._section_label(parent, "背景")
        mode_row = tk.Frame(parent, bg=PANEL_COLOR)
        mode_row.pack(fill=tk.X, pady=(5, 7))
        for mode, label in (("replace", "替换背景"), ("blur", "背景虚化")):
            button = tk.Button(
                mode_row,
                text=label,
                command=lambda value=mode: self._change_background_mode(value),
                relief=tk.FLAT,
                bd=0,
                pady=7,
                cursor="hand2",
                takefocus=0,
                font=_font(9, "bold"),
            )
            button.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5) if mode == "replace" else (5, 0))
            self._background_mode_buttons[mode] = button

        cards = tk.Frame(parent, bg=PANEL_COLOR)
        cards.pack(fill=tk.X)
        for column, option in enumerate(BACKGROUNDS):
            thumbnail = self._make_background_thumbnail(option.path, (102, 55))
            card = tk.Frame(
                cards,
                bg=CARD_BG,
                highlightthickness=2,
                highlightbackground=LINE_COLOR,
                cursor="hand2",
            )
            card.grid(row=0, column=column, padx=(0, 7) if column < len(BACKGROUNDS) - 1 else 0, sticky="nsew")
            cards.grid_columnconfigure(column, weight=1, uniform="background-card")
            image_label = tk.Label(card, image=thumbnail, bg=CARD_BG, bd=0, cursor="hand2")
            image_label.pack(padx=2, pady=(2, 0))
            name_label = tk.Label(
                card,
                text=option.name,
                bg=CARD_BG,
                fg=INK_COLOR,
                font=_font(8, "bold"),
                cursor="hand2",
            )
            name_label.pack(pady=(1, 3))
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
            font=_font(9, "bold"),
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
            font=_font(8, "bold"),
        )
        self.glasses_checkbox.pack(side=tk.RIGHT)

        cards = tk.Frame(parent, bg=PANEL_COLOR)
        cards.pack(fill=tk.X, pady=(5, 0))
        for column, option in enumerate(ACCESSORIES):
            thumbnail = self._make_accessory_thumbnail(option.path, (102, 46))
            card = tk.Frame(
                cards,
                bg=CARD_BG,
                highlightthickness=2,
                highlightbackground=LINE_COLOR,
                cursor="hand2",
            )
            card.grid(row=0, column=column, padx=(0, 7) if column < len(ACCESSORIES) - 1 else 0, sticky="nsew")
            cards.grid_columnconfigure(column, weight=1, uniform="accessory-card")
            image_label = tk.Label(card, image=thumbnail, bg=CARD_BG, bd=0, cursor="hand2")
            image_label.pack(padx=2, pady=(2, 0))
            name_label = tk.Label(
                card,
                text=option.name,
                bg=CARD_BG,
                fg=INK_COLOR,
                font=_font(8, "bold"),
                cursor="hand2",
            )
            name_label.pack(pady=(1, 3))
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
        mode_row.pack(fill=tk.X, pady=(5, 6))
        for mode, label in (("single", "单人主体"), ("multi", "多人同框")):
            button = tk.Button(
                mode_row,
                text=label,
                command=lambda value=mode: self._change_person_mode(value),
                relief=tk.FLAT,
                bd=0,
                pady=7,
                cursor="hand2",
                takefocus=0,
                font=_font(9, "bold"),
            )
            button.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5) if mode == "single" else (5, 0))
            self._person_mode_buttons[mode] = button
        self.person_description_var = tk.StringVar()
        tk.Label(
            parent,
            textvariable=self.person_description_var,
            bg=PANEL_COLOR,
            fg=MUTED_COLOR,
            font=_font(8),
            justify="left",
            anchor="w",
            wraplength=336,
        ).pack(fill=tk.X)

    def _build_help_strip(self, parent: tk.Widget) -> None:
        strip = tk.Frame(parent, bg=SOFT_PANEL)
        strip.pack(side=tk.BOTTOM, fill=tk.X, pady=(8, 0))
        text_group = tk.Frame(strip, bg=SOFT_PANEL)
        text_group.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(10, 4), pady=7)
        tk.Label(
            text_group,
            text="拍摄建议",
            bg=SOFT_PANEL,
            fg=INK_COLOR,
            font=_font(8, "bold"),
        ).pack(anchor="w")
        tk.Label(
            text_group,
            text="光线充足，正对镜头，保留头部与肩部。",
            bg=SOFT_PANEL,
            fg=MUTED_COLOR,
            font=_font(8),
        ).pack(anchor="w", pady=(1, 0))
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
            padx=9,
            pady=6,
            cursor="hand2",
            takefocus=0,
            font=_font(8, "bold"),
        ).pack(side=tk.RIGHT, padx=(4, 9), pady=9)

    def _make_background_thumbnail(self, path: Path, size: tuple[int, int]) -> ImageTk.PhotoImage:
        with Image.open(path) as source:
            image = ImageOps.fit(source.convert("RGB"), size, Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(image)
        self._thumbnails.append(photo)
        return photo

    def _make_accessory_thumbnail(self, path: Path, size: tuple[int, int]) -> ImageTk.PhotoImage:
        with Image.open(path) as source:
            accessory = source.convert("RGBA")
            accessory.thumbnail((size[0] - 12, size[1] - 4), Image.Resampling.LANCZOS)
        canvas = Image.new("RGBA", size, (245, 247, 245, 255))
        offset = ((size[0] - accessory.width) // 2, (size[1] - accessory.height) // 2)
        canvas.alpha_composite(accessory, offset)
        photo = ImageTk.PhotoImage(canvas.convert("RGB"))
        self._thumbnails.append(photo)
        return photo

    def _bind_shortcuts(self) -> None:
        self.root.bind("<KeyPress-space>", self._on_space_key)
        self.root.bind("<KeyPress-b>", self._on_background_key)
        self.root.bind("<KeyPress-B>", self._on_background_key)
        self.root.bind("<KeyPress-g>", self._on_glasses_key)
        self.root.bind("<KeyPress-G>", self._on_glasses_key)
        self.root.bind("<KeyPress-m>", self._on_person_mode_key)
        self.root.bind("<KeyPress-M>", self._on_person_mode_key)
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
        try:
            saved = self._settings_store.save(normalized)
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
            dimmed = settings.background_mode == "blur"
            background = CARD_DISABLED_BG if dimmed and not selected else CARD_BG
            card_info["card"].configure(
                bg=background,
                highlightbackground=PRIMARY_COLOR if selected else LINE_COLOR,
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
        background_text = "虚化" if settings.background_mode == "blur" else background_option.name
        if settings.glasses_enabled:
            glasses_text = accessory_option.name
        else:
            glasses_text = "关闭"
        person_text = "多人同框" if settings.glasses_mode == "multi" else "单人主体"
        self.mode_summary_var.set(f"背景：{background_text} · 眼镜：{glasses_text} · {person_text}")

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

    def _set_status(self, text: str, tone: str = "neutral") -> None:
        palette = {
            "neutral": ("#E7ECE8", PRIMARY_COLOR),
            "ok": ("#DDEDE6", PRIMARY_COLOR),
            "warning": ("#F4E8D3", AMBER_COLOR),
            "error": ("#F8E2DD", "#A63A2B"),
        }
        background, foreground = palette.get(tone, palette["neutral"])
        self.status_pill.configure(text=text, bg=background, fg=foreground)

    def _set_hint(self, text: str, timeout_ms: int | None = None) -> None:
        if self._hint_job is not None:
            try:
                self.root.after_cancel(self._hint_job)
            except tk.TclError:
                pass
            self._hint_job = None
        self.hint_var.set(text)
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
        self._mailbox = PreviewMailbox()
        self._worker_active = True
        self._worker_state = "starting"
        self._close_after_worker = False
        self.retry_button.pack_forget()
        self.capture_button.configure(state=tk.DISABLED, text="拍照保存  Space")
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
            camera = CameraReader(index=0, width=WORK_WIDTH, height=WORK_HEIGHT, fps=30.0)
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
                        saved_path = self._photo_store.save(render_output.frame)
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
        self.capture_button.configure(state=tk.NORMAL, text="拍照保存  Space")
        self._set_default_hint()

    def _handle_worker_error(self, event: dict[str, Any]) -> None:
        self._worker_state = "error"
        self._capture_pending = False
        self._capture_event.clear()
        was_running = bool(event.get("running"))
        message = str(event.get("message", "预览启动失败。"))
        self.capture_button.configure(state=tk.DISABLED, text="拍照保存  Space")
        self._set_status("预览中断" if was_running else "启动失败", "error")
        self._placeholder(
            f"{'预览已中断' if was_running else '无法启动实时预览'}\n\n"
            f"{message}\n\n请检查设备或素材后点击“重试”。"
        )
        self._set_hint(f"错误：{message}")
        if not self.retry_button.winfo_ismapped():
            self.retry_button.pack(side=tk.LEFT, padx=(10, 0), pady=7)

    def _handle_worker_stopped(self) -> None:
        self._worker_active = False
        if self._close_after_worker and self._closing:
            self._cancel_close_deadline()
            self._cancel_polling(keep_events=False)
            try:
                self.root.destroy()
            except tk.TclError:
                pass

    def _request_capture(self) -> None:
        if self._closing or self._worker_state != "running" or self._capture_pending:
            return
        self._capture_pending = True
        self._capture_event.set()
        self.capture_button.configure(state=tk.DISABLED, text="正在保存…")
        self._set_hint("正在保存当前画面…")

    def _handle_photo_saved(self, event: dict[str, Any]) -> None:
        self._capture_pending = False
        if self._closing:
            return
        if self._worker_state == "running":
            self.capture_button.configure(state=tk.NORMAL, text="拍照保存  Space")
        path = Path(str(event.get("path", "")))
        self._photo_count += 1
        self._last_photo_path = path
        self._set_status("预览中", "ok")
        self._set_hint(
            f"照片已保存（第 {self._photo_count} 张）：{path.name}",
            timeout_ms=4500,
        )
        self._trigger_capture_flash()

    def _trigger_capture_flash(self) -> None:
        if self._closing:
            return
        self._cancel_job("_flash_job")
        if self._last_preview_image is None:
            base = Image.new("RGB", (PREVIEW_WIDTH, PREVIEW_HEIGHT), PREVIEW_BG)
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
        self._capture_pending = False
        if self._closing:
            return
        if self._worker_state == "running":
            self.capture_button.configure(state=tk.NORMAL, text="拍照保存  Space")
        message = str(event.get("message", "照片保存失败。"))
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
            preview = cv2.resize(
                frame,
                (PREVIEW_WIDTH, PREVIEW_HEIGHT),
                interpolation=cv2.INTER_AREA,
            )
            rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
            preview_image = Image.fromarray(rgb)
            preview_photo = ImageTk.PhotoImage(preview_image)
            self._last_preview_image = preview_image
            self._last_preview_photo = preview_photo
            if not self._flash_active:
                self._photo = preview_photo
                self.preview_label.configure(image=self._photo, text="")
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

    def _shortcut_blocked(self) -> bool:
        return bool(self._help_window is not None and self._help_window.winfo_exists())

    def _on_space_key(self, _event: tk.Event) -> str:
        if not self._shortcut_blocked():
            self._request_capture()
        return "break"

    def _on_background_key(self, _event: tk.Event) -> str:
        if not self._shortcut_blocked() and not self._closing:
            current = self._settings_snapshot().background_mode
            self._change_background_mode("blur" if current == "replace" else "replace")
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
        window = tk.Toplevel(self.root)
        self._help_window = window
        window.title("操作说明")
        window.configure(bg=PANEL_COLOR)
        window.resizable(False, False)
        window.transient(self.root)
        window.protocol("WM_DELETE_WINDOW", self._close_help)

        header = tk.Frame(window, bg=PRIMARY_COLOR, height=66)
        header.pack(fill=tk.X)
        header.pack_propagate(False)
        tk.Label(
            header,
            text="操作说明",
            bg=PRIMARY_COLOR,
            fg="#FFFFFF",
            font=_font(15, "bold"),
        ).pack(anchor="w", padx=24, pady=(12, 0))
        tk.Label(
            header,
            text="从选择效果到保存照片，只需三步。",
            bg=PRIMARY_COLOR,
            fg="#DCEBE5",
            font=_font(9),
        ).pack(anchor="w", padx=24)

        content = tk.Frame(window, bg=PANEL_COLOR)
        content.pack(fill=tk.BOTH, expand=True, padx=24, pady=18)

        tk.Label(
            content,
            text="拍摄流程",
            bg=PANEL_COLOR,
            fg=INK_COLOR,
            font=_font(10, "bold"),
        ).pack(anchor="w")
        steps = (
            "1. 允许摄像头权限，等待实时预览出现；右侧选择背景和 AR 眼镜。",
            "2. 选择“单人主体”或“多人同框”，让脸部和肩部保持在画面内。",
            "3. 点击“拍照保存”或按空格键；照片会保存到 output/photos。",
        )
        for line in steps:
            tk.Label(
                content,
                text=line,
                bg=PANEL_COLOR,
                fg=MUTED_COLOR,
                font=_font(9),
                justify="left",
                anchor="w",
                wraplength=540,
            ).pack(fill=tk.X, pady=(5, 0))

        tk.Frame(content, height=1, bg=LINE_COLOR).pack(fill=tk.X, pady=14)
        tk.Label(
            content,
            text="快捷键",
            bg=PANEL_COLOR,
            fg=INK_COLOR,
            font=_font(10, "bold"),
        ).pack(anchor="w")
        shortcuts = (
            ("Space", "拍照保存"),
            ("B", "切换背景替换 / 背景虚化"),
            ("G", "开启或关闭 AR 眼镜"),
            ("M", "切换单人主体 / 多人同框"),
            ("1 - 3", "选择背景，并切回替换模式"),
            ("4 - 6", "选择眼镜样式，并开启眼镜"),
            ("F1", "打开或关闭本说明"),
            ("Esc", "关闭说明；无弹窗时退出程序"),
        )
        grid = tk.Frame(content, bg=PANEL_COLOR)
        grid.pack(fill=tk.X, pady=(6, 0))
        for row, (key, action) in enumerate(shortcuts):
            key_label = tk.Label(
                grid,
                text=key,
                bg=SOFT_PANEL,
                fg=INK_COLOR,
                font=("Consolas", 9, "bold"),
                padx=8,
                pady=4,
                width=9,
            )
            key_label.grid(row=row, column=0, sticky="w", pady=3)
            tk.Label(
                grid,
                text=action,
                bg=PANEL_COLOR,
                fg=MUTED_COLOR,
                font=_font(9),
            ).grid(row=row, column=1, sticky="w", padx=(12, 0), pady=3)

        tk.Frame(content, height=1, bg=LINE_COLOR).pack(fill=tk.X, pady=14)
        tk.Label(
            content,
            text="使用提示：保持室内光线均匀，人物距离镜头约 0.6–1.2 米；"
            "多人同框时请避免彼此遮挡。配置会自动保存，下次启动继续沿用。",
            bg=PANEL_COLOR,
            fg=MUTED_COLOR,
            font=_font(9),
            justify="left",
            anchor="w",
            wraplength=540,
        ).pack(fill=tk.X)

        footer = tk.Frame(window, bg=PANEL_COLOR)
        footer.pack(fill=tk.X, padx=24, pady=(0, 20))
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
            padx=20,
            pady=9,
            cursor="hand2",
            takefocus=0,
            font=_font(9, "bold"),
        ).pack(side=tk.RIGHT)

        window.update_idletasks()
        width = 620
        height = max(600, window.winfo_reqheight())
        x = self.root.winfo_rootx() + max(0, (self.root.winfo_width() - width) // 2)
        y = self.root.winfo_rooty() + max(0, (self.root.winfo_height() - height) // 2)
        window.geometry(f"{width}x{height}+{x}+{y}")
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

from __future__ import annotations

import queue
import threading
import time
import math
import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path

from PIL import Image, ImageTk

from .board_model import BoardModel
from .config import CONFIG, OUTPUT_DIR, UI_COLORS as C
from .controller import (
    EventType,
    GestureController,
    GestureEvent,
    GestureMode,
)
from .exporter import export_png
from .gestures import GestureObservation
from .runtime import prepare_runtime_environment
from .tools import ToolState
from .tracker import CameraPacket, CameraWorker
from .viewport import Viewport
from .wheel import RadialWheel

FONT = "Microsoft YaHei UI"


class AirBoardApp:
    def __init__(self, root: tk.Tk, camera_index: int = 0) -> None:
        self.root = root
        self.camera_index = camera_index
        self.root.title("隔空批注 · 手势互动白板")
        self.root.geometry("1420x840")
        self.root.minsize(1180, 720)
        self.root.configure(bg=C["window"])

        self.board = BoardModel()
        self.tools = ToolState()
        self.wheel = RadialWheel(len(self.tools.slots))
        self.controller = GestureController(self.wheel)
        self.viewport = Viewport(800, 500)

        self.packets: queue.Queue[CameraPacket] = queue.Queue(maxsize=2)
        self.stop_event = threading.Event()
        self.worker: CameraWorker | None = None
        self.running = False
        self.closing = False
        self.latest_packet: CameraPacket | None = None
        self._preview_photo: ImageTk.PhotoImage | None = None
        self._preview_rect: tuple[int, int, int, int] = (0, 0, 336, 189)
        self._toast_after: str | None = None
        self._toast_text = ""

        self._build_ui()
        self._bind_shortcuts()
        self._refresh_controls()
        self._draw_preview_placeholder("摄像头未开启")
        self.root.after(15, self._poll_camera)

    # ------------------------------------------------------------------ layout
    def _button(
        self,
        parent: tk.Misc,
        text: str,
        command,
        *,
        primary: bool = False,
        width: int | None = None,
    ) -> tk.Button:
        background = C["accent"] if primary else C["surface_alt"]
        foreground = "#FFFFFF" if primary else C["ink"]
        active_bg = C["accent_hover"] if primary else C["accent_soft"]
        button = tk.Button(
            parent,
            text=text,
            command=command,
            width=width,
            font=(FONT, 10, "bold" if primary else "normal"),
            bg=background,
            fg=foreground,
            activebackground=active_bg,
            activeforeground=foreground,
            disabledforeground="#A3AEA9",
            relief=tk.FLAT,
            bd=0,
            highlightthickness=0,
            padx=14,
            pady=8,
            cursor="hand2",
        )
        return button

    def _build_ui(self) -> None:
        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        self._build_header()
        main = tk.Frame(self.root, bg=C["window"])
        main.grid(row=1, column=0, sticky="nsew", padx=14, pady=(12, 10))
        main.grid_rowconfigure(0, weight=1)
        main.grid_columnconfigure(1, weight=1)
        self._build_left_panel(main)
        self._build_board(main)
        self._build_camera_panel(main)
        self._build_status_bar()

    def _build_header(self) -> None:
        header = tk.Frame(self.root, bg=C["surface"], height=68)
        header.grid(row=0, column=0, sticky="ew")
        header.grid_propagate(False)

        brand = tk.Frame(header, bg=C["surface"])
        brand.pack(side=tk.LEFT, padx=22, pady=10)
        mark = tk.Canvas(
            brand, width=36, height=36, bg=C["accent"], highlightthickness=0
        )
        mark.pack(side=tk.LEFT, padx=(0, 10))
        mark.create_line(11, 24, 16, 12, 22, 21, 26, 16, fill="#FFFFFF", width=3,
                         capstyle=tk.ROUND, joinstyle=tk.ROUND)
        titles = tk.Frame(brand, bg=C["surface"])
        titles.pack(side=tk.LEFT)
        tk.Label(
            titles,
            text="隔空批注",
            font=(FONT, 15, "bold"),
            bg=C["surface"],
            fg=C["ink"],
        ).pack(anchor="w")
        tk.Label(
            titles,
            text="AIRBOARD",
            font=(FONT, 8, "bold"),
            bg=C["surface"],
            fg=C["accent"],
        ).pack(anchor="w")

        actions = tk.Frame(header, bg=C["surface"])
        actions.pack(side=tk.RIGHT, padx=20, pady=14)
        self.current_tool_label = tk.Label(
            actions,
            text="",
            font=(FONT, 10),
            bg=C["surface"],
            fg=C["muted"],
        )
        self.current_tool_label.pack(side=tk.LEFT, padx=(0, 16))
        self.new_button = self._button(actions, "新建", self._new_board)
        self.new_button.pack(side=tk.LEFT, padx=(0, 8))
        self.undo_button = self._button(actions, "撤销", self._undo)
        self.undo_button.pack(side=tk.LEFT, padx=(0, 8))
        self.redo_button = self._button(actions, "重做", self._redo)
        self.redo_button.pack(side=tk.LEFT, padx=(0, 8))
        self.save_button = self._button(
            actions, "保存 PNG", self._save_png, primary=True
        )
        self.save_button.pack(side=tk.LEFT)

    def _build_left_panel(self, parent: tk.Misc) -> None:
        panel = tk.Frame(
            parent,
            bg=C["surface"],
            width=224,
            highlightbackground=C["border"],
            highlightthickness=1,
        )
        panel.grid(row=0, column=0, sticky="ns", padx=(0, 12))
        panel.grid_propagate(False)
        panel.pack_propagate(False)

        tk.Label(
            panel,
            text="工具",
            font=(FONT, 9, "bold"),
            bg=C["surface"],
            fg=C["muted"],
        ).pack(anchor="w", padx=18, pady=(20, 10))

        self.tool_buttons: list[tk.Button] = []
        for index, slot in enumerate(self.tools.slots):
            resolved = self.tools.resolve(index)
            button = tk.Button(
                panel,
                text=f"●   {slot.label}",
                command=lambda i=index: self._select_tool_mouse(i),
                font=(FONT, 11),
                bg=C["surface"],
                fg=resolved.color if resolved.kind == "brush" else C["muted"],
                activebackground=C["accent_soft"],
                activeforeground=C["ink"],
                relief=tk.FLAT,
                bd=0,
                highlightthickness=0,
                anchor="w",
                padx=15,
                pady=10,
                cursor="hand2",
            )
            button.pack(fill=tk.X, padx=12, pady=2)
            self.tool_buttons.append(button)

        separator = tk.Frame(panel, height=1, bg=C["border"])
        separator.pack(fill=tk.X, padx=18, pady=(18, 14))
        tk.Label(
            panel,
            text="画布",
            font=(FONT, 9, "bold"),
            bg=C["surface"],
            fg=C["muted"],
        ).pack(anchor="w", padx=18)
        tk.Label(
            panel,
            text="1600 × 1000",
            font=(FONT, 11, "bold"),
            bg=C["surface"],
            fg=C["ink"],
        ).pack(anchor="w", padx=18, pady=(5, 0))
        tk.Label(
            panel,
            text="固定逻辑尺寸",
            font=(FONT, 9),
            bg=C["surface"],
            fg=C["muted"],
        ).pack(anchor="w", padx=18, pady=(3, 0))

    def _build_board(self, parent: tk.Misc) -> None:
        self.board_canvas = tk.Canvas(
            parent,
            bg=C["canvas_surround"],
            highlightthickness=0,
            bd=0,
        )
        self.board_canvas.grid(row=0, column=1, sticky="nsew")
        self.board_canvas.bind("<Configure>", lambda _event: self._redraw_board())

    def _build_camera_panel(self, parent: tk.Misc) -> None:
        panel = tk.Frame(parent, bg=C["camera_panel"], width=360)
        panel.grid(row=0, column=2, sticky="ns", padx=(12, 0))
        panel.grid_propagate(False)
        panel.pack_propagate(False)

        top = tk.Frame(panel, bg=C["camera_panel"])
        top.pack(fill=tk.X, padx=14, pady=(16, 10))
        tk.Label(
            top,
            text="摄像头",
            font=(FONT, 11, "bold"),
            bg=C["camera_panel"],
            fg="#FFFFFF",
        ).pack(side=tk.LEFT)
        self.fps_label = tk.Label(
            top,
            text="0 FPS",
            font=(FONT, 9),
            bg=C["camera_panel"],
            fg=C["camera_muted"],
        )
        self.fps_label.pack(side=tk.RIGHT)

        self.preview_canvas = tk.Canvas(
            panel,
            width=336,
            height=189,
            bg="#131815",
            highlightthickness=0,
            bd=0,
        )
        self.preview_canvas.pack(padx=12)
        self.preview_canvas.bind("<Configure>", self._on_preview_resize)

        self.status_pill = tk.Label(
            panel,
            text="摄像头未开启",
            font=(FONT, 10, "bold"),
            bg=C["wheel_idle"],
            fg="#DDE7E2",
            pady=9,
        )
        self.status_pill.pack(fill=tk.X, padx=12, pady=(12, 8))

        self.camera_button = self._button(
            panel, "开启摄像头", self._toggle_camera, primary=True
        )
        self.camera_button.pack(fill=tk.X, padx=12)

        self.camera_error_label = tk.Label(
            panel,
            text="",
            font=(FONT, 9),
            bg=C["camera_panel"],
            fg="#F6C27A",
            justify=tk.LEFT,
            wraplength=320,
        )
        self.camera_error_label.pack(fill=tk.X, padx=14, pady=(10, 0))

    def _build_status_bar(self) -> None:
        bar = tk.Frame(self.root, bg=C["window"], height=30)
        bar.grid(row=2, column=0, sticky="ew", padx=18, pady=(0, 8))
        self.save_state_label = tk.Label(
            bar,
            text="未保存",
            font=(FONT, 9),
            bg=C["window"],
            fg=C["muted"],
        )
        self.save_state_label.pack(side=tk.LEFT)
        self.toast_label = tk.Label(
            bar,
            text="",
            font=(FONT, 9, "bold"),
            bg=C["window"],
            fg=C["accent"],
        )
        self.toast_label.pack(side=tk.LEFT, padx=18)
        self.view_label = tk.Label(
            bar,
            text="视图 100%",
            font=(FONT, 9),
            bg=C["window"],
            fg=C["muted"],
        )
        self.view_label.pack(side=tk.RIGHT)

    def _bind_shortcuts(self) -> None:
        self.root.bind("<Control-z>", self._event_undo)
        self.root.bind("<Control-Z>", self._event_undo)
        self.root.bind("<Control-y>", self._event_redo)
        self.root.bind("<Control-Y>", self._event_redo)
        self.root.bind("<Control-s>", self._event_save)
        self.root.bind("<Control-n>", self._event_new)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # -------------------------------------------------------------- tool state
    def _select_tool_mouse(self, index: int) -> None:
        self._set_tool(index)
        self._show_toast(self.tools.current_tool.label)

    def _set_tool(self, index: int) -> None:
        self.tools.select(index)
        self._refresh_controls()
        self._update_cursor()

    def _refresh_controls(self) -> None:
        current = self.tools.current_tool
        self.current_tool_label.configure(text=f"当前工具  /  {current.label}")
        self.undo_button.configure(
            state=tk.NORMAL if self.board.can_undo and not self.board.drawing else tk.DISABLED
        )
        self.redo_button.configure(
            state=tk.NORMAL if self.board.can_redo and not self.board.drawing else tk.DISABLED
        )
        for index, button in enumerate(self.tool_buttons):
            resolved = self.tools.resolve(index)
            selected = index == self.tools.current_index
            button.configure(
                bg=C["accent_soft"] if selected else C["surface"],
                fg=resolved.color if resolved.kind == "brush" else C["muted"],
                font=(FONT, 11, "bold" if selected else "normal"),
            )
        self.save_state_label.configure(
            text="有未保存修改" if self.board.dirty else "已保存"
        )

    def _show_toast(self, text: str) -> None:
        self._toast_text = text
        self.toast_label.configure(text=text)
        if self._toast_after is not None:
            try:
                self.root.after_cancel(self._toast_after)
            except tk.TclError:
                pass
        self._toast_after = self.root.after(1600, self._clear_toast)

    def _clear_toast(self) -> None:
        self._toast_after = None
        self.toast_label.configure(text="")

    # ------------------------------------------------------------------ drawing
    def _redraw_board(self) -> None:
        canvas = self.board_canvas
        canvas.delete("all")
        width = max(1, canvas.winfo_width())
        height = max(1, canvas.winfo_height())
        self.viewport = Viewport(width, height)
        ox, oy = self.viewport.origin
        scale = self.viewport.scale
        right = ox + CONFIG.logical_width * scale
        bottom = oy + CONFIG.logical_height * scale
        canvas.create_rectangle(
            ox - 2,
            oy - 2,
            right + 2,
            bottom + 2,
            fill=C["surface"],
            outline=C["border"],
            width=1,
        )

        for stroke in self.board.iter_render_strokes():
            points = [self.viewport.logical_to_screen(point) for point in stroke.points]
            line_width = max(1.2, stroke.width * scale)
            if len(points) == 1:
                x, y = points[0]
                radius = max(1.2, line_width / 2.0)
                canvas.create_oval(
                    x - radius,
                    y - radius,
                    x + radius,
                    y + radius,
                    fill=stroke.color,
                    outline=stroke.color,
                )
                continue
            flat = [value for point in points for value in point]
            canvas.create_line(
                *flat,
                fill=stroke.color,
                width=line_width,
                capstyle=tk.ROUND,
                joinstyle=tk.ROUND,
            )

        active = self.board.active_tool
        if active is not None and active.kind == "eraser" and self.board.active_points:
            x, y = self.viewport.logical_to_screen(self.board.active_points[-1])
            radius = max(7.0, active.width * scale / 2.0)
            canvas.create_oval(
                x - radius,
                y - radius,
                x + radius,
                y + radius,
                outline=C["warm"],
                width=2,
                dash=(4, 3),
            )
        self._update_cursor()
        self.view_label.configure(text="视图 100%")

    def _update_cursor(self) -> None:
        canvas = self.board_canvas
        if not hasattr(self, "board_canvas"):
            return
        canvas.delete("hand_cursor")
        packet = self.latest_packet
        if packet is None or packet.observation is None or not self.running:
            return
        if self.controller.mode in (GestureMode.PALM_HOLD, GestureMode.WHEEL_OPEN):
            return
        obs = packet.observation
        if (
            self.controller.mode == GestureMode.DRAWING
            and self.controller.stroke_point is not None
        ):
            logical = self.controller.stroke_point
        else:
            pointer = obs.pointer()
            nx, ny = pointer[0] / obs.aspect, pointer[1]
            logical = (
                max(0.0, min(1.0, nx)) * CONFIG.logical_width,
                max(0.0, min(1.0, ny)) * CONFIG.logical_height,
            )
        x, y = self.viewport.logical_to_screen(logical)
        current = self.tools.current_tool
        scale = self.viewport.scale
        if current.kind == "eraser":
            radius = max(9.0, current.width * scale / 2.0)
            color = C["warm"]
        else:
            radius = max(7.0, current.width * scale / 2.0 + 4.0)
            color = C["accent"]
        canvas.create_oval(
            x - radius,
            y - radius,
            x + radius,
            y + radius,
            outline=color,
            width=2,
            tags="hand_cursor",
        )
        canvas.tag_raise("hand_cursor")

    def _apply_events(self, events: list[GestureEvent]) -> None:
        redraw = False
        controls_changed = False
        for event in events:
            if event.kind == EventType.STROKE_START and event.point is not None:
                self.board.begin_stroke(self.tools.current_tool, event.point)
                redraw = True
                controls_changed = True
            elif event.kind == EventType.STROKE_MOVE and event.point is not None:
                self.board.move_stroke(event.point)
                redraw = True
            elif event.kind == EventType.STROKE_END:
                self.board.end_stroke()
                redraw = True
                controls_changed = True
            elif event.kind == EventType.TOOL_SELECTED and event.tool_index is not None:
                self.tools.select(event.tool_index)
                self._refresh_controls()
                self._show_toast(f"已切换到 {self.tools.current_tool.label}")
                controls_changed = True
            elif event.kind == EventType.WHEEL_CANCEL:
                controls_changed = True
        if redraw:
            self._redraw_board()
        if controls_changed:
            self._refresh_controls()

    def _undo(self) -> None:
        if self.board.undo():
            self._after_history_change()
            self._show_toast("已撤销")

    def _redo(self) -> None:
        if self.board.redo():
            self._after_history_change()
            self._show_toast("已恢复")

    def _after_history_change(self) -> None:
        self._redraw_board()
        self._refresh_controls()

    def _new_board(self) -> None:
        self._apply_events(self.controller.reset())
        if self.board.dirty:
            choice = messagebox.askyesnocancel(
                "新建白板",
                "当前白板有未保存的更改，是否先保存？",
                parent=self.root,
            )
            if choice is None:
                return
            if choice and not self._save_png():
                return
        self.board.reset()
        self.board.mark_saved()
        self._redraw_board()
        self._refresh_controls()
        self._show_toast("已新建白板")

    def _save_png(self) -> bool:
        if self.board.drawing:
            self._apply_events(self.controller.reset())
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        default_name = time.strftime("airboard-%Y%m%d-%H%M%S.png")
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="保存白板",
            initialdir=str(OUTPUT_DIR),
            initialfile=default_name,
            defaultextension=".png",
            filetypes=[("PNG 图片", "*.png")],
        )
        if not path:
            return False
        try:
            saved = export_png(self.board, Path(path))
        except Exception as error:
            messagebox.showerror("保存失败", f"无法保存图片：\n{error}", parent=self.root)
            return False
        self.board.mark_saved()
        self._refresh_controls()
        self._show_toast(f"已保存到 {saved.name}")
        return True

    # ------------------------------------------------------------------- camera
    def _on_preview_resize(self, _event: tk.Event) -> None:
        if not self.running or self.latest_packet is None:
            self._draw_preview_placeholder("摄像头未开启")

    def _toggle_camera(self) -> None:
        if self.running:
            self._stop_camera()
        else:
            self._start_camera()

    def _drain_packets(self) -> None:
        while True:
            try:
                self.packets.get_nowait()
            except queue.Empty:
                break

    def _start_camera(self) -> None:
        if self.running:
            return
        self._drain_packets()
        self.stop_event.clear()
        self.latest_packet = None
        self.camera_error_label.configure(text="")
        self.worker = CameraWorker(
            camera_index=self.camera_index,
            packets=self.packets,
            stop_event=self.stop_event,
        )
        self.running = True
        self.worker.start()
        self.camera_button.configure(text="停止摄像头")
        self._draw_preview_placeholder("正在连接摄像头…")
        self._set_status("正在连接…", C["wheel_idle"], "#DDE7E2")

    def _stop_camera(self) -> None:
        if self.worker is not None:
            self.stop_event.set()
            self.worker.join(timeout=1.5)
        self.worker = None
        if self.running:
            self._apply_events(self.controller.reset())
        self.running = False
        self.latest_packet = None
        self._drain_packets()
        self.camera_button.configure(text="开启摄像头")
        self.fps_label.configure(text="0 FPS")
        self.camera_error_label.configure(text="")
        self._draw_preview_placeholder("摄像头未开启")
        self._set_status("摄像头未开启", C["wheel_idle"], "#DDE7E2")
        self._redraw_board()
        self._refresh_controls()

    def _handle_camera_error(self, message: str) -> None:
        if self.worker is not None:
            self.worker.join(timeout=0.5)
        self.worker = None
        self._apply_events(self.controller.reset())
        self.running = False
        self.latest_packet = None
        self.camera_button.configure(text="重试开启")
        self.fps_label.configure(text="0 FPS")
        self.camera_error_label.configure(text=message)
        self._draw_preview_placeholder("摄像头不可用")
        self._set_status("摄像头不可用", "#4A2B20", "#FFD0B5")
        self._redraw_board()
        self._refresh_controls()

    def _poll_camera(self) -> None:
        if self.closing:
            return
        latest: CameraPacket | None = None
        while True:
            try:
                latest = self.packets.get_nowait()
            except queue.Empty:
                break
        if latest is not None and self.running:
            if latest.error:
                if not self.stop_event.is_set():
                    self._handle_camera_error(latest.error)
            else:
                self.latest_packet = latest
                events = self.controller.update(latest.observation, latest.timestamp)
                self._apply_events(events)
                self._update_preview(latest)
                self._update_status()
                self.fps_label.configure(text=f"{int(round(latest.fps))} FPS")
                self._update_cursor()
        self.root.after(15, self._poll_camera)

    def _update_preview(self, packet: CameraPacket) -> None:
        if packet.frame_rgb is None:
            return
        canvas = self.preview_canvas
        cw = max(1, canvas.winfo_width())
        ch = max(1, canvas.winfo_height())
        if cw <= 1 or ch <= 1:
            cw, ch = 336, 189
        image = Image.fromarray(packet.frame_rgb)
        iw, ih = image.size
        scale = min(cw / iw, ch / ih)
        dw, dh = max(1, int(iw * scale)), max(1, int(ih * scale))
        x0, y0 = (cw - dw) // 2, (ch - dh) // 2
        resized = image.resize((dw, dh), Image.Resampling.BILINEAR)
        self._preview_photo = ImageTk.PhotoImage(resized)
        self._preview_rect = (x0, y0, dw, dh)

        canvas.delete("all")
        canvas.create_image(cw // 2, ch // 2, image=self._preview_photo)
        obs = packet.observation
        if obs is not None:
            self._draw_progress(obs, x0, y0, dw, dh)
        if self.controller.mode == GestureMode.WHEEL_OPEN:
            self._draw_wheel(cw // 2, ch // 2)

    def _draw_progress(
        self, obs: GestureObservation, x0: int, y0: int, dw: int, dh: int
    ) -> None:
        if self.controller.mode != GestureMode.PALM_HOLD:
            return
        nx, ny = obs.normalized_palm_center()
        x = x0 + nx * dw
        y = y0 + ny * dh
        radius = 18
        canvas = self.preview_canvas
        canvas.create_oval(
            x - radius,
            y - radius,
            x + radius,
            y + radius,
            outline=C["wheel_outline"],
            width=3,
        )
        if self.controller.palm_progress > 0:
            extent = -359.9 * self.controller.palm_progress
            canvas.create_arc(
                x - radius,
                y - radius,
                x + radius,
                y + radius,
                start=90,
                extent=extent,
                style=tk.ARC,
                outline="#5EEAD4",
                width=4,
            )

    def _draw_wheel(self, cx: int, cy: int) -> None:
        canvas = self.preview_canvas
        canvas.create_oval(
            cx - 83,
            cy - 83,
            cx + 83,
            cy + 83,
            fill="#1A211D",
            outline=C["wheel_outline"],
            width=1,
        )
        slots = self.tools.slots
        count = len(slots)
        orbit = 56 if count <= 6 else 59
        for index, slot in enumerate(slots):
            angle = -1.5707963267948966 + index * 6.283185307179586 / count
            x = cx + orbit * math.cos(angle)
            y = cy + orbit * math.sin(angle)
            resolved = self.tools.resolve(index)
            target = self.controller.wheel_target == index
            current = self.tools.current_index == index
            radius = 28 if target else 21
            fill = resolved.color if resolved.kind == "brush" else "#CBD5D1"
            text_color = "#17211D" if slot.key == "eraser" else "#FFFFFF"
            outline = "#FFFFFF" if target else (C["warm"] if current else C["wheel_outline"])
            outline_width = 4 if target else (2 if current else 1)
            canvas.create_oval(
                x - radius,
                y - radius,
                x + radius,
                y + radius,
                fill=fill,
                outline=outline,
                width=outline_width,
            )
            canvas.create_text(
                x,
                y,
                text=slot.label,
                fill=text_color,
                font=(FONT, 9 if target else 8, "bold" if target else "normal"),
            )
            if current and not target:
                canvas.create_oval(
                    x + radius - 7,
                    y + radius - 7,
                    x + radius + 1,
                    y + radius + 1,
                    fill="#F6C453",
                    outline="#1A211D",
                    width=1,
                )

    def _draw_preview_placeholder(self, message: str) -> None:
        canvas = self.preview_canvas
        canvas.delete("all")
        cw = max(1, canvas.winfo_width())
        ch = max(1, canvas.winfo_height())
        if cw <= 1 or ch <= 1:
            cw, ch = 336, 189
        cx, cy = cw // 2, ch // 2 - 8
        canvas.create_rectangle(
            cx - 23, cy - 15, cx + 23, cy + 15, outline="#607169", width=2
        )
        canvas.create_polygon(
            cx + 23, cy - 8, cx + 34, cy - 13, cx + 34, cy + 13, cx + 23, cy + 8,
            outline="#607169", fill="", width=2
        )
        canvas.create_oval(cx - 7, cy - 7, cx + 7, cy + 7, outline="#607169", width=2)
        canvas.create_text(
            cw // 2,
            cy + 48,
            text=message,
            fill=C["camera_muted"],
            font=(FONT, 10),
        )

    def _update_status(self) -> None:
        mode = self.controller.mode
        obs = self.latest_packet.observation if self.latest_packet else None
        if mode == GestureMode.DRAWING:
            label = "擦除中" if self.tools.current_tool.kind == "eraser" else "书写中"
            color, fg = "#0B5D57", "#E6FFFA"
        elif mode == GestureMode.PALM_HOLD:
            label = f"张掌计时  {int(round(self.controller.palm_progress * 100))}%"
            color, fg = "#3C3423", "#FDE2A7"
        elif mode == GestureMode.WHEEL_OPEN:
            target = self.controller.wheel_target
            label = (
                f"选择 · {self.tools.slots[target].label}"
                if target is not None
                else "轮盘已开启"
            )
            color, fg = "#0B5D57", "#E6FFFA"
        elif mode == GestureMode.WAIT_RESET:
            label = "请先恢复手形"
            color, fg = "#4A2B20", "#FFD0B5"
        else:
            if obs is None:
                label = "等待手部进入画面"
            elif obs.is_fist:
                label = "等待手势"
            else:
                label = "等待手势"
            color, fg = C["wheel_idle"], "#DDE7E2"
        self._set_status(label, color, fg)

    def _set_status(self, text: str, background: str, foreground: str) -> None:
        self.status_pill.configure(text=text, bg=background, fg=foreground)

    # ------------------------------------------------------------------ actions
    def _event_undo(self, _event: tk.Event) -> str:
        self._undo()
        return "break"

    def _event_redo(self, _event: tk.Event) -> str:
        self._redo()
        return "break"

    def _event_save(self, _event: tk.Event) -> str:
        self._save_png()
        return "break"

    def _event_new(self, _event: tk.Event) -> str:
        self._new_board()
        return "break"

    def _on_close(self) -> None:
        if self.closing:
            return
        if self.board.dirty and not messagebox.askokcancel(
            "退出", "白板还有未保存的内容，确定退出吗？"
        ):
            return
        self.closing = True
        if self.worker is not None:
            self.stop_event.set()
            self.worker.join(timeout=1.5)
        self.root.destroy()


def run_app(camera_index: int = 0) -> None:
    prepare_runtime_environment()
    root = tk.Tk()
    AirBoardApp(root, camera_index=camera_index)
    root.mainloop()

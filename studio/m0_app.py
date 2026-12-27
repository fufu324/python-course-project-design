from __future__ import annotations

import ctypes
import os
import queue
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tkinter as tk
from PIL import Image, ImageTk

from studio.image_io import read_image
from studio.camera import CameraReader
from studio.paths import (
    DEMO_BACKGROUND_PATH,
    DEMO_GLASSES_PATH,
    FACE_MODEL_PATH,
    HAND_MODEL_PATH,
    OUTPUT_DIR,
    SEGMENTER_MODEL_PATH,
    ensure_output_dir,
)
from studio.performance import PerformanceTracker, write_json_atomic
from studio.rendering import (
    AccessoryOverlayBank,
    BackgroundCompositor,
    build_hand_protection_mask,
    isolate_subjects_mask,
    resize_cover,
    scale_overlay_pose,
)
from studio.vision import VisionProcessor

WORK_WIDTH = 960
WORK_HEIGHT = 540
PREVIEW_WIDTH = 800
PREVIEW_HEIGHT = 450
TARGET_FPS = 15.0

REPORT_PATH = OUTPUT_DIR / "m0_report.json"
PREVIEW_PATH = OUTPUT_DIR / "m0_preview.png"

BG_COLOR = "#F2F1ED"
PANEL_COLOR = "#FFFFFF"
INK_COLOR = "#1F2A27"
MUTED_COLOR = "#65736F"
ACCENT_COLOR = "#D9553F"
ACCENT_ACTIVE = "#B94331"
TEAL_COLOR = "#28766B"
AMBER_COLOR = "#B4771F"
PREVIEW_BG = "#111817"
LINE_COLOR = "#DDE3DF"
PROGRESS_ERROR_COLOR = "#C14A38"
PROGRESS_STEP_MS = 16


class PreviewMailbox:
    """Keep only the newest rendered frame so the UI never builds a backlog."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._meta: dict[str, Any] = {}
        self._generation = 0
        self._consumed_generation = 0
        self._skipped_updates = 0

    def publish(self, frame: np.ndarray, meta: dict[str, Any]) -> None:
        with self._lock:
            if self._generation > self._consumed_generation:
                self._skipped_updates += 1
            self._frame = frame
            self._meta = meta
            self._generation += 1

    def take(self) -> tuple[np.ndarray, dict[str, Any]] | None:
        with self._lock:
            if self._frame is None or self._generation == self._consumed_generation:
                return None
            frame = self._frame
            meta = dict(self._meta)
            self._consumed_generation = self._generation
            return frame, meta

    @property
    def skipped_updates(self) -> int:
        with self._lock:
            return self._skipped_updates


def advance_progress(current: float, target: float) -> float:
    """Ease the visible progress toward the next stage without overshooting."""
    current = max(0.0, min(100.0, current))
    target = max(0.0, min(100.0, target))
    if current >= target:
        return current
    step = max(0.7, (target - current) * 0.18)
    return min(target, current + step)


def close_vision_quietly(vision: VisionProcessor) -> None:
    """Best-effort release; MediaPipe native close can hang in offline setups."""
    try:
        vision.close()
    except Exception:
        pass


class M0Application:
    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title("镜间 · M0 实时合成验证")
        self.root.geometry("1160x642")
        self.root.minsize(1160, 642)
        self.root.configure(bg=BG_COLOR)
        self.root.protocol("WM_DELETE_WINDOW", self._on_window_close)

        self._events: queue.Queue[dict[str, Any]] = queue.Queue()
        self._mailbox = PreviewMailbox()
        self._stop_event = threading.Event()
        self._blur_background_event = threading.Event()
        self._glasses_enabled_event = threading.Event()
        self._glasses_enabled_event.set()
        self._multi_glasses_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._finished = False
        self._stop_requested = False
        self._close_after_finish = False
        self._photo: ImageTk.PhotoImage | None = None
        self._progress_active = False
        self._progress_value = 0.0
        self._progress_target = 0.0
        self._progress_label = ""
        self._progress_color = ACCENT_COLOR
        self._progress_job: str | None = None

        self._build_ui()
        self.root.bind("<KeyPress-b>", self._on_background_key)
        self.root.bind("<KeyPress-B>", self._on_background_key)
        self.root.bind("<KeyPress-g>", self._on_glasses_key)
        self.root.bind("<KeyPress-G>", self._on_glasses_key)
        self.root.bind("<KeyPress-m>", self._on_glasses_mode_key)
        self.root.bind("<KeyPress-M>", self._on_glasses_mode_key)
        self.root.bind("<Escape>", self._on_escape_key)
        self.root.after(80, self._start_worker)
        self.root.after(35, self._poll_events)
        self.root.after(30, self._poll_preview)

    @classmethod
    def run(cls) -> None:
        if os.name == "nt":
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(1)
            except Exception:
                pass
        app = cls()
        app.root.mainloop()
        # MediaPipe's native logger may keep offline threads alive after shutdown.
        # Camera, models, reports, and images are already closed at this point.
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        os._exit(0)

    def _build_ui(self) -> None:
        header = tk.Frame(self.root, bg=BG_COLOR, height=58)
        header.pack(fill=tk.X, padx=24, pady=(12, 0))
        header.pack_propagate(False)

        title_group = tk.Frame(header, bg=BG_COLOR)
        title_group.pack(side=tk.LEFT, fill=tk.Y)
        tk.Label(
            title_group,
            text="镜间",
            bg=BG_COLOR,
            fg=INK_COLOR,
            font=("Microsoft YaHei UI", 18, "bold"),
        ).pack(side=tk.LEFT)
        tk.Label(
            title_group,
            text="  M0 实时合成验证",
            bg=BG_COLOR,
            fg=MUTED_COLOR,
            font=("Microsoft YaHei UI", 10),
        ).pack(side=tk.LEFT, pady=(6, 0))

        self.status_pill = tk.Label(
            header,
            text="准备启动",
            bg="#E7ECE8",
            fg=TEAL_COLOR,
            font=("Microsoft YaHei UI", 9, "bold"),
            padx=14,
            pady=7,
        )
        self.status_pill.pack(side=tk.RIGHT, pady=10)

        body = tk.Frame(self.root, bg=BG_COLOR)
        body.pack(fill=tk.BOTH, expand=True, padx=24, pady=(8, 18))

        left = tk.Frame(body, bg=BG_COLOR)
        left.pack(side=tk.LEFT, fill=tk.Y)
        preview_shell = tk.Frame(
            left,
            width=PREVIEW_WIDTH,
            height=PREVIEW_HEIGHT,
            bg=PREVIEW_BG,
            highlightthickness=1,
            highlightbackground="#BFC8C4",
        )
        preview_shell.pack()
        preview_shell.pack_propagate(False)

        self.preview_label = tk.Label(
            preview_shell,
            text="正在加载模型与摄像头…",
            bg=PREVIEW_BG,
            fg="#CAD4CF",
            font=("Microsoft YaHei UI", 13),
        )
        self.preview_label.pack(fill=tk.BOTH, expand=True)

        action_bar = tk.Frame(left, bg=BG_COLOR, height=62)
        action_bar.pack(fill=tk.X, pady=(10, 0))
        action_bar.pack_propagate(False)
        self.hint_var = tk.StringVar(value="启动后请面对摄像头，缓慢左右转头并移动肩膀")
        action_left = tk.Frame(action_bar, bg=BG_COLOR)
        action_left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        tk.Label(
            action_left,
            textvariable=self.hint_var,
            bg=BG_COLOR,
            fg=MUTED_COLOR,
            font=("Microsoft YaHei UI", 9),
            anchor="w",
        ).pack(fill=tk.X, pady=(9, 0))
        self.progress_canvas = tk.Canvas(
            action_left,
            height=8,
            bg=BG_COLOR,
            highlightthickness=0,
            bd=0,
        )
        self.progress_canvas.pack(fill=tk.X, pady=(6, 0))
        self.progress_canvas.bind("<Configure>", self._on_progress_resize)

        self.finish_button = tk.Button(
            action_bar,
            text="结束并生成报告  Esc",
            command=self._request_stop,
            bg=ACCENT_COLOR,
            fg="#FFFFFF",
            activebackground=ACCENT_ACTIVE,
            activeforeground="#FFFFFF",
            relief=tk.FLAT,
            bd=0,
            padx=20,
            pady=11,
            cursor="hand2",
            font=("Microsoft YaHei UI", 10, "bold"),
        )
        self.finish_button.pack(side=tk.RIGHT, pady=8)

        rail = tk.Frame(
            body,
            width=288,
            bg=PANEL_COLOR,
            highlightthickness=1,
            highlightbackground="#D5DDD9",
        )
        rail.pack(side=tk.LEFT, fill=tk.Y, padx=(22, 0))
        rail.pack_propagate(False)

        rail_inner = tk.Frame(rail, bg=PANEL_COLOR)
        rail_inner.pack(fill=tk.BOTH, expand=True, padx=18, pady=16)

        tk.Label(
            rail_inner,
            text="实时性能",
            bg=PANEL_COLOR,
            fg=INK_COLOR,
            font=("Microsoft YaHei UI", 10, "bold"),
        ).pack(anchor="w")

        self.fps_var = tk.StringVar(value="--")
        tk.Label(
            rail_inner,
            textvariable=self.fps_var,
            bg=PANEL_COLOR,
            fg=TEAL_COLOR,
            font=("Microsoft YaHei UI", 30, "bold"),
        ).pack(anchor="w", pady=(4, 0))
        tk.Label(
            rail_inner,
            text="FPS  ·  验收目标 ≥ 15",
            bg=PANEL_COLOR,
            fg=MUTED_COLOR,
            font=("Microsoft YaHei UI", 8),
        ).pack(anchor="w")

        divider = tk.Frame(rail_inner, height=1, bg=LINE_COLOR)
        divider.pack(fill=tk.X, pady=(12, 10))

        self.latency_var = tk.StringVar(value="-- ms")
        self.p95_var = tk.StringVar(value="-- ms")
        self.frames_var = tk.StringVar(value="0")
        self.slow_var = tk.StringVar(value="0")
        for label, variable in (
            ("平均处理耗时", self.latency_var),
            ("95% 处理耗时", self.p95_var),
            ("已处理帧数", self.frames_var),
            ("慢帧数量", self.slow_var),
        ):
            row = tk.Frame(rail_inner, bg=PANEL_COLOR)
            row.pack(fill=tk.X, pady=3)
            tk.Label(
                row,
                text=label,
                bg=PANEL_COLOR,
                fg=MUTED_COLOR,
                font=("Microsoft YaHei UI", 9),
            ).pack(side=tk.LEFT)
            tk.Label(
                row,
                textvariable=variable,
                bg=PANEL_COLOR,
                fg=INK_COLOR,
                font=("Microsoft YaHei UI", 9, "bold"),
            ).pack(side=tk.RIGHT)

        tk.Frame(rail_inner, height=1, bg=LINE_COLOR).pack(fill=tk.X, pady=(10, 10))

        face_row = tk.Frame(rail_inner, bg=PANEL_COLOR)
        face_row.pack(fill=tk.X, pady=3)
        tk.Label(
            face_row,
            text="面部关键点",
            bg=PANEL_COLOR,
            fg=MUTED_COLOR,
            font=("Microsoft YaHei UI", 9),
        ).pack(side=tk.LEFT)
        self.face_value_label = tk.Label(
            face_row,
            text="等待画面",
            bg=PANEL_COLOR,
            fg=MUTED_COLOR,
            font=("Microsoft YaHei UI", 9, "bold"),
        )
        self.face_value_label.pack(side=tk.RIGHT)

        subject_row = tk.Frame(rail_inner, bg=PANEL_COLOR)
        subject_row.pack(fill=tk.X, pady=3)
        tk.Label(
            subject_row,
            text="人像分割",
            bg=PANEL_COLOR,
            fg=MUTED_COLOR,
            font=("Microsoft YaHei UI", 9),
        ).pack(side=tk.LEFT)
        self.subject_value_label = tk.Label(
            subject_row,
            text="等待画面",
            bg=PANEL_COLOR,
            fg=MUTED_COLOR,
            font=("Microsoft YaHei UI", 9, "bold"),
        )
        self.subject_value_label.pack(side=tk.RIGHT)

        self.mode_var = tk.StringVar(value="背景：替换  ·  眼镜：开")
        tk.Label(
            rail_inner,
            textvariable=self.mode_var,
            bg=PANEL_COLOR,
            fg=AMBER_COLOR,
            font=("Microsoft YaHei UI", 9, "bold"),
        ).pack(anchor="w", pady=(10, 8))

        self.background_button = self._control_button(
            rail_inner,
            "切换背景  B",
            self._toggle_background,
        )
        self.glasses_button = self._control_button(
            rail_inner,
            "眼镜：开  G",
            self._toggle_glasses,
        )
        self.glasses_mode_button = self._control_button(
            rail_inner,
            "眼镜：单人  M",
            self._toggle_glasses_mode,
        )

    @staticmethod
    def _control_button(parent: tk.Widget, text: str, command) -> tk.Button:
        button = tk.Button(
            parent,
            text=text,
            command=command,
            bg="#EEF2EF",
            fg=INK_COLOR,
            activebackground="#DFE8E3",
            activeforeground=INK_COLOR,
            relief=tk.FLAT,
            bd=0,
            pady=9,
            cursor="hand2",
            font=("Microsoft YaHei UI", 9, "bold"),
        )
        button.pack(fill=tk.X, pady=4)
        return button

    def _start_worker(self) -> None:
        if self._worker_thread is not None:
            return
        self._worker_thread = threading.Thread(target=self._worker_main, name="m0-worker", daemon=True)
        self._worker_thread.start()

    def _post(self, kind: str, **payload: Any) -> None:
        self._events.put({"kind": kind, **payload})

    def _set_status(self, text: str, *, error: bool = False) -> None:
        self.status_pill.configure(
            text=text,
            bg="#F8E2DD" if error else "#E7ECE8",
            fg="#A63A2B" if error else TEAL_COLOR,
        )

    def _on_progress_resize(self, _event: tk.Event) -> None:
        self._draw_progress()

    def _draw_progress(self) -> None:
        self.progress_canvas.delete("all")
        if not self._progress_active:
            return
        width = max(self.progress_canvas.winfo_width(), 1)
        height = max(self.progress_canvas.winfo_height(), 1)
        self.progress_canvas.create_rectangle(0, 0, width, height, fill=LINE_COLOR, outline="")
        fill_width = int(round(width * self._progress_value / 100.0))
        if fill_width > 0:
            self.progress_canvas.create_rectangle(
                0, 0, min(width, fill_width), height, fill=self._progress_color, outline=""
            )

    def _refresh_progress_hint(self) -> None:
        if self._progress_active:
            self.hint_var.set(f"{self._progress_label}  {int(round(self._progress_value))}%")

    def _activate_progress(self, percent: float, label: str) -> None:
        target = max(0.0, min(95.0, float(percent)))
        if not self._progress_active:
            self._progress_active = True
            self._progress_target = target
            self._progress_value = min(target, 3.0)
        else:
            self._progress_target = max(self._progress_target, target)
        self._progress_label = label
        self._refresh_progress_hint()
        self._draw_progress()
        if self._progress_job is None and self._progress_value < self._progress_target:
            self._progress_job = self.root.after(PROGRESS_STEP_MS, self._tick_progress)

    def _tick_progress(self) -> None:
        self._progress_job = None
        if not self._progress_active:
            return
        self._progress_value = advance_progress(self._progress_value, self._progress_target)
        self._refresh_progress_hint()
        self._draw_progress()
        if self._progress_value < self._progress_target:
            self._progress_job = self.root.after(PROGRESS_STEP_MS, self._tick_progress)

    def _complete_progress(self, *, success: bool) -> None:
        if not self._progress_active:
            return
        if self._progress_job is not None:
            try:
                self.root.after_cancel(self._progress_job)
            except tk.TclError:
                pass
            self._progress_job = None
        self._progress_value = 100.0
        self._progress_target = 100.0
        self._progress_color = TEAL_COLOR if success else PROGRESS_ERROR_COLOR
        self._draw_progress()

    def _worker_main(self) -> None:
        started_at = datetime.now().astimezone()
        tracker = PerformanceTracker(target_fps=TARGET_FPS)
        vision: VisionProcessor | None = None
        camera: CameraReader | None = None
        model_init_seconds: float | None = None
        camera_info: dict[str, Any] = {}
        read_failures = 0
        latest_frame: np.ndarray | None = None
        error_message: str | None = None
        status = "completed"

        try:
            self._post("status", text="加载识别模型")
            init_started = time.perf_counter()
            vision = VisionProcessor(FACE_MODEL_PATH, SEGMENTER_MODEL_PATH, HAND_MODEL_PATH)
            vision.load()
            model_init_seconds = time.perf_counter() - init_started

            self._post("status", text="连接摄像头")
            camera = CameraReader(index=0, width=WORK_WIDTH, height=WORK_HEIGHT, fps=30.0)
            camera_info = camera.info.to_dict() if camera.info else {}

            replacement = read_image(DEMO_BACKGROUND_PATH, cv2.IMREAD_COLOR)
            if replacement is None:
                raise FileNotFoundError(f"Unable to load demo background: {DEMO_BACKGROUND_PATH}")
            compositor = BackgroundCompositor(replacement, WORK_WIDTH, WORK_HEIGHT)
            overlay_bank = AccessoryOverlayBank(DEMO_GLASSES_PATH, max_wearers=4)

            self._post("status", text="实时预览中")
            consecutive_failures = 0
            last_multi_glasses: bool | None = None

            while not self._stop_event.is_set():
                ok, raw_frame = camera.read()
                if not ok or raw_frame is None:
                    read_failures += 1
                    consecutive_failures += 1
                    if consecutive_failures >= 25:
                        raise RuntimeError("摄像头连续多次未返回画面，请结束测试并检查连接。")
                    time.sleep(0.01)
                    continue
                consecutive_failures = 0

                frame = cv2.flip(resize_cover(raw_frame, WORK_WIDTH, WORK_HEIGHT), 1)
                process_started = time.perf_counter()
                vision_result = vision.process(frame)
                now = time.perf_counter()
                multi_glasses = self._multi_glasses_event.is_set()
                if last_multi_glasses is None:
                    last_multi_glasses = multi_glasses
                elif multi_glasses != last_multi_glasses:
                    overlay_bank.reset()
                    last_multi_glasses = multi_glasses
                selected_faces = (
                    vision_result.faces
                    if multi_glasses
                    else vision_result.faces[:1]
                )
                glasses_inputs = [
                    (face.landmarks, face.face_transform) for face in selected_faces
                ]
                normalized_poses = overlay_bank.update(glasses_inputs, now)
                pixel_poses = [
                    scale_overlay_pose(pose, WORK_WIDTH, WORK_HEIGHT)
                    for pose in normalized_poses
                ]
                background_mode = "blur" if self._blur_background_event.is_set() else "replace"
                glasses_enabled = self._glasses_enabled_event.is_set()
                hand_mask = build_hand_protection_mask(
                    vision_result.hand_landmarks, WORK_WIDTH, WORK_HEIGHT
                )
                subject_mask = isolate_subjects_mask(
                    vision_result.selfie_mask,
                    [face.anchor for face in selected_faces],
                )
                composed = compositor.compose(
                    frame,
                    subject_mask,
                    background_mode,
                    hand_mask=hand_mask,
                )
                if glasses_enabled and pixel_poses:
                    composed = overlay_bank.draw(composed, pixel_poses)
                processing_seconds = time.perf_counter() - process_started
                frame_timestamp = time.perf_counter()

                face_present = vision_result.landmarks is not None
                face_count = len(vision_result.faces)
                subject_present = bool(
                    subject_mask is not None
                    and float(np.max(subject_mask)) >= 0.25
                )
                tracker.record_frame(
                    frame_timestamp,
                    processing_seconds,
                    face_present=face_present,
                    subject_present=subject_present,
                    background_mode=background_mode,
                    glasses_enabled=glasses_enabled,
                )
                live = tracker.live_snapshot()
                self._mailbox.publish(
                    composed,
                    {
                        "fps": live.fps,
                        "average_ms": live.average_ms,
                        "p95_ms": live.p95_ms,
                        "frame_count": live.frame_count,
                        "slow_frames": live.slow_frames,
                        "face_present": face_present,
                        "subject_present": subject_present,
                        "background_mode": background_mode,
                        "glasses_enabled": glasses_enabled,
                        "glasses_mode": "multi" if multi_glasses else "single",
                        "face_count": face_count,
                    },
                )
                latest_frame = composed

        except Exception as exc:
            status = "error"
            error_message = f"{type(exc).__name__}: {exc}"
            self._post("status", text="运行失败", error=True)
            self._post("error", message=error_message)
        finally:
            if camera is not None:
                self._post("progress", percent=38, text="正在释放摄像头…")
                camera.close()
            if vision is not None:
                self._post("progress", percent=56, text="正在释放识别模型…")
                # Native MediaPipe close() can block on offline logger threads.
                # Release in a daemon thread so report generation never waits.
                threading.Thread(
                    target=close_vision_quietly,
                    args=(vision,),
                    name="m0-vision-close",
                    daemon=True,
                ).start()

            self._post("progress", percent=68, text="正在整理性能统计…")
            ended_at = datetime.now().astimezone()
            report = tracker.build_report(
                status=status,
                started_at=started_at,
                ended_at=ended_at,
                error=error_message,
                canvas=(WORK_WIDTH, WORK_HEIGHT),
                preview=(PREVIEW_WIDTH, PREVIEW_HEIGHT),
                model_init_seconds=model_init_seconds,
                camera_info=camera_info,
                camera_read_failures=read_failures,
                skipped_preview_updates=self._mailbox.skipped_updates,
            )

            self._post("progress", percent=76, text="正在保存预览图…")
            report_error: str | None = None
            preview_error: str | None = None
            try:
                ensure_output_dir()
                if latest_frame is not None:
                    ok, encoded = cv2.imencode(".png", latest_frame)
                    if not ok:
                        raise RuntimeError("PNG encoding failed")
                    PREVIEW_PATH.write_bytes(encoded.tobytes())
            except Exception as exc:
                preview_error = f"{type(exc).__name__}: {exc}"

            self._post("progress", percent=88, text="正在写入性能报告…")
            try:
                if preview_error and report["error"] is None:
                    report["error"] = f"Preview save failed: {preview_error}"
                if preview_error and report["status"] == "completed":
                    report["status"] = "completed_with_warning"
                write_json_atomic(REPORT_PATH, report)
            except Exception as exc:
                report_error = f"{type(exc).__name__}: {exc}"

            self._post("progress", percent=97, text="正在完成收尾…")
            failure = error_message or report_error
            if failure and status == "completed":
                status = "error"
            self._post(
                "finished",
                status=status,
                error=failure,
                report_path=str(REPORT_PATH),
                preview_path=str(PREVIEW_PATH) if latest_frame is not None else None,
            )

    def _poll_events(self) -> None:
        try:
            while True:
                event = self._events.get_nowait()
                kind = event.get("kind")
                if kind == "status":
                    self._set_status(str(event.get("text", "")), error=bool(event.get("error")))
                elif kind == "progress":
                    self._activate_progress(
                        float(event.get("percent", 0.0)),
                        str(event.get("text", "正在生成报告…")),
                    )
                elif kind == "error":
                    self._set_status("运行失败", error=True)
                    self.hint_var.set(str(event.get("message", ""))[:120])
                elif kind == "finished":
                    self._handle_finished(event)
        except queue.Empty:
            pass
        if not self._finished or not self._close_after_finish:
            self.root.after(45, self._poll_events)

    def _poll_preview(self) -> None:
        item = self._mailbox.take()
        if item is not None:
            frame, meta = item
            preview = cv2.resize(frame, (PREVIEW_WIDTH, PREVIEW_HEIGHT), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
            self._photo = ImageTk.PhotoImage(Image.fromarray(rgb))
            self.preview_label.configure(image=self._photo, text="")
            self.fps_var.set(f"{meta['fps']:.1f}")
            self.latency_var.set(f"{meta['average_ms']:.1f} ms")
            self.p95_var.set(f"{meta['p95_ms']:.1f} ms")
            self.frames_var.set(str(meta["frame_count"]))
            self.slow_var.set(str(meta["slow_frames"]))
            face_count = int(meta.get("face_count", 0))
            if face_count > 0:
                self.face_value_label.configure(
                    text=f"检测到 {face_count} 人", fg=TEAL_COLOR
                )
            else:
                self.face_value_label.configure(text="未检测到", fg=AMBER_COLOR)
            subject_text, subject_color = self._recognition_display(meta["subject_present"])
            self.subject_value_label.configure(text=subject_text, fg=subject_color)
            background = "虚化" if meta["background_mode"] == "blur" else "替换"
            glasses = "开" if meta["glasses_enabled"] else "关"
            glasses_mode = "多人" if meta.get("glasses_mode") == "multi" else "单人"
            self.mode_var.set(
                f"背景：{background}  ·  眼镜：{glasses}（{glasses_mode}）"
            )
        if not self._finished:
            self.root.after(30, self._poll_preview)

    @staticmethod
    def _recognition_display(present: bool) -> tuple[str, str]:
        if present:
            return "已识别", TEAL_COLOR
        return "未识别", AMBER_COLOR

    def _handle_finished(self, event: dict[str, Any]) -> None:
        self._finished = True
        self._glasses_enabled_event.set()
        self.background_button.configure(state=tk.DISABLED)
        self.glasses_button.configure(state=tk.DISABLED)
        self.glasses_mode_button.configure(state=tk.DISABLED)
        self.finish_button.configure(state=tk.NORMAL, text="关闭窗口", bg=INK_COLOR, activebackground="#34443F")

        error = event.get("error")
        self._complete_progress(success=error is None)
        if error:
            self._set_status("测试未完成", error=True)
            self.hint_var.set(
                f"已结束（100%）：{Path(str(event.get('report_path', REPORT_PATH))).name} · {str(error)[:48]}"
            )
        else:
            self._set_status("测试完成")
            self.hint_var.set("报告与当前截图已写入 output 文件夹（100%），点击“关闭窗口”退出")

        if self._close_after_finish:
            self.root.destroy()

    def _on_background_key(self, _event: tk.Event) -> None:
        self._toggle_background()

    def _on_glasses_key(self, _event: tk.Event) -> None:
        self._toggle_glasses()

    def _on_glasses_mode_key(self, _event: tk.Event) -> None:
        self._toggle_glasses_mode()

    def _on_escape_key(self, _event: tk.Event) -> None:
        self._request_stop()

    def _toggle_background(self) -> None:
        if self._finished or self._stop_requested:
            return
        if self._blur_background_event.is_set():
            self._blur_background_event.clear()
            self.background_button.configure(text="切换背景  B")
        else:
            self._blur_background_event.set()
            self.background_button.configure(text="切回替换  B")
        self._refresh_mode_text()

    def _toggle_glasses(self) -> None:
        if self._finished or self._stop_requested:
            return
        if self._glasses_enabled_event.is_set():
            self._glasses_enabled_event.clear()
            self.glasses_button.configure(text="眼镜：关  G")
        else:
            self._glasses_enabled_event.set()
            self.glasses_button.configure(text="眼镜：开  G")
        self._refresh_mode_text()

    def _toggle_glasses_mode(self) -> None:
        if self._finished or self._stop_requested:
            return
        if self._multi_glasses_event.is_set():
            self._multi_glasses_event.clear()
            self.glasses_mode_button.configure(text="眼镜：单人  M")
        else:
            self._multi_glasses_event.set()
            self.glasses_mode_button.configure(text="眼镜：多人  M")
        self._refresh_mode_text()

    def _refresh_mode_text(self) -> None:
        background = "虚化" if self._blur_background_event.is_set() else "替换"
        glasses = "开" if self._glasses_enabled_event.is_set() else "关"
        glasses_mode = "多人" if self._multi_glasses_event.is_set() else "单人"
        self.mode_var.set(
            f"背景：{background}  ·  眼镜：{glasses}（{glasses_mode}）"
        )

    def _request_stop(self) -> None:
        if self._finished:
            self.root.destroy()
            return
        if self._stop_requested:
            return
        self._stop_requested = True
        self.finish_button.configure(state=tk.DISABLED, text="正在生成报告…")
        self.background_button.configure(state=tk.DISABLED)
        self.glasses_button.configure(state=tk.DISABLED)
        self.glasses_mode_button.configure(state=tk.DISABLED)
        self._set_status("正在生成报告")
        self._activate_progress(12.0, "正在结束采集并准备生成报告…")
        self._stop_event.set()

    def _on_window_close(self) -> None:
        if self._finished:
            self.root.destroy()
            return
        self._close_after_finish = True
        self._request_stop()
        if self._worker_thread is None:
            self.root.destroy()

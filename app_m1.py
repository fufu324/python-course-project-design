from __future__ import annotations

import ctypes
import os
import sys
import traceback
from pathlib import Path

from studio.instance_lock import SingleInstanceGuard, focus_existing_window
from studio.runtime import prepare_runtime_environment

WINDOW_TITLE = "镜界 · 虚拟背景与 AR 试戴摄影工作室"
MUTEX_NAME = "Local\\JingJianVirtualPhotoStudioM1"


def _report_startup_error(error_text: str) -> None:
    output_dir = Path(__file__).resolve().parent / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    error_path = output_dir / "m1_startup_error.txt"
    try:
        error_path.write_text(error_text, encoding="utf-8")
    except OSError:
        pass

    lines = error_text.splitlines()
    last_line = lines[-1] if lines else error_text
    message = f"程序启动失败：{last_line}\n\n详细信息已写入 output/m1_startup_error.txt"
    if os.name == "nt":
        try:
            ctypes.windll.user32.MessageBoxW(0, message, "镜界工作室启动失败", 0x10)
            return
        except Exception:
            pass
    print(error_text, file=sys.stderr)


def main() -> None:
    guard = SingleInstanceGuard(MUTEX_NAME)
    if guard.already_running:
        if not focus_existing_window(WINDOW_TITLE) and os.name == "nt":
            ctypes.windll.user32.MessageBoxW(
                0,
                "镜界工作室已经在运行，请切换到已打开的窗口。",
                "镜界工作室",
                0x40,
            )
        guard.release()
        return
    try:
        try:
            prepare_runtime_environment()
            from studio.m1_app import M1Application

            M1Application.run()
        except Exception:
            _report_startup_error(traceback.format_exc())
            raise SystemExit(1)
    finally:
        guard.release()


if __name__ == "__main__":
    main()

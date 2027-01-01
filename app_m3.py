from __future__ import annotations

import ctypes
import os
import sys
import traceback
from pathlib import Path

from studio.app_metadata import M3_WINDOW_TITLE
from studio.instance_lock import SingleInstanceGuard, focus_existing_window
from studio.runtime import prepare_runtime_environment

WINDOW_TITLE = M3_WINDOW_TITLE
MUTEX_NAME = "Local\\JingJianVirtualPhotoStudioM3"
STARTUP_ERROR_FILENAME = "m3_startup_error.txt"


def _report_startup_error(error_text: str) -> None:
    output_dir = Path(__file__).resolve().parent / "output"
    error_path = output_dir / STARTUP_ERROR_FILENAME
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        error_path.write_text(error_text, encoding="utf-8")
        detail = f"详细信息已写入 output/{STARTUP_ERROR_FILENAME}"
    except OSError:
        detail = "无法写入错误日志，请检查 output 目录的写入权限。"

    lines = error_text.splitlines()
    last_line = lines[-1] if lines else error_text
    message = f"程序启动失败：{last_line}\n\n{detail}"
    if os.name == "nt":
        try:
            ctypes.windll.user32.MessageBoxW(0, message, "镜界 M3 启动失败", 0x10)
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
                "镜界 M3 已经在运行，请切换到已打开的窗口。",
                "镜界 M3",
                0x40,
            )
        guard.release()
        return
    try:
        try:
            prepare_runtime_environment()
            from studio.m3_app import M3Application

            M3Application.run()
        except Exception:
            _report_startup_error(traceback.format_exc())
            raise SystemExit(1)
    finally:
        guard.release()


if __name__ == "__main__":
    main()

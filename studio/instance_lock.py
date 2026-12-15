from __future__ import annotations

import ctypes
import os
import socket
import zlib
from ctypes import wintypes

ERROR_ALREADY_EXISTS = 183
SW_RESTORE = 9


class SingleInstanceGuard:
    """Hold a process-lifetime OS lock so only one studio window can run."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.already_running = False
        self._handle: int | None = None
        self._socket: socket.socket | None = None

        if os.name == "nt":
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
            kernel32.CreateMutexW.restype = wintypes.HANDLE
            handle = kernel32.CreateMutexW(None, False, name)
            last_error = ctypes.get_last_error()
            if not handle:
                raise ctypes.WinError(last_error)
            self._handle = int(handle)
            self.already_running = last_error == ERROR_ALREADY_EXISTS
            return

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        port = 40000 + (zlib.crc32(name.encode("utf-8")) % 20000)
        try:
            sock.bind(("127.0.0.1", port))
            sock.listen(1)
        except OSError:
            self.already_running = True
            sock.close()
            return
        self._socket = sock

    def release(self) -> None:
        if self._handle is not None and os.name == "nt":
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL
            kernel32.CloseHandle(self._handle)
            self._handle = None
        if self._socket is not None:
            self._socket.close()
            self._socket = None

    def __enter__(self) -> "SingleInstanceGuard":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.release()


def focus_existing_window(title: str) -> bool:
    """Bring an already running Tk window to the foreground when possible."""
    if os.name != "nt":
        return False
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
    user32.FindWindowW.restype = wintypes.HWND
    hwnd = user32.FindWindowW(None, title)
    if not hwnd:
        return False
    user32.ShowWindow(hwnd, SW_RESTORE)
    user32.BringWindowToTop(hwnd)
    user32.SetForegroundWindow(hwnd)
    return True

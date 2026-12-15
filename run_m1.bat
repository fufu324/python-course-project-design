@echo off
setlocal
cd /d "%~dp0"

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYW_EXE="

if exist "%~dp0.venv\Scripts\pythonw.exe" set "PYW_EXE=%~dp0.venv\Scripts\pythonw.exe"
if not defined PYW_EXE if exist "%~dp0..\.venv\Scripts\pythonw.exe" set "PYW_EXE=%~dp0..\.venv\Scripts\pythonw.exe"

if not defined PYW_EXE (
    echo Python environment not found: %~dp0.venv
    echo Create .venv and install requirements.txt first.
    pause
    exit /b 1
)

start "" "%PYW_EXE%" "%~dp0app_m1.py"
endlocal

@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
    echo Could not find .venv\Scripts\pythonw.exe. Run "uv sync" first.
    pause
    exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" -m src.main

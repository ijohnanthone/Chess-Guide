@echo off
cd /d "%~dp0"

set "NEED_SETUP=0"
if not exist ".venv\Scripts\pythonw.exe" set "NEED_SETUP=1"
if not exist "assets\stockfish\stockfish.exe" set "NEED_SETUP=1"
if not exist "assets\lc0\lc0.exe" set "NEED_SETUP=1"
if not exist "assets\lc0\weights.pb.gz" set "NEED_SETUP=1"

if "%NEED_SETUP%"=="1" (
    echo First-time setup: installing dependencies and chess engines...
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0Setup-ChessLens.ps1"
    if errorlevel 1 (
        echo.
        echo ChessLens setup failed. Please check the errors above.
        pause
        exit /b 1
    )
)

if not exist ".venv\Scripts\pythonw.exe" (
    echo Could not find .venv\Scripts\pythonw.exe after setup.
    pause
    exit /b 1
)

start "" ".venv\Scripts\pythonw.exe" -m src.main

# ChessLens Workspace Rules

## Architecture & Stack
- Language: Python 3.12+ managed with `uv` (or `venv` + `pyproject.toml`).
- Screen capture: `mss` (10.2+, `from mss import MSS`, reuse one instance) + `numpy` + `opencv-python`.
- Board recognition: `chessimg2pos` (ONNX Runtime CPU mode; NEVER add PyTorch as a required dependency).
- Chess rules & engine: `python-chess` + Stockfish 19 UCI binary (`assets/stockfish/`).
- UI & System Tray: `PySide6` (NOT Tkinter, NOT PyQt6).
- Global hotkeys: `pynput`.

## Non-Negotiable Invariants
1. **Thread Safety:** All `mss` capture, ONNX inference, and Stockfish analysis MUST run off the Qt main thread (in worker `QThread`s communicating via Qt `Signal`s). Never block the GUI thread.
2. **Stockfish 19 FEN Guard:** Stockfish 19 terminates on invalid FENs. ALWAYS check `board.is_valid()` via `python-chess` before calling `engine.analyse()`. Wrap engine calls with auto-restart recovery on `chess.engine.EngineTerminatedError`.
3. **No Feedback Loops:** Prevent overlay arrows from triggering re-captures. On Windows, apply `SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)` on the overlay window; on Linux/fallback, temporarily hide the overlay during capture or mask arrow bounding regions.
4. **Debounce Animations:** Require 2 consecutive stable frames (delta below threshold over >= 80 ms) before running `chessimg2pos`.
5. **Typed Contracts:** Pass data between modules strictly using dataclasses defined in `src/models.py`.

## Verification Rules
- After every milestone, write unit tests under `tests/` and run `pytest -v`.
- Do not report a milestone complete until all `pytest` checks pass with zero errors.
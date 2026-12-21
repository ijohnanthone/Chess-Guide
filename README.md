# ChessLens

Lightweight background desktop chess analyzer tuned for an Intel Core i5 laptop + NVIDIA RTX GPU.

- **Screen Capture:** `mss` (single reused instance) + 2-frame / ≥80 ms animation debouncer.
- **Board Recognition:** `chessimg2pos` pinned strictly to ONNX Runtime **CPU** (`CPUExecutionProvider`, no PyTorch) so it never competes with Lc0 for GPU VRAM.
- **Dual-Engine Waterfall:**
  1. **≤ 7 pieces:** Local Syzygy tablebases (`chess.syzygy`) → Lichess Tablebase API fallback.
  2. **Opening cache:** Local Polyglot `.bin` book → Lichess Cloud Eval API fallback.
  3. **Stockfish 19 (CPU):** Streaming `multipv` analysis with thermal caps and auto-respawn recovery.
  4. **Lc0 v0.32.1 (RTX GPU, optional):** Parallel `cuda-fp16` evaluation with WDL % and a dashed violet arrow whenever its #1 move disagrees with Stockfish #1.
- **Overlay:** Frameless, click-through PySide6 overlay with Windows `WDA_EXCLUDEFROMCAPTURE` (`0x11`) protection and automatic capture-suppression fallback if unavailable or on Linux.

## Setup

1. **Dependencies** (already installed in `.venv` via `uv`):
   ```powershell
   uv sync --python 3.12
   ```
2. **Stockfish 19 (required for live engine analysis):**
   Place `stockfish.exe` at:
   ```
   assets/stockfish/stockfish.exe
   ```
3. **Lc0 v0.32.1 (optional RTX GPU engine):**
   Place `lc0.exe` and your network weights (a compact net fits comfortably on 4 GB VRAM laptops) at:
   ```
   assets/lc0/lc0.exe
   assets/lc0/weights.pb.gz
   ```
   If either file is missing, ChessLens automatically degrades to Stockfish-only mode.
4. **Optional Syzygy / Polyglot:**
   Set `tablebase.local_syzygy_path` or `opening_book.polyglot_path` in `config.json`.

## Launch

```powershell
uv run python -m src.main
```

## Global Hotkeys

| Hotkey | Action |
|---|---|
| `Ctrl+Shift+H` | Show / Hide overlay |
| `Ctrl+Shift+R` | Recalibrate chessboard region (DPI-aware) |
| `Ctrl+Shift+T` | Flip side-to-move (White / Black) |
| `Ctrl+Shift+M` | Toggle MultiPV (`1` ↔ `3` lines) |
| `Ctrl+Shift+L` | Toggle Lc0 GPU engine on / off |

## Running Tests

```powershell
uv run pytest -v
```

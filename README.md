# ChessLens

Lightweight background desktop chess analyzer tuned for an Intel Core i5 laptop + NVIDIA RTX GPU.

- **Screen Capture:** `mss` (single reused instance) + 2-frame / ≥80 ms animation debouncer.
- **Board Recognition:** `chessimg2pos` pinned strictly to ONNX Runtime **CPU** (`CPUExecutionProvider`, no PyTorch) so it never competes with Lc0 for GPU VRAM.
- **Dual-Engine Waterfall:**
  1. **≤ 7 pieces:** Local Syzygy tablebases (`chess.syzygy`) → Lichess Tablebase API fallback.
  2. **Opening cache:** Local Polyglot `.bin` book → Lichess Cloud Eval / ChessDB API fallback (opening moves ≤ 12).
  3. **Stockfish 19 (CPU):** Depth-stabilized analysis with hysteresis, bound filtering, Elo strength presets (`500` / `800` / `1000` / `1500` / `2000` / `2500`), and auto-respawn recovery.
  4. **Lc0 v0.32.1 (GPU, optional):** Parallel DirectML (`onnx-dml`) evaluation with neural WDL % and a dashed violet arrow whenever its #1 move disagrees with Stockfish #1.
- **Overlay:** Frameless, click-through PySide6 overlay with Windows `WDA_EXCLUDEFROMCAPTURE` (`0x11`) protection and automatic capture-suppression fallback if unavailable or on Linux.

## Quick Start (1-Click on Windows)

1. Clone this repository:
   ```powershell
   git clone https://github.com/ijohnanthone/Chess-Guide.git
   cd Chess-Guide
   ```
2. Double-click **`Start-ChessLens.vbs`** (silent launch) or **`Start-ChessLens.bat`**.

On the **first launch**, [Setup-ChessLens.ps1](Setup-ChessLens.ps1) runs automatically and:
- Installs `uv` (if needed) and runs `uv sync --python 3.12` to create `.venv/`.
- Downloads **Stockfish 19** (`stockfish-windows-x86-64-universal.zip`) into `assets/stockfish/stockfish.exe`.
- Downloads **Lc0 v0.32.1 (`onnx-dml`)** + compact `t1-256x10-distilled-swa-2432500.pb.gz` weights into `assets/lc0/` (if Lc0 download fails, ChessLens gracefully falls back to Stockfish-only mode).
- Creates a branded **`ChessLens`** shortcut with the app icon.

Every launch after that skips setup and starts immediately.

### Optional Syzygy / Polyglot
Set `tablebase.local_syzygy_path` or `opening_book.polyglot_path` in `config.json`.

## Global Hotkeys

| Hotkey | Action |
|---|---|
| `Ctrl+Shift+H` | Show / Hide overlay |
| `Ctrl+Shift+R` | Recalibrate chessboard region (DPI-aware) |
| `Ctrl+Shift+T` | Flip side-to-move (White / Black) |
| `Ctrl+Shift+S` | Cycle strength preset (`500` / `800` / `1000` / `1500` / `2000` / `2500`) |
| `Ctrl+Shift+M` | Toggle MultiPV (`1` ↔ `3` lines) |
| `Ctrl+Shift+E` | Toggle opponent threat radar arrow |
| `Ctrl+Shift+P` | Toggle continuation line preview arrows |
| `Ctrl+Shift+L` | Toggle Lc0 GPU engine on / off |

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

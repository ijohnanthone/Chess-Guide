"""JSON configuration loader and saver for ChessLens."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from src.models import (
    AppConfig,
    BoardRect,
    CaptureConfig,
    Lc0Config,
    OpeningBookConfig,
    PonderingConfig,
    StockfishConfig,
    TablebaseConfig,
)


def _merge_section(cls: type[Any], data: dict[str, Any] | None) -> Any:
    """Instantiate a config dataclass while filling omitted keys with defaults."""
    defaults = asdict(cls())
    if data:
        for key in defaults:
            if key in data and data[key] is not None:
                defaults[key] = data[key]
    return cls(**defaults)


def load_config(path: str | Path = "config.json") -> AppConfig:
    """Load AppConfig from JSON, merging missing fields with dataclass defaults."""
    config_path = Path(path)
    if not config_path.exists():
        return AppConfig()

    with config_path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = json.load(fh)

    rect_raw = raw.get("board_rect")
    board_rect = (
        BoardRect(
            left=int(rect_raw.get("left", 100)),
            top=int(rect_raw.get("top", 100)),
            width=int(rect_raw.get("width", 640)),
            height=int(rect_raw.get("height", 640)),
            dpi_scale=float(rect_raw.get("dpi_scale", 1.0)),
        )
        if isinstance(rect_raw, dict)
        else BoardRect(left=100, top=100, width=640, height=640)
    )

    orientation = str(raw.get("orientation", "white")).lower()
    if orientation not in {"white", "black"}:
        orientation = "white"

    show_premove = bool(raw.get("show_premove", True))
    show_threat = bool(raw.get("show_threat", True))
    show_pv_line = bool(raw.get("show_pv_line", False))

    stockfish: StockfishConfig = _merge_section(StockfishConfig, raw.get("stockfish"))
    if stockfish.target_elo is not None:
        try:
            elo_val = int(stockfish.target_elo)
            stockfish = replace(stockfish, target_elo=elo_val if elo_val >= 100 else None)
        except (TypeError, ValueError):
            stockfish = replace(stockfish, target_elo=None)

    return AppConfig(
        board_rect=board_rect,
        orientation=orientation,
        capture=_merge_section(CaptureConfig, raw.get("capture")),
        stockfish=stockfish,
        lc0=_merge_section(Lc0Config, raw.get("lc0")),
        tablebase=_merge_section(TablebaseConfig, raw.get("tablebase")),
        opening_book=_merge_section(OpeningBookConfig, raw.get("opening_book")),
        pondering=_merge_section(PonderingConfig, raw.get("pondering")),
        show_premove=show_premove,
        show_threat=show_threat,
        show_pv_line=show_pv_line,
    )


def save_config(config: AppConfig, path: str | Path = "config.json") -> None:
    """Persist AppConfig to JSON with readable formatting."""
    config_path = Path(path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with config_path.open("w", encoding="utf-8") as fh:
        json.dump(asdict(config), fh, indent=2)
        fh.write("\n")

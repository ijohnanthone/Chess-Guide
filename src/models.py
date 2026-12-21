"""Typed dataclass contracts shared across ChessLens modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

ELO_PRESETS: tuple[int | None, ...] = (500, 800, 1000, 1500, 2000, None)


class AnalysisTier(str, Enum):
    """Source tier that produced an analysis result."""

    SYZYGY_LOCAL = "syzygy_local"
    SYZYGY_API = "syzygy_api"
    POLYGLOT = "polyglot"
    CLOUD_EVAL = "cloud_eval"
    CHESSDB = "chessdb"
    STOCKFISH = "stockfish"
    LC0 = "lc0"
    DUAL_ENGINE = "dual_engine"


@dataclass(frozen=True)
class BoardRect:
    """Physical screen-space rectangle covering the calibrated chessboard."""

    left: int
    top: int
    width: int
    height: int
    dpi_scale: float = 1.0

    def to_mss_monitor(self) -> dict[str, int]:
        """Return monitor dictionary format expected by mss.grab()."""
        return {
            "left": int(self.left),
            "top": int(self.top),
            "width": int(self.width),
            "height": int(self.height),
        }

    def is_valid(self) -> bool:
        """Return True if dimensions are strictly positive."""
        return self.width > 0 and self.height > 0


def logical_to_physical_rect(
    left: int,
    top: int,
    width: int,
    height: int,
    dpr: float,
    screen_logical_origin: tuple[int, int] = (0, 0),
    screen_physical_origin: tuple[int, int] | None = None,
) -> BoardRect:
    """Convert Qt logical coordinates on a scaled display into physical mss pixels."""
    scale = float(dpr) if dpr and dpr > 0 else 1.0
    slx, sly = screen_logical_origin
    spx, spy = (
        screen_physical_origin
        if screen_physical_origin is not None
        else (round(slx * scale), round(sly * scale))
    )
    phys_left = spx + round((left - slx) * scale)
    phys_top = spy + round((top - sly) * scale)
    phys_width = max(1, round(width * scale))
    phys_height = max(1, round(height * scale))
    return BoardRect(
        left=phys_left,
        top=phys_top,
        width=phys_width,
        height=phys_height,
        dpi_scale=scale,
    )


def physical_to_logical_rect(
    rect: BoardRect,
    dpr: float,
    screen_logical_origin: tuple[int, int] = (0, 0),
    screen_physical_origin: tuple[int, int] | None = None,
) -> tuple[int, int, int, int]:
    """Convert physical mss pixels back into Qt logical widget geometry (x, y, w, h)."""
    scale = float(dpr) if dpr and dpr > 0 else 1.0
    slx, sly = screen_logical_origin
    spx, spy = (
        screen_physical_origin
        if screen_physical_origin is not None
        else (round(slx * scale), round(sly * scale))
    )
    log_left = slx + round((rect.left - spx) / scale)
    log_top = sly + round((rect.top - spy) / scale)
    log_width = max(1, round(rect.width / scale))
    log_height = max(1, round(rect.height / scale))
    return (log_left, log_top, log_width, log_height)


@dataclass(frozen=True)
class CaptureConfig:
    """Screen capture and animation debouncing configuration."""

    fps: int = 30
    stable_frames_required: int = 2
    stable_window_ms: float = 80.0
    change_threshold: float = 2.5
    single_square_threshold: float = 8.0
    multi_square_threshold: float = 5.0


@dataclass(frozen=True)
class StockfishConfig:
    """Stockfish 19 CPU UCI engine configuration."""

    binary_path: str = "assets/stockfish/stockfish.exe"
    threads: int = 4
    hash_mb: int = 512
    multipv: int = 3
    max_depth: int = 26
    max_time_sec: float = 6.0
    target_elo: int | None = None


@dataclass(frozen=True)
class Lc0Config:
    """Lc0 v0.32.1 GPU UCI engine configuration."""

    enabled: bool = True
    binary_path: str = "assets/lc0/lc0.exe"
    weights_path: str = "assets/lc0/weights.pb.gz"
    backend: str = "cuda-fp16"
    minibatch_size: int = 16
    max_nodes: int = 15000
    max_time_sec: float = 6.0


@dataclass(frozen=True)
class TablebaseConfig:
    """Tier 1 Syzygy endgame tablebase configuration."""

    local_syzygy_path: str = ""
    use_lichess_api_fallback: bool = True
    timeout_sec: float = 2.0


@dataclass(frozen=True)
class OpeningBookConfig:
    """Tier 2 opening book and cloud eval configuration."""

    polyglot_path: str = ""
    use_lichess_cloud_eval: bool = True
    timeout_sec: float = 2.0
    use_chessdb: bool = True
    chessdb_timeout_sec: float = 0.8


@dataclass(frozen=True)
class PonderingConfig:
    """Low-budget background pondering configuration on opponent's turn."""

    enabled: bool = True
    ponder_threads: int = 2
    ponder_max_time_sec: float = 4.0


@dataclass(frozen=True)
class AppConfig:
    """Top-level ChessLens application configuration."""

    board_rect: BoardRect = field(
        default_factory=lambda: BoardRect(left=100, top=100, width=640, height=640)
    )
    orientation: str = "white"
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    stockfish: StockfishConfig = field(default_factory=StockfishConfig)
    lc0: Lc0Config = field(default_factory=Lc0Config)
    tablebase: TablebaseConfig = field(default_factory=TablebaseConfig)
    opening_book: OpeningBookConfig = field(default_factory=OpeningBookConfig)
    pondering: PonderingConfig = field(default_factory=PonderingConfig)
    show_premove: bool = True
    show_threat: bool = True
    show_pv_line: bool = False


@dataclass(frozen=True)
class WDL:
    """Win/Draw/Loss counts (typically per-mille from UCI engines)."""

    wins: int
    draws: int
    losses: int

    @property
    def total(self) -> int:
        return self.wins + self.draws + self.losses

    @property
    def win_pct(self) -> float:
        return (self.wins / self.total * 100.0) if self.total > 0 else 0.0

    @property
    def draw_pct(self) -> float:
        return (self.draws / self.total * 100.0) if self.total > 0 else 0.0

    @property
    def loss_pct(self) -> float:
        return (self.losses / self.total * 100.0) if self.total > 0 else 0.0


@dataclass(frozen=True)
class PremoveSuggestion:
    """Predicted player reply (pv[1]) during opponent's turn."""

    opp_move_uci: str
    premove_uci: str
    is_safe: bool
    opp_move_san: str = ""
    premove_san: str = ""


@dataclass(frozen=True)
class MoveEvaluation:
    """Evaluation for a single candidate move / PV line."""

    move_uci: str
    score_cp: int | None
    mate_in: int | None
    depth: int
    pv: tuple[str, ...]
    multipv: int = 1
    wdl: WDL | None = None
    dtz: int | None = None
    source: str = "stockfish"


@dataclass(frozen=True)
class ThreatInfo:
    """Immediate opponent threat discovered by flipped-turn Stockfish probe."""

    move_uci: str
    score_cp: int | None = None
    mate_in: int | None = None
    is_meaningful: bool = False
    move_san: str = ""


@dataclass(frozen=True)
class AnalysisResult:
    """Combined analysis snapshot emitted by SuperEngineOrchestrator."""

    fen: str
    tier: AnalysisTier
    lines: list[MoveEvaluation] = field(default_factory=list)
    best_move: str | None = None
    wdl: WDL | None = None
    strategic_move: str | None = None
    strategic_wdl: WDL | None = None
    depth: int = 0
    is_final: bool = False
    timestamp_ms: float = 0.0
    threat: ThreatInfo | None = None
    tactical_tags: tuple[str, ...] = ()
    target_elo: int | None = None


@dataclass(frozen=True)
class EngineStatus:
    """Startup and runtime availability status of chess engines."""

    stockfish_ready: bool
    lc0_ready: bool
    lc0_reason: str = ""
    last_error: str = ""


@dataclass(frozen=True)
class BoardFrame:
    """Debounced BGR image frame representing a settled chessboard."""

    image_bgr: Any
    timestamp_ms: float
    rect: BoardRect
    frame_delta: float = 0.0


@dataclass(frozen=True)
class PositionUpdate:
    """Validated chess position update emitted by the recognizer."""

    fen: str
    board_fen: str
    orientation: str
    confidence: float = 1.0
    timestamp_ms: float = 0.0
    last_move_uci: str | None = None
    transition_moves: tuple[str, ...] = ()

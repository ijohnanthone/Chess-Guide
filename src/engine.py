"""Multi-tier dual-engine chess orchestrator (Stockfish 19 CPU + Lc0 RTX GPU)."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from dataclasses import dataclass, replace
import hashlib
import logging
import math
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import chess
import chess.engine
import chess.polyglot
import chess.syzygy
import httpx

from src.models import (
    WDL,
    AnalysisResult,
    AnalysisTier,
    AppConfig,
    EngineStatus,
    MoveEvaluation,
    ThreatInfo,
)
from src.tactics import (
    build_threat_board,
    explain_tactics,
    is_threat_meaningful,
)

logger = logging.getLogger(__name__)

LICHESS_TABLEBASE_URL = "https://tablebase.lichess.ovh/standard"
LICHESS_CLOUD_EVAL_URL = "https://lichess.org/api/cloud-eval"
CHESSDB_URL = "https://www.chessdb.cn/cdb.php"
SYZYGY_MAX_PIECES = 7
CLOUD_EVAL_MAX_FULLMOVE = 12
FAST_TABLEBASE_TIMEOUT_SEC = 0.15
FAST_CLOUD_EVAL_TIMEOUT_SEC = 0.12
FAST_CHESSDB_TIMEOUT_SEC = 0.12
MAX_CHESSDB_TIMEOUT_SEC = 0.80
THREAT_PROBE_DEPTH = 10
THREAT_PROBE_TIME_SEC = 0.15
MIN_STREAM_EMIT_INTERVAL_MS = 160.0
MIN_PUBLISH_DEPTH = 12
HYSTERESIS_CP = 15
HYSTERESIS_FINAL_CP = 5
HYSTERESIS_CONFIRM_DEPTHS = 2
STOCKFISH_MIN_UCI_ELO = 1320
STOCKFISH_MAX_UCI_ELO = 3190


@dataclass(frozen=True)
class EloProfile:
    """Human-like strength limiting profile for a target Elo rating."""

    elo: int
    depth: int
    nodes: int
    max_time_sec: float
    candidate_multipv: int
    target_cp_loss: float
    sigma_cp: float
    max_cp_loss: int
    uci_elo: int | None = None


ELO_PROFILES: dict[int, EloProfile] = {
    500: EloProfile(
        elo=500,
        depth=2,
        nodes=250,
        max_time_sec=0.12,
        candidate_multipv=8,
        target_cp_loss=180.0,
        sigma_cp=140.0,
        max_cp_loss=400,
        uci_elo=None,
    ),
    800: EloProfile(
        elo=800,
        depth=4,
        nodes=700,
        max_time_sec=0.18,
        candidate_multipv=6,
        target_cp_loss=110.0,
        sigma_cp=95.0,
        max_cp_loss=250,
        uci_elo=None,
    ),
    1000: EloProfile(
        elo=1000,
        depth=6,
        nodes=1800,
        max_time_sec=0.25,
        candidate_multipv=5,
        target_cp_loss=65.0,
        sigma_cp=65.0,
        max_cp_loss=160,
        uci_elo=None,
    ),
    1500: EloProfile(
        elo=1500,
        depth=10,
        nodes=8000,
        max_time_sec=0.45,
        candidate_multipv=4,
        target_cp_loss=25.0,
        sigma_cp=35.0,
        max_cp_loss=80,
        uci_elo=1500,
    ),
    2000: EloProfile(
        elo=2000,
        depth=14,
        nodes=30000,
        max_time_sec=0.80,
        candidate_multipv=3,
        target_cp_loss=8.0,
        sigma_cp=18.0,
        max_cp_loss=35,
        uci_elo=2000,
    ),
    2500: EloProfile(
        elo=2500,
        depth=18,
        nodes=80000,
        max_time_sec=1.20,
        candidate_multipv=2,
        target_cp_loss=3.0,
        sigma_cp=10.0,
        max_cp_loss=18,
        uci_elo=2500,
    ),
}


def get_elo_profile(target_elo: int | None) -> EloProfile | None:
    """Resolve target_elo to the closest EloProfile, or None for Max strength."""
    if target_elo is None:
        return None
    if target_elo in ELO_PROFILES:
        return ELO_PROFILES[target_elo]
    nearest_key = min(ELO_PROFILES, key=lambda k: abs(k - target_elo))
    return ELO_PROFILES[nearest_key]


def _effective_cp(ev: MoveEvaluation) -> int:
    """Convert centipawn or mate score into a sortable scalar centipawn value."""
    if ev.mate_in is not None:
        mag = 10000 - 100 * min(99, abs(ev.mate_in))
        return mag if ev.mate_in > 0 else -mag
    return int(ev.score_cp) if ev.score_cp is not None else 0


def _stabilize_lines(
    candidate_lines: list[MoveEvaluation],
    prev_published: list[MoveEvaluation],
    locked_move: str | None,
    locked_cp: int | None,
    challenger_move: str | None,
    challenger_streak: int,
    *,
    is_final: bool,
) -> tuple[list[MoveEvaluation], str | None, int | None, str | None, int]:
    """Apply hysteresis to prevent #1 arrow flipping between nearly-tied moves."""
    if not candidate_lines:
        return prev_published, locked_move, locked_cp, challenger_move, challenger_streak

    top = candidate_lines[0]
    top_cp = _effective_cp(top)

    if locked_move is None or top.move_uci == locked_move:
        return candidate_lines, top.move_uci, top_cp, None, 0

    locked_ev = next((ev for ev in candidate_lines if ev.move_uci == locked_move), None)
    ref_cp = _effective_cp(locked_ev) if locked_ev is not None else locked_cp

    if top.move_uci == challenger_move:
        challenger_streak += 1
    else:
        challenger_move = top.move_uci
        challenger_streak = 1

    if is_final:
        keep_locked = (
            locked_ev is not None
            and ref_cp is not None
            and (top_cp - ref_cp) <= HYSTERESIS_FINAL_CP
            and top.mate_in is None
        )
        should_switch = not keep_locked
    else:
        should_switch = (
            ref_cp is None
            or top.mate_in is not None
            or (top_cp - ref_cp) >= HYSTERESIS_CP
            or challenger_streak >= HYSTERESIS_CONFIRM_DEPTHS
        )

    if should_switch:
        return candidate_lines, top.move_uci, top_cp, None, 0

    if locked_ev is not None:
        reordered = [replace(locked_ev, multipv=1)]
        rest = [ev for ev in candidate_lines if ev.move_uci != locked_move]
        for rank, ev in enumerate(rest, start=2):
            reordered.append(replace(ev, multipv=rank))
        return reordered, locked_move, _effective_cp(locked_ev), challenger_move, challenger_streak

    if prev_published:
        return prev_published, locked_move, locked_cp, challenger_move, challenger_streak

    return candidate_lines, top.move_uci, top_cp, None, 0


def select_elo_lines(
    board: chess.Board,
    ordered_lines: list[MoveEvaluation],
    profile: EloProfile,
    max_display_lines: int,
) -> list[MoveEvaluation]:
    """Deterministically select human-like candidate lines matching profile.elo."""
    if not ordered_lines:
        return []

    scored = sorted(
        ((_effective_cp(ev), ev) for ev in ordered_lines),
        key=lambda item: item[0],
        reverse=True,
    )
    best_cp = scored[0][0]
    band = [
        (cp, ev)
        for cp, ev in scored
        if (best_cp - cp) <= profile.max_cp_loss
    ]
    if not band:
        band = [scored[0]]

    # Seed deterministically by board placement, side to move, and target Elo
    # so the suggested move never flickers on the same position.
    seed_bytes = hashlib.blake2b(
        f"{board.board_fen()}|{int(board.turn)}|{profile.elo}".encode("utf-8"),
        digest_size=8,
    ).digest()
    rng = random.Random(int.from_bytes(seed_bytes, "big"))

    sigma = max(1.0, float(profile.sigma_cp))
    weights: list[float] = []
    for cp, _ev in band:
        loss = max(0, best_cp - cp)
        z = (loss - profile.target_cp_loss) / sigma
        weights.append(max(1e-6, math.exp(-0.5 * z * z)))

    chosen_idx = rng.choices(range(len(band)), weights=weights, k=1)[0]
    chosen_cp, chosen_ev = band[chosen_idx]

    result: list[MoveEvaluation] = [replace(chosen_ev, multipv=1)]
    extra_slots = max(0, min(max_display_lines, 3) - 1)
    if extra_slots > 0:
        cap_cp = chosen_cp + int(profile.sigma_cp // 2)
        extras = [
            ev
            for idx, (cp, ev) in enumerate(band)
            if idx != chosen_idx and cp <= cap_cp
        ]
        for rank, ev in enumerate(extras[:extra_slots], start=2):
            result.append(replace(ev, multipv=rank))
    return result

EngineFactory = Callable[[str], Any]
UpdateCallback = Callable[[AnalysisResult], None]


def validate_fen(fen: str) -> chess.Board | None:
    """Parse and strictly validate a FEN string via python-chess.

    Stockfish 19 terminates on invalid FENs, so every caller must gate UCI calls
    through this helper.
    """
    if not fen or not isinstance(fen, str):
        return None
    try:
        board = chess.Board(fen)
    except ValueError:
        return None
    if not board.is_valid():
        return None
    return board


def _extract_wdl(info: dict[str, Any], turn: chess.Color) -> WDL | None:
    """Extract normalized side-to-move WDL from a python-chess InfoDict."""
    raw_wdl = info.get("wdl")
    if raw_wdl is None:
        return None
    try:
        pov = raw_wdl.pov(turn) if hasattr(raw_wdl, "pov") else raw_wdl
        return WDL(wins=int(pov.wins), draws=int(pov.draws), losses=int(pov.losses))
    except Exception:
        return None


def _extract_score(
    info: dict[str, Any], turn: chess.Color
) -> tuple[int | None, int | None]:
    """Extract (score_cp, mate_in) from side-to-move perspective."""
    score = info.get("score")
    if score is None:
        return None, None
    pov = score.pov(turn) if hasattr(score, "pov") else score
    if pov.is_mate():
        return None, pov.mate()
    return pov.score(), None


def _info_to_move_eval(
    info: dict[str, Any], turn: chess.Color, source: str, default_rank: int = 1
) -> MoveEvaluation | None:
    """Convert a python-chess InfoDict into a typed MoveEvaluation."""
    pv_moves = info.get("pv") or ()
    if not pv_moves:
        return None
    pv_uci = tuple(m.uci() if isinstance(m, chess.Move) else str(m) for m in pv_moves)
    score_cp, mate_in = _extract_score(info, turn)
    wdl = _extract_wdl(info, turn)
    multipv = int(info.get("multipv", default_rank))
    depth = int(info.get("depth", 0))
    return MoveEvaluation(
        move_uci=pv_uci[0],
        score_cp=score_cp,
        mate_in=mate_in,
        depth=depth,
        pv=pv_uci,
        multipv=multipv,
        wdl=wdl,
        source=source,
    )


def _format_spawn_error(engine_name: str, binary_path: str, exc: Exception) -> str:
    """Produce an actionable error message for engine startup failures."""
    if isinstance(exc, FileNotFoundError):
        return f"{engine_name} binary not found at '{binary_path}'."
    if isinstance(exc, PermissionError):
        return (
            f"{engine_name} launch blocked by OS permissions/App Control "
            f"(HVCI/WDAC) at '{binary_path}': {exc}"
        )
    if isinstance(exc, OSError) and getattr(exc, "winerror", None) in {4551, 1260}:
        return (
            f"{engine_name} blocked by Windows App Control / Code Integrity "
            f"at '{binary_path}': {exc}"
        )
    return f"Failed to start {engine_name} ('{binary_path}'): {exc}"


async def _default_popen_uci(binary_path: str) -> Any:
    """Launch a local UCI engine asynchronously using python-chess.

    On Windows, pass CREATE_NO_WINDOW so Stockfish/Lc0 never flash console windows.
    """
    popen_kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    _transport, engine = await chess.engine.popen_uci(binary_path, **popen_kwargs)
    return engine


class SuperEngineOrchestrator:
    """4-tier chess analysis orchestrator: Syzygy -> Opening/Cloud -> SF19 + Lc0."""

    def __init__(
        self,
        config: AppConfig,
        *,
        stockfish_factory: EngineFactory | None = None,
        lc0_factory: EngineFactory | None = None,
        http_client: httpx.AsyncClient | None = None,
        syzygy_tb: Any | None = None,
        polyglot_reader: Any | None = None,
        cache_size: int = 0,
    ) -> None:
        self.config = config
        self._stockfish_factory = stockfish_factory or _default_popen_uci
        self._lc0_factory = lc0_factory or _default_popen_uci
        self._http_client = http_client
        self._owns_http_client = http_client is None
        self._syzygy_tb = syzygy_tb
        self._owns_syzygy = False
        self._polyglot_reader = polyglot_reader
        self._owns_polyglot = False
        self._cache_size = max(0, int(cache_size))
        self._analysis_cache: OrderedDict[tuple[Any, ...], AnalysisResult] = OrderedDict()

        self._stockfish: Any | None = None
        self._lc0: Any | None = None
        self._status = EngineStatus(stockfish_ready=False, lc0_ready=False)

        self._sf_lock = asyncio.Lock()
        self._lc0_lock = asyncio.Lock()
        self._generation = 0
        self._active_task: asyncio.Task[AnalysisResult | None] | None = None
        self._ponder_task: asyncio.Task[None] | None = None
        self._pondering_active = False
        self._prev_player_eval_cp: int | None = None
        self._prev_eval_fen: str | None = None

    @property
    def status(self) -> EngineStatus:
        return self._status

    def set_multipv(self, multipv: int) -> None:
        """Update MultiPV count dynamically for subsequent analyses."""
        clamped = max(1, min(10, int(multipv)))
        self.config = _replace_multipv(self.config, clamped)
        self._analysis_cache.clear()

    def set_show_threat(self, enabled: bool) -> None:
        """Toggle opponent threat probing dynamically for subsequent analyses."""
        self.config = replace(self.config, show_threat=bool(enabled))
        self._analysis_cache.clear()

    def reset_eval_history(self) -> None:
        """Clear previous eval snapshot so new games never emit false blunder tags."""
        self._prev_player_eval_cp = None
        self._prev_eval_fen = None

    async def set_target_elo(self, target_elo: int | None) -> None:
        """Update target Elo preset dynamically and apply Stockfish UCI options."""
        profile = get_elo_profile(target_elo)
        normalized = profile.elo if profile is not None else None
        self.config = _replace_target_elo(self.config, normalized)
        self._analysis_cache.clear()
        async with self._sf_lock:
            if self._stockfish is not None:
                await self._apply_stockfish_strength_options(self._stockfish)

    async def _apply_stockfish_strength_options(self, engine: Any) -> None:
        """Configure Stockfish strength options without violating UCI_Elo bounds."""
        options = getattr(engine, "options", {}) or {}
        profile = get_elo_profile(self.config.stockfish.target_elo)
        desired: dict[str, Any] = {}
        if profile is not None and profile.uci_elo is not None:
            if "UCI_LimitStrength" in options:
                desired["UCI_LimitStrength"] = True
            if "UCI_Elo" in options:
                opt = options["UCI_Elo"]
                lo = int(getattr(opt, "min", STOCKFISH_MIN_UCI_ELO) or STOCKFISH_MIN_UCI_ELO)
                hi = int(getattr(opt, "max", STOCKFISH_MAX_UCI_ELO) or STOCKFISH_MAX_UCI_ELO)
                desired["UCI_Elo"] = max(lo, min(hi, int(profile.uci_elo)))
        else:
            if "UCI_LimitStrength" in options:
                desired["UCI_LimitStrength"] = False
        if desired:
            await engine.configure(desired)

    async def set_lc0_enabled(self, enabled: bool) -> EngineStatus:
        """Enable or disable Lc0 GPU engine at runtime without restarting Stockfish."""
        self.config = _replace_lc0_enabled(self.config, bool(enabled))
        if not enabled:
            async with self._lc0_lock:
                await self._quit_engine(self._lc0)
                self._lc0 = None
            self._status = EngineStatus(
                stockfish_ready=self._stockfish is not None,
                lc0_ready=False,
                lc0_reason="Lc0 disabled at runtime.",
                last_error=self._status.last_error,
            )
            return self._status

        if self._lc0 is not None:
            return self._status
        ok = await self._respawn_lc0()
        if not ok and not self._status.lc0_reason:
            self._status = EngineStatus(
                stockfish_ready=self._stockfish is not None,
                lc0_ready=False,
                lc0_reason="Lc0 unavailable (Stockfish-only mode).",
                last_error=self._status.last_error,
            )
        return self._status

    async def start(self) -> EngineStatus:
        """Initialize tablebases, opening books, HTTP client, Stockfish, and Lc0."""
        if self._http_client is None:
            self._http_client = httpx.AsyncClient()
            self._owns_http_client = True

        self._open_optional_databases()

        sf_ready = False
        sf_error = ""
        try:
            self._stockfish = await self._spawn_stockfish()
            sf_ready = self._stockfish is not None
        except Exception as exc:
            sf_error = _format_spawn_error(
                "Stockfish", self.config.stockfish.binary_path, exc
            )
            logger.warning(sf_error)

        lc0_ready = False
        lc0_reason = ""
        if not self.config.lc0.enabled:
            lc0_reason = "Lc0 disabled in config."
        else:
            try:
                self._lc0, lc0_reason = await self._spawn_lc0()
                lc0_ready = self._lc0 is not None
            except Exception as exc:
                lc0_reason = _format_spawn_error(
                    "Lc0", self.config.lc0.binary_path, exc
                )
                logger.warning(lc0_reason)

        self._status = EngineStatus(
            stockfish_ready=sf_ready,
            lc0_ready=lc0_ready,
            lc0_reason=lc0_reason,
            last_error=sf_error,
        )
        return self._status

    async def stop(self) -> None:
        """Cancel active analysis and cleanly release all engines and resources."""
        self._generation += 1
        await self._cancel_and_await_ponder()
        if self._active_task is not None and not self._active_task.done():
            self._active_task.cancel()
            try:
                await self._active_task
            except asyncio.CancelledError:
                pass
        self._active_task = None

        await self._quit_engine(self._stockfish)
        self._stockfish = None
        await self._quit_engine(self._lc0)
        self._lc0 = None

        if self._owns_syzygy and self._syzygy_tb is not None:
            try:
                self._syzygy_tb.close()
            except Exception:
                pass
            self._syzygy_tb = None

        if self._owns_polyglot and self._polyglot_reader is not None:
            try:
                self._polyglot_reader.close()
            except Exception:
                pass
            self._polyglot_reader = None

        if self._owns_http_client and self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None

        self._status = EngineStatus(
            stockfish_ready=False,
            lc0_ready=False,
            lc0_reason="Stopped",
        )

    def _open_optional_databases(self) -> None:
        if self._syzygy_tb is None and self.config.tablebase.local_syzygy_path:
            syz_path = Path(self.config.tablebase.local_syzygy_path)
            if syz_path.exists():
                try:
                    self._syzygy_tb = chess.syzygy.open_tablebase(str(syz_path))
                    self._owns_syzygy = True
                except Exception as exc:
                    logger.warning("Failed to open local Syzygy at %s: %s", syz_path, exc)

        if self._polyglot_reader is None and self.config.opening_book.polyglot_path:
            book_path = Path(self.config.opening_book.polyglot_path)
            if book_path.exists():
                try:
                    self._polyglot_reader = chess.polyglot.open_reader(str(book_path))
                    self._owns_polyglot = True
                except Exception as exc:
                    logger.warning("Failed to open Polyglot book at %s: %s", book_path, exc)

    async def _configure_if_supported(
        self, engine: Any, desired: dict[str, Any]
    ) -> None:
        """Apply only UCI options exposed by the engine."""
        options = getattr(engine, "options", {}) or {}
        supported = {k: v for k, v in desired.items() if k in options}
        if supported:
            await engine.configure(supported)

    async def _spawn_stockfish(self) -> Any | None:
        binary = self.config.stockfish.binary_path
        if self._stockfish_factory is _default_popen_uci and not Path(binary).exists():
            raise FileNotFoundError(binary)
        engine = await self._stockfish_factory(binary)
        await self._configure_if_supported(
            engine,
            {
                "Threads": int(self.config.stockfish.threads),
                "Hash": int(self.config.stockfish.hash_mb),
                "UCI_ShowWDL": True,
            },
        )
        await self._apply_stockfish_strength_options(engine)
        return engine

    async def _spawn_lc0(self) -> tuple[Any | None, str]:
        binary = self.config.lc0.binary_path
        weights = self.config.lc0.weights_path
        if self._lc0_factory is _default_popen_uci:
            if not Path(binary).exists():
                return None, f"Lc0 binary not found at '{binary}' (Stockfish-only mode)."
            if not Path(weights).exists():
                return None, f"Lc0 weights not found at '{weights}' (Stockfish-only mode)."
        engine = await self._lc0_factory(binary)
        await self._configure_if_supported(
            engine,
            {
                "Backend": self.config.lc0.backend,
                "WeightsFile": str(weights),
                "MinibatchSize": int(self.config.lc0.minibatch_size),
                "UCI_ShowWDL": True,
            },
        )
        return engine, ""

    async def _quit_engine(self, engine: Any | None) -> None:
        if engine is None:
            return
        try:
            await engine.quit()
        except Exception:
            pass

    async def _respawn_stockfish(self) -> bool:
        async with self._sf_lock:
            await self._quit_engine(self._stockfish)
            self._stockfish = None
            try:
                self._stockfish = await self._spawn_stockfish()
                self._status = EngineStatus(
                    stockfish_ready=self._stockfish is not None,
                    lc0_ready=self._lc0 is not None,
                    lc0_reason=self._status.lc0_reason,
                    last_error="",
                )
                return self._stockfish is not None
            except Exception as exc:
                err = _format_spawn_error(
                    "Stockfish", self.config.stockfish.binary_path, exc
                )
                logger.error(err)
                self._status = EngineStatus(
                    stockfish_ready=False,
                    lc0_ready=self._lc0 is not None,
                    lc0_reason=self._status.lc0_reason,
                    last_error=err,
                )
                return False

    async def _respawn_lc0(self) -> bool:
        async with self._lc0_lock:
            await self._quit_engine(self._lc0)
            self._lc0 = None
            try:
                self._lc0, reason = await self._spawn_lc0()
                self._status = EngineStatus(
                    stockfish_ready=self._stockfish is not None,
                    lc0_ready=self._lc0 is not None,
                    lc0_reason=reason,
                    last_error=self._status.last_error,
                )
                return self._lc0 is not None
            except Exception as exc:
                reason = _format_spawn_error(
                    "Lc0", self.config.lc0.binary_path, exc
                )
                logger.warning(reason)
                self._status = EngineStatus(
                    stockfish_ready=self._stockfish is not None,
                    lc0_ready=False,
                    lc0_reason=reason,
                    last_error=self._status.last_error,
                )
                return False

    @property
    def is_pondering(self) -> bool:
        return self._pondering_active

    def cancel_ponder(self) -> None:
        """Cancel any active background ponder search immediately."""
        self._pondering_active = False
        if self._ponder_task is not None and not self._ponder_task.done():
            self._ponder_task.cancel()

    async def _cancel_and_await_ponder(self) -> None:
        task = self._ponder_task
        self._ponder_task = None
        self._pondering_active = False
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass

    def cancel_active(self) -> None:
        """Invalidate and cancel any currently running analysis or ponder task."""
        self._generation += 1
        self.cancel_ponder()
        if self._active_task is not None and not self._active_task.done():
            self._active_task.cancel()

    async def analyze(
        self,
        fen: str,
        on_update: UpdateCallback | None = None,
        *,
        player_orientation: str | None = None,
    ) -> AnalysisResult | None:
        """Run the 4-tier analysis waterfall, preempting any previous FEN or ponder."""
        self.cancel_active()
        generation = self._generation

        board = validate_fen(fen)
        if board is None:
            logger.debug("Rejected invalid FEN before engine analysis: %r", fen)
            return None

        if board.is_game_over():
            logger.debug("Skipping analysis for terminal position: %s", fen)
            return None

        orientation = (
            player_orientation
            if player_orientation in {"white", "black"}
            else self.config.orientation
        )

        task = asyncio.create_task(
            self._run_waterfall(board, generation, on_update, orientation)
        )
        self._active_task = task
        try:
            return await task
        except asyncio.CancelledError:
            return None
        finally:
            if self._active_task is task:
                self._active_task = None

    async def _run_waterfall(
        self,
        board: chess.Board,
        generation: int,
        on_update: UpdateCallback | None,
        player_orientation: str = "white",
    ) -> AnalysisResult | None:
        fen = board.fen()
        if board.board_fen() == chess.STARTING_BOARD_FEN:
            self.reset_eval_history()

        target_elo = self.config.stockfish.target_elo
        elo_profile = get_elo_profile(target_elo)
        effective_elo = elo_profile.elo if elo_profile is not None else None
        cache_key = (
            fen,
            effective_elo,
            self.config.stockfish.multipv,
            self.config.show_threat,
            self._lc0 is not None and elo_profile is None,
        )
        if self._cache_size > 0 and cache_key in self._analysis_cache:
            cached = self._analysis_cache.pop(cache_key)
            self._analysis_cache[cache_key] = cached
            replayed = replace(cached, timestamp_ms=time.monotonic() * 1000.0)
            if generation == self._generation and on_update is not None:
                on_update(replayed)
            return replayed

        def store_cache(res: AnalysisResult) -> AnalysisResult:
            if self._cache_size > 0 and res.is_final:
                self._analysis_cache[cache_key] = res
                self._analysis_cache.move_to_end(cache_key)
                while len(self._analysis_cache) > self._cache_size:
                    self._analysis_cache.popitem(last=False)
            return res

        last_emit_ms = -1e9
        last_emitted_moves: tuple[str | None, str | None] | None = None
        player_color = chess.BLACK if player_orientation == "black" else chess.WHITE
        prev_player_cp = self._prev_player_eval_cp

        def to_player_pov(ev: MoveEvaluation | None) -> tuple[int | None, int | None]:
            if ev is None:
                return None, None
            sign = 1 if board.turn == player_color else -1
            cp = ev.score_cp * sign if ev.score_cp is not None else None
            mate = ev.mate_in * sign if ev.mate_in is not None else None
            return cp, mate

        def attach_tactics(result: AnalysisResult, threat: ThreatInfo | None = None) -> AnalysisResult:
            top_ev = result.lines[0] if result.lines else None
            p_cp, p_mate = to_player_pov(top_ev)
            tags = explain_tactics(
                board,
                result.best_move,
                current_eval_cp=p_cp,
                prev_eval_cp=prev_player_cp,
                mate_in=p_mate,
                threat=threat,
                player_orientation=player_orientation,
            )
            if result.is_final and p_cp is not None and fen != self._prev_eval_fen:
                self._prev_player_eval_cp = p_cp
                self._prev_eval_fen = fen
            return AnalysisResult(
                fen=result.fen,
                tier=result.tier,
                lines=result.lines,
                best_move=result.best_move,
                wdl=result.wdl,
                strategic_move=result.strategic_move,
                strategic_wdl=result.strategic_wdl,
                depth=result.depth,
                is_final=result.is_final,
                timestamp_ms=result.timestamp_ms,
                threat=threat,
                tactical_tags=tags,
                target_elo=effective_elo,
            )

        def emit(result: AnalysisResult) -> None:
            nonlocal last_emit_ms, last_emitted_moves
            if generation != self._generation or on_update is None:
                return
            now_ms = time.monotonic() * 1000.0
            moves_key = (result.best_move, result.strategic_move)
            should_emit = (
                result.is_final
                or last_emitted_moves is None
                or moves_key != last_emitted_moves
                or (now_ms - last_emit_ms) >= MIN_STREAM_EMIT_INTERVAL_MS
            )
            if should_emit:
                last_emit_ms = now_ms
                last_emitted_moves = moves_key
                on_update(result)

        # Max-strength mode uses Syzygy (Tier 1) and Polyglot/Cloud/ChessDB (Tier 2).
        # Elo-limited mode skips external full-strength databases and Lc0.
        if elo_profile is None:
            # Tier 1: <= 7 pieces (Local Syzygy -> Lichess Tablebase API)
            if len(board.piece_map()) <= SYZYGY_MAX_PIECES:
                tb_result = self._query_local_syzygy(board)
                if tb_result is None and self.config.tablebase.use_lichess_api_fallback:
                    tb_timeout = (
                        min(self.config.tablebase.timeout_sec, FAST_TABLEBASE_TIMEOUT_SEC)
                        if self._stockfish is not None
                        else self.config.tablebase.timeout_sec
                    )
                    tb_result = await self._query_lichess_tablebase(board, timeout_sec=tb_timeout)
                if generation != self._generation:
                    return None
                if tb_result is not None:
                    tb_result = store_cache(attach_tactics(tb_result))
                    emit(tb_result)
                    return tb_result

            # Tier 2: Opening book (Local Polyglot -> race Lichess Cloud Eval & ChessDB)
            opening_result = self._query_local_polyglot(board)
            if opening_result is None:
                opening_result = await self._query_tier2_cloud(board)
            if generation != self._generation:
                return None
            if opening_result is not None:
                opening_result = store_cache(attach_tactics(opening_result))
                emit(opening_result)
                return opening_result

        # Tier 3 (Stockfish CPU) & Tier 4 (Lc0 RTX GPU in Max mode only)
        use_lc0 = self._lc0 is not None and elo_profile is None
        if self._stockfish is None and not use_lc0:
            return None

        # Ensure any previous background ponder is fully stopped & threads restored.
        await self._cancel_and_await_ponder()

        latest_sf_lines: dict[int, MoveEvaluation] = {}
        depth_buckets: dict[int, dict[int, MoveEvaluation]] = {}
        highest_seen_depth = 0
        published_depth = 0
        published_sf_lines: list[MoveEvaluation] = []
        locked_move: str | None = None
        locked_cp: int | None = None
        challenger_move: str | None = None
        challenger_streak = 0
        sf_done = self._stockfish is None
        lc0_eval: MoveEvaluation | None = None
        lc0_done = not use_lc0
        latest_result: AnalysisResult | None = None
        threat_info: ThreatInfo | None = None

        legal_count = board.legal_moves.count()
        if elo_profile is not None:
            search_multipv = elo_profile.candidate_multipv
        else:
            search_multipv = self.config.stockfish.multipv
        expected_sf_lines = max(1, min(search_multipv, max(1, legal_count)))

        def _flush_best_sf_lines(*, is_final: bool) -> None:
            nonlocal published_sf_lines, published_depth
            nonlocal locked_move, locked_cp, challenger_move, challenger_streak
            raw_ordered: list[MoveEvaluation] = []
            # Prefer the deepest bucket that contains at least as many lines as latest
            # (or the deepest available bucket on single-PV / final flush).
            complete_depths = [
                d for d, b in depth_buckets.items() if len(b) >= expected_sf_lines
            ]
            if complete_depths:
                best_d = max(complete_depths)
                bucket = depth_buckets[best_d]
                raw_ordered = [bucket[k] for k in sorted(bucket)]
                published_depth = max(published_depth, best_d)
            elif depth_buckets:
                best_d = max(depth_buckets)
                # Combine deepest bucket with any missing multipv ranks from latest snapshot.
                merged = dict(latest_sf_lines)
                merged.update(depth_buckets[best_d])
                raw_ordered = [merged[k] for k in sorted(merged)]
                published_depth = max(published_depth, best_d)
            elif latest_sf_lines:
                raw_ordered = [latest_sf_lines[k] for k in sorted(latest_sf_lines)]

            if not raw_ordered:
                return
            if elo_profile is not None:
                published_sf_lines = select_elo_lines(
                    board,
                    raw_ordered,
                    elo_profile,
                    self.config.stockfish.multipv,
                )
            else:
                (
                    published_sf_lines,
                    locked_move,
                    locked_cp,
                    challenger_move,
                    challenger_streak,
                ) = _stabilize_lines(
                    raw_ordered,
                    published_sf_lines,
                    locked_move,
                    locked_cp,
                    challenger_move,
                    challenger_streak,
                    is_final=is_final,
                )

        def build_and_emit(is_final: bool) -> AnalysisResult | None:
            nonlocal latest_result
            if generation != self._generation:
                return None
            ordered_lines = list(published_sf_lines)
            if not ordered_lines and lc0_eval is None:
                return None

            sf_best = ordered_lines[0].move_uci if ordered_lines else None
            sf_wdl = ordered_lines[0].wdl if ordered_lines else None
            sf_depth = ordered_lines[0].depth if ordered_lines else 0

            lc0_best = lc0_eval.move_uci if lc0_eval is not None else None
            lc0_wdl = lc0_eval.wdl if lc0_eval is not None else None

            if ordered_lines and lc0_eval is not None:
                tier = AnalysisTier.DUAL_ENGINE
                best_move = sf_best
                strategic_move = lc0_best if lc0_best != sf_best else None
                wdl = lc0_wdl or sf_wdl
                lines = ordered_lines
            elif ordered_lines:
                tier = AnalysisTier.STOCKFISH
                best_move = sf_best
                strategic_move = None
                wdl = sf_wdl
                lines = ordered_lines
            else:
                tier = AnalysisTier.LC0
                best_move = lc0_best
                strategic_move = None
                wdl = lc0_wdl
                lines = [lc0_eval] if lc0_eval is not None else []
                sf_depth = lc0_eval.depth if lc0_eval is not None else 0

            res = AnalysisResult(
                fen=fen,
                tier=tier,
                lines=lines,
                best_move=best_move,
                wdl=wdl,
                strategic_move=strategic_move,
                strategic_wdl=lc0_wdl,
                depth=sf_depth,
                is_final=is_final,
                timestamp_ms=time.monotonic() * 1000.0,
                threat=threat_info,
                target_elo=effective_elo,
            )
            res = attach_tactics(res, threat=threat_info)
            latest_result = res
            emit(res)
            return res

        async def run_stockfish() -> None:
            nonlocal sf_done, threat_info
            try:
                if self._stockfish is None:
                    return
                if elo_profile is not None:
                    limit = chess.engine.Limit(
                        depth=elo_profile.depth,
                        nodes=elo_profile.nodes,
                        time=elo_profile.max_time_sec,
                    )
                elif legal_count == 1:
                    limit = chess.engine.Limit(
                        depth=min(12, self.config.stockfish.max_depth),
                        time=min(0.15, self.config.stockfish.max_time_sec),
                    )
                else:
                    limit = chess.engine.Limit(
                        depth=self.config.stockfish.max_depth,
                        time=self.config.stockfish.max_time_sec,
                    )
                await self._stream_engine_with_retry(
                    is_stockfish=True,
                    board=board,
                    limit=limit,
                    multipv=search_multipv,
                    generation=generation,
                    on_info=lambda info: _on_sf_info(info),
                    early_stop_mate=(elo_profile is None and search_multipv == 1),
                )
                # Run safe opponent threat probe immediately after Stockfish finishes
                # so the threat arrow appears without waiting on Lc0.
                if (
                    self.config.show_threat
                    and generation == self._generation
                    and self._stockfish is not None
                ):
                    threat_info = await self._probe_opponent_threat(board, generation)
                    if threat_info is not None and not lc0_done:
                        _flush_best_sf_lines(is_final=False)
                        build_and_emit(is_final=False)
            finally:
                sf_done = True
                if not lc0_done:
                    _flush_best_sf_lines(is_final=False)
                    build_and_emit(is_final=False)

        def _on_sf_info(info: dict[str, Any]) -> None:
            nonlocal highest_seen_depth, published_depth, published_sf_lines
            nonlocal locked_move, locked_cp, challenger_move, challenger_streak
            # Drop unstable aspiration-window upperbound/lowerbound partial lines.
            if info.get("upperbound") or info.get("lowerbound"):
                return
            ev = _info_to_move_eval(info, board.turn, source="stockfish")
            if ev is None:
                return
            latest_sf_lines[ev.multipv] = ev
            bucket = depth_buckets.setdefault(ev.depth, {})
            bucket[ev.multipv] = ev

            # In Elo-limited mode, emit once cleanly on completion (15-160 ms) for zero flicker.
            if elo_profile is not None:
                return

            completed_depth: int | None = None
            if ev.depth > highest_seen_depth:
                if highest_seen_depth > published_depth and highest_seen_depth in depth_buckets:
                    completed_depth = highest_seen_depth
                highest_seen_depth = ev.depth

            if len(bucket) >= expected_sf_lines and ev.depth >= published_depth:
                completed_depth = ev.depth

            if completed_depth is None:
                return

            promoted_bucket = depth_buckets.get(completed_depth)
            if not promoted_bucket:
                return
            published_depth = completed_depth
            if completed_depth < MIN_PUBLISH_DEPTH:
                return

            raw_ordered = [promoted_bucket[k] for k in sorted(promoted_bucket)]
            (
                published_sf_lines,
                locked_move,
                locked_cp,
                challenger_move,
                challenger_streak,
            ) = _stabilize_lines(
                raw_ordered,
                published_sf_lines,
                locked_move,
                locked_cp,
                challenger_move,
                challenger_streak,
                is_final=False,
            )
            build_and_emit(is_final=False)

        async def run_lc0() -> None:
            nonlocal lc0_done, lc0_eval
            try:
                if not use_lc0 or self._lc0 is None:
                    return
                limit = chess.engine.Limit(
                    nodes=self.config.lc0.max_nodes,
                    time=self.config.lc0.max_time_sec,
                )
                await self._stream_engine_with_retry(
                    is_stockfish=False,
                    board=board,
                    limit=limit,
                    multipv=1,
                    generation=generation,
                    on_info=lambda info: _on_lc0_info(info),
                )
            finally:
                lc0_done = True
                if not sf_done and published_sf_lines:
                    build_and_emit(is_final=False)

        def _on_lc0_info(info: dict[str, Any]) -> None:
            nonlocal lc0_eval
            ev = _info_to_move_eval(info, board.turn, source="lc0")
            if ev is not None:
                lc0_eval = ev
                nodes_ok = "nodes" not in info or int(info.get("nodes", 0)) >= 64
                # Avoid flashing Lc0 alone while Stockfish is racing to d12 or on <64 nodes.
                if nodes_ok and (published_sf_lines or self._stockfish is None or sf_done):
                    build_and_emit(is_final=False)

        tasks: list[asyncio.Task[None]] = []
        if self._stockfish is not None:
            tasks.append(asyncio.create_task(run_stockfish()))
        if use_lc0:
            tasks.append(asyncio.create_task(run_lc0()))

        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

        _flush_best_sf_lines(is_final=True)
        final_res = build_and_emit(is_final=True)
        chosen = final_res or latest_result
        if chosen is not None and chosen.is_final:
            store_cache(chosen)

        # Smart background pondering on opponent's turn to warm Stockfish Hash (Max mode only).
        if (
            elo_profile is None
            and generation == self._generation
            and chosen is not None
            and chosen.best_move
            and self.config.pondering.enabled
            and self._stockfish is not None
            and board.turn != player_color
        ):
            self._start_ponder(board, chosen.best_move, generation)

        return chosen

    async def _probe_opponent_threat(
        self, board: chess.Board, generation: int
    ) -> ThreatInfo | None:
        """Probe opponent's immediate threat on a validated flipped-turn copy."""
        threat_board = build_threat_board(board)
        if threat_board is None or self._stockfish is None:
            return None
        if generation != self._generation:
            return None

        last_info: dict[str, Any] | None = None
        limit = chess.engine.Limit(
            depth=THREAT_PROBE_DEPTH,
            time=THREAT_PROBE_TIME_SEC,
        )
        try:
            with await self._stockfish.analysis(
                threat_board, limit=limit, multipv=1
            ) as analysis:
                async for info in analysis:
                    if generation != self._generation:
                        return None
                    if info.get("pv"):
                        last_info = info
        except chess.engine.EngineTerminatedError:
            logger.warning("Stockfish terminated during threat probe; respawning.")
            await self._respawn_stockfish()
            return None
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("Threat probe error: %s", exc)
            return None

        if last_info is None:
            return None
        ev = _info_to_move_eval(last_info, threat_board.turn, source="stockfish")
        if ev is None:
            return None
        meaningful = is_threat_meaningful(
            threat_board, ev.move_uci, ev.score_cp, ev.mate_in
        )
        move_san = ""
        try:
            mv = chess.Move.from_uci(ev.move_uci)
            if mv in threat_board.legal_moves:
                move_san = threat_board.san(mv)
        except Exception:
            move_san = ev.move_uci

        return ThreatInfo(
            move_uci=ev.move_uci,
            score_cp=ev.score_cp,
            mate_in=ev.mate_in,
            is_meaningful=meaningful,
            move_san=move_san,
        )

    def _start_ponder(
        self, board: chess.Board, expected_opp_move_uci: str, generation: int
    ) -> None:
        """Start low-CPU background ponder after pushing opponent's expected #1 move."""
        try:
            opp_move = chess.Move.from_uci(expected_opp_move_uci)
        except ValueError:
            return
        if opp_move not in board.legal_moves:
            return
        ponder_board = board.copy()
        ponder_board.push(opp_move)
        if not ponder_board.is_valid() or ponder_board.is_game_over():
            return

        async def _run_ponder() -> None:
            engine = self._stockfish
            if engine is None or generation != self._generation:
                return
            self._pondering_active = True
            ponder_threads = max(1, int(self.config.pondering.ponder_threads))
            normal_threads = max(1, int(self.config.stockfish.threads))
            lowered = False
            try:
                if ponder_threads != normal_threads:
                    await self._configure_if_supported(
                        engine, {"Threads": ponder_threads}
                    )
                    lowered = True
                limit = chess.engine.Limit(
                    time=float(self.config.pondering.ponder_max_time_sec)
                )
                with await engine.analysis(
                    ponder_board, limit=limit, multipv=1
                ) as analysis:
                    async for _info in analysis:
                        if generation != self._generation:
                            break
            except asyncio.CancelledError:
                raise
            except chess.engine.EngineTerminatedError:
                logger.warning("Stockfish terminated during ponder; respawning.")
                await self._respawn_stockfish()
            except Exception as exc:
                logger.debug("Background ponder stopped: %s", exc)
            finally:
                self._pondering_active = False
                if lowered and self._stockfish is engine:
                    try:
                        await self._configure_if_supported(
                            engine, {"Threads": normal_threads}
                        )
                    except Exception:
                        pass

        self.cancel_ponder()
        self._ponder_task = asyncio.create_task(_run_ponder())

    async def _stream_engine_with_retry(
        self,
        *,
        is_stockfish: bool,
        board: chess.Board,
        limit: chess.engine.Limit,
        multipv: int,
        generation: int,
        on_info: Callable[[dict[str, Any]], None],
        early_stop_mate: bool = False,
    ) -> None:
        # Final safety guard directly adjacent to UCI calls.
        if not board.is_valid():
            return

        for attempt in range(2):
            engine = self._stockfish if is_stockfish else self._lc0
            if engine is None:
                return
            last_mate: tuple[str, int, int] | None = None
            try:
                with await engine.analysis(
                    board, limit=limit, multipv=multipv
                ) as analysis:
                    async for info in analysis:
                        if generation != self._generation:
                            return
                        on_info(info)
                        if (
                            early_stop_mate
                            and not (info.get("upperbound") or info.get("lowerbound"))
                            and info.get("pv")
                        ):
                            depth = int(info.get("depth", 0))
                            _cp, mate_in = _extract_score(info, board.turn)
                            if mate_in is not None and depth >= 16:
                                first_mv = info["pv"][0]
                                mv_uci = (
                                    first_mv.uci()
                                    if isinstance(first_mv, chess.Move)
                                    else str(first_mv)
                                )
                                if (
                                    last_mate is not None
                                    and last_mate[0] == mv_uci
                                    and last_mate[1] == mate_in
                                    and depth > last_mate[2]
                                ):
                                    return
                                last_mate = (mv_uci, mate_in, depth)
                            else:
                                last_mate = None
                return
            except chess.engine.EngineTerminatedError:
                name = "Stockfish" if is_stockfish else "Lc0"
                logger.warning("%s terminated unexpectedly (attempt %d); respawning.", name, attempt + 1)
                if attempt >= 1:
                    return
                ok = (
                    await self._respawn_stockfish()
                    if is_stockfish
                    else await self._respawn_lc0()
                )
                if not ok:
                    return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                name = "Stockfish" if is_stockfish else "Lc0"
                logger.warning("%s analysis error: %s", name, exc)
                return

    def _query_local_syzygy(self, board: chess.Board) -> AnalysisResult | None:
        if self._syzygy_tb is None:
            return None
        try:
            candidates: list[tuple[int, int, str]] = []
            for move in board.legal_moves:
                board.push(move)
                try:
                    # Negate because probe returns score for the opponent to move.
                    wdl_after = -int(self._syzygy_tb.probe_wdl(board))
                    dtz_after = -int(self._syzygy_tb.probe_dtz(board))
                finally:
                    board.pop()
                candidates.append((wdl_after, dtz_after, move.uci()))
        except Exception as exc:
            logger.debug("Local Syzygy miss/error for %s: %s", board.fen(), exc)
            return None

        if not candidates:
            return None

        def sort_key(item: tuple[int, int, str]) -> tuple[int, int]:
            wdl_val, dtz_val, _ = item
            # For wins prefer shortest DTZ; for losses prefer longest resistance.
            if wdl_val > 0:
                return (wdl_val, -abs(dtz_val))
            if wdl_val < 0:
                return (wdl_val, abs(dtz_val))
            return (0, 0)

        candidates.sort(key=sort_key, reverse=True)
        lines: list[MoveEvaluation] = []
        for idx, (wdl_val, dtz_val, move_uci) in enumerate(
            candidates[: self.config.stockfish.multipv], start=1
        ):
            wdl = _syzygy_wdl_to_obj(wdl_val)
            score_cp = 10000 if wdl_val > 0 else (-10000 if wdl_val < 0 else 0)
            lines.append(
                MoveEvaluation(
                    move_uci=move_uci,
                    score_cp=score_cp,
                    mate_in=None,
                    depth=0,
                    pv=(move_uci,),
                    multipv=idx,
                    wdl=wdl,
                    dtz=dtz_val,
                    source="syzygy_local",
                )
            )

        best = lines[0]
        return AnalysisResult(
            fen=board.fen(),
            tier=AnalysisTier.SYZYGY_LOCAL,
            lines=lines,
            best_move=best.move_uci,
            wdl=best.wdl,
            depth=0,
            is_final=True,
            timestamp_ms=time.monotonic() * 1000.0,
        )

    async def _query_lichess_tablebase(
        self, board: chess.Board, *, timeout_sec: float | None = None
    ) -> AnalysisResult | None:
        if self._http_client is None:
            return None
        try:
            resp = await self._http_client.get(
                LICHESS_TABLEBASE_URL,
                params={"fen": board.fen()},
                timeout=(
                    self.config.tablebase.timeout_sec
                    if timeout_sec is None
                    else timeout_sec
                ),
            )
            if resp.status_code != 200:
                return None
            payload = resp.json()
        except Exception as exc:
            logger.debug("Lichess tablebase API fallback error: %s", exc)
            return None

        raw_moves = payload.get("moves") or []
        if not raw_moves:
            return None

        lines: list[MoveEvaluation] = []
        for idx, entry in enumerate(raw_moves[: self.config.stockfish.multipv], start=1):
            move_uci = entry.get("uci")
            if not move_uci:
                continue
            category = str(entry.get("category", "")).lower()
            # Lichess `moves` categories describe the position from the opponent's perspective.
            if category in {"loss", "blessed-loss", "maybe-loss"}:
                wdl = WDL(1000, 0, 0)
                score_cp = 10000
            elif category in {"win", "cursed-win", "maybe-win"}:
                wdl = WDL(0, 0, 1000)
                score_cp = -10000
            else:
                wdl = WDL(0, 1000, 0)
                score_cp = 0
            lines.append(
                MoveEvaluation(
                    move_uci=move_uci,
                    score_cp=score_cp,
                    mate_in=None,
                    depth=0,
                    pv=(move_uci,),
                    multipv=idx,
                    wdl=wdl,
                    dtz=entry.get("dtz"),
                    source="syzygy_api",
                )
            )

        if not lines:
            return None
        return AnalysisResult(
            fen=board.fen(),
            tier=AnalysisTier.SYZYGY_API,
            lines=lines,
            best_move=lines[0].move_uci,
            wdl=lines[0].wdl,
            depth=0,
            is_final=True,
            timestamp_ms=time.monotonic() * 1000.0,
        )

    def _query_local_polyglot(self, board: chess.Board) -> AnalysisResult | None:
        if self._polyglot_reader is None:
            return None
        try:
            entries = sorted(
                self._polyglot_reader.find_all(board),
                key=lambda e: e.weight,
                reverse=True,
            )
        except Exception as exc:
            logger.debug("Polyglot read error: %s", exc)
            return None

        if not entries:
            return None

        lines: list[MoveEvaluation] = []
        for idx, entry in enumerate(entries[: self.config.stockfish.multipv], start=1):
            move_uci = entry.move.uci()
            lines.append(
                MoveEvaluation(
                    move_uci=move_uci,
                    score_cp=None,
                    mate_in=None,
                    depth=0,
                    pv=(move_uci,),
                    multipv=idx,
                    source="polyglot",
                )
            )

        return AnalysisResult(
            fen=board.fen(),
            tier=AnalysisTier.POLYGLOT,
            lines=lines,
            best_move=lines[0].move_uci,
            depth=0,
            is_final=True,
            timestamp_ms=time.monotonic() * 1000.0,
        )

    async def _query_tier2_cloud(self, board: chess.Board) -> AnalysisResult | None:
        """Race Lichess Cloud Eval and ChessDB concurrently with strict timeouts."""
        tasks: list[asyncio.Task[AnalysisResult | None]] = []
        if (
            self.config.opening_book.use_lichess_cloud_eval
            and board.fullmove_number <= CLOUD_EVAL_MAX_FULLMOVE
        ):
            ce_timeout = (
                min(self.config.opening_book.timeout_sec, FAST_CLOUD_EVAL_TIMEOUT_SEC)
                if self._stockfish is not None
                else self.config.opening_book.timeout_sec
            )
            tasks.append(
                asyncio.create_task(
                    self._query_lichess_cloud_eval(board, timeout_sec=ce_timeout)
                )
            )
        if (
            self.config.opening_book.use_chessdb
            and board.fullmove_number <= CLOUD_EVAL_MAX_FULLMOVE
        ):
            raw_cdb = min(
                float(self.config.opening_book.chessdb_timeout_sec),
                MAX_CHESSDB_TIMEOUT_SEC,
            )
            cdb_timeout = (
                min(raw_cdb, FAST_CHESSDB_TIMEOUT_SEC)
                if self._stockfish is not None
                else raw_cdb
            )
            tasks.append(
                asyncio.create_task(
                    self._query_chessdb(board, timeout_sec=cdb_timeout)
                )
            )

        if not tasks:
            return None

        pending: set[asyncio.Task[AnalysisResult | None]] = set(tasks)
        try:
            while pending:
                done, pending = await asyncio.wait(
                    pending, return_when=asyncio.FIRST_COMPLETED
                )
                for finished in done:
                    try:
                        res = finished.result()
                    except Exception:
                        res = None
                    if res is not None:
                        return res
            return None
        finally:
            for leftover in pending:
                leftover.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

    async def _query_chessdb(
        self, board: chess.Board, *, timeout_sec: float | None = None
    ) -> AnalysisResult | None:
        """Query ChessDB cloud API (queryall) with strict non-blocking timeout."""
        if self._http_client is None:
            return None
        effective_timeout = min(
            MAX_CHESSDB_TIMEOUT_SEC,
            float(
                self.config.opening_book.chessdb_timeout_sec
                if timeout_sec is None
                else timeout_sec
            ),
        )
        try:
            resp = await self._http_client.get(
                CHESSDB_URL,
                params={
                    "action": "queryall",
                    "board": board.fen(),
                    "json": "1",
                },
                timeout=effective_timeout,
            )
            if resp.status_code != 200:
                return None
            payload = resp.json()
        except Exception as exc:
            logger.debug("ChessDB query error: %s", exc)
            return None

        if not isinstance(payload, dict) or payload.get("status") != "ok":
            return None
        raw_moves = payload.get("moves")
        if not isinstance(raw_moves, list) or not raw_moves:
            return None

        lines: list[MoveEvaluation] = []
        for idx, entry in enumerate(raw_moves[: self.config.stockfish.multipv], start=1):
            if not isinstance(entry, dict):
                continue
            move_uci = str(entry.get("uci", "")).strip()
            if len(move_uci) < 4:
                continue
            score_raw = entry.get("score")
            score_cp = int(score_raw) if isinstance(score_raw, (int, float)) else None
            lines.append(
                MoveEvaluation(
                    move_uci=move_uci,
                    score_cp=score_cp,
                    mate_in=None,
                    depth=0,
                    pv=(move_uci,),
                    multipv=idx,
                    source="chessdb",
                )
            )

        if not lines:
            return None
        return AnalysisResult(
            fen=board.fen(),
            tier=AnalysisTier.CHESSDB,
            lines=lines,
            best_move=lines[0].move_uci,
            depth=0,
            is_final=True,
            timestamp_ms=time.monotonic() * 1000.0,
        )

    async def _query_lichess_cloud_eval(
        self, board: chess.Board, *, timeout_sec: float | None = None
    ) -> AnalysisResult | None:
        if self._http_client is None:
            return None
        try:
            resp = await self._http_client.get(
                LICHESS_CLOUD_EVAL_URL,
                params={
                    "fen": board.fen(),
                    "multiPv": self.config.stockfish.multipv,
                },
                timeout=(
                    self.config.opening_book.timeout_sec
                    if timeout_sec is None
                    else timeout_sec
                ),
            )
            if resp.status_code != 200:
                return None
            payload = resp.json()
        except Exception as exc:
            logger.debug("Lichess cloud eval error: %s", exc)
            return None

        pvs = payload.get("pvs") or []
        if not pvs:
            return None

        depth = int(payload.get("depth", 0))
        lines: list[MoveEvaluation] = []
        for idx, pv_entry in enumerate(pvs[: self.config.stockfish.multipv], start=1):
            moves_str = str(pv_entry.get("moves", "")).strip()
            if not moves_str:
                continue
            pv_tuple = tuple(moves_str.split())
            cp_raw = pv_entry.get("cp")
            mate_raw = pv_entry.get("mate")
            # Lichess cloud eval reports cp/mate from White's perspective; convert to side-to-move.
            sign = 1 if board.turn == chess.WHITE else -1
            score_cp = int(cp_raw) * sign if cp_raw is not None else None
            mate_in = int(mate_raw) * sign if mate_raw is not None else None
            lines.append(
                MoveEvaluation(
                    move_uci=pv_tuple[0],
                    score_cp=score_cp,
                    mate_in=mate_in,
                    depth=depth,
                    pv=pv_tuple,
                    multipv=idx,
                    source="cloud_eval",
                )
            )

        if not lines:
            return None
        return AnalysisResult(
            fen=board.fen(),
            tier=AnalysisTier.CLOUD_EVAL,
            lines=lines,
            best_move=lines[0].move_uci,
            depth=depth,
            is_final=True,
            timestamp_ms=time.monotonic() * 1000.0,
        )


def _syzygy_wdl_to_obj(wdl_val: int) -> WDL:
    if wdl_val > 0:
        return WDL(1000, 0, 0)
    if wdl_val < 0:
        return WDL(0, 0, 1000)
    return WDL(0, 1000, 0)


def _replace_multipv(config: AppConfig, multipv: int) -> AppConfig:
    from dataclasses import replace

    return replace(config, stockfish=replace(config.stockfish, multipv=multipv))


def _replace_lc0_enabled(config: AppConfig, enabled: bool) -> AppConfig:
    return replace(config, lc0=replace(config.lc0, enabled=enabled))


def _replace_target_elo(config: AppConfig, target_elo: int | None) -> AppConfig:
    return replace(config, stockfish=replace(config.stockfish, target_elo=target_elo))

"""End-to-end pipeline integration tests (Milestone 5)."""

from __future__ import annotations

import os
from typing import Any

import chess
import chess.engine
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from src.capture import CaptureLoop, ScreenCapturer
from src.engine import SuperEngineOrchestrator
from src.models import (
    AnalysisResult,
    AnalysisTier,
    AppConfig,
    BoardFrame,
    BoardRect,
    CaptureConfig,
    Lc0Config,
    OpeningBookConfig,
    StockfishConfig,
    TablebaseConfig,
)
from src.overlay import BoardOverlay
from src.recognizer import BoardRecognizer


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app  # type: ignore[return-value]


class _FakeStream:
    """Sync context manager + async iterator matching python-chess AnalysisResult."""

    def __init__(self, infos: list[dict[str, Any]]) -> None:
        self._infos = infos
        self._idx = 0

    def __enter__(self) -> "_FakeStream":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    def __aiter__(self) -> "_FakeStream":
        return self

    async def __anext__(self) -> dict[str, Any]:
        if self._idx >= len(self._infos):
            raise StopAsyncIteration
        item = self._infos[self._idx]
        self._idx += 1
        return item


class _FakeEngine:
    def __init__(self, move_uci: str, cp: int, wdl: tuple[int, int, int]) -> None:
        self.move_uci = move_uci
        self.cp = cp
        self.wdl = wdl
        self.options = {
            "Threads": object(),
            "Hash": object(),
            "UCI_ShowWDL": object(),
            "Backend": object(),
            "WeightsFile": object(),
            "MinibatchSize": object(),
        }
        self.last_multipv = 1
        self.quit_called = False

    async def configure(self, _opts: dict[str, Any]) -> None:
        return None

    async def analysis(
        self,
        _board: chess.Board,
        limit: chess.engine.Limit,
        multipv: int = 1,
    ) -> _FakeStream:
        self.last_multipv = multipv
        return _FakeStream(
            [
                {
                    "pv": [chess.Move.from_uci(self.move_uci)],
                    "score": chess.engine.PovScore(chess.engine.Cp(self.cp), chess.WHITE),
                    "depth": 20,
                    "multipv": 1,
                    "wdl": chess.engine.PovWdl(chess.engine.Wdl(*self.wdl), chess.WHITE),
                }
            ]
        )

    async def quit(self) -> None:
        self.quit_called = True


async def test_end_to_end_pipeline_capture_to_overlay(qapp: QApplication) -> None:
    rect = BoardRect(0, 0, 320, 320)
    overlay = BoardOverlay(board_rect=rect, orientation="white")
    emitted_frames: list[BoardFrame] = []

    clock = {"t": 0.0}
    img = np.full((320, 320, 3), 120, dtype=np.uint8)
    capturer = ScreenCapturer(capture_fn=lambda _r: img)
    loop = CaptureLoop(
        rect,
        CaptureConfig(fps=15, stable_frames_required=2, stable_window_ms=80.0),
        on_frame=emitted_frames.append,
        capturer=capturer,
        clock_ms=lambda: clock["t"],
    )

    assert loop.step() is None
    clock["t"] = 100.0
    frame = loop.step()
    assert frame is not None
    assert len(emitted_frames) == 1

    recognizer = BoardRecognizer(
        orientation="white",
        predict_fn=lambda _bgr: {"fen": chess.STARTING_BOARD_FEN, "confidence": 0.99},
    )
    pos = recognizer.recognize(frame)
    assert pos is not None
    assert pos.fen == chess.STARTING_FEN

    sf_eng = _FakeEngine("e2e4", 35, (420, 480, 100))
    lc0_eng = _FakeEngine("c2c4", 28, (440, 470, 90))

    async def sf_factory(_p: str) -> _FakeEngine:
        return sf_eng

    async def lc0_factory(_p: str) -> _FakeEngine:
        return lc0_eng

    cfg = AppConfig(
        board_rect=rect,
        stockfish=StockfishConfig(binary_path="mock_sf", multipv=3),
        lc0=Lc0Config(enabled=True, binary_path="mock_lc0", weights_path="mock_w"),
        tablebase=TablebaseConfig(use_lichess_api_fallback=False),
        opening_book=OpeningBookConfig(use_lichess_cloud_eval=False),
    )
    orch = SuperEngineOrchestrator(
        cfg, stockfish_factory=sf_factory, lc0_factory=lc0_factory
    )
    status = await orch.start()
    assert status.stockfish_ready and status.lc0_ready

    received: list[AnalysisResult] = []
    res = await orch.analyze(
        pos.fen,
        on_update=lambda r: (received.append(r), overlay.set_analysis(r)),
    )
    assert res is not None
    assert res.tier == AnalysisTier.DUAL_ENGINE
    assert res.best_move == "e2e4"
    assert res.strategic_move == "c2c4"
    assert overlay.current_analysis is not None
    assert overlay.current_analysis.strategic_move == "c2c4"

    # Runtime MultiPV toggle
    orch.set_multipv(1)
    assert orch.config.stockfish.multipv == 1
    await orch.analyze(pos.fen)
    assert sf_eng.last_multipv == 1

    # Runtime Lc0 disable -> degrades cleanly to Stockfish-only
    off_status = await orch.set_lc0_enabled(False)
    assert off_status.stockfish_ready is True
    assert off_status.lc0_ready is False
    assert lc0_eng.quit_called is True

    sf_only = await orch.analyze(pos.fen)
    assert sf_only is not None
    assert sf_only.tier == AnalysisTier.STOCKFISH
    assert sf_only.strategic_move is None

    # Runtime Lc0 re-enable
    on_status = await orch.set_lc0_enabled(True)
    assert on_status.lc0_ready is True

    await orch.stop()
    overlay.close()

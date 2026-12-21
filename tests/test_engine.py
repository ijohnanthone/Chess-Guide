"""Unit tests for config loading and SuperEngineOrchestrator (Milestone 1)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chess
import chess.engine
import httpx
import pytest

from src.config import load_config
from src.engine import (
    SuperEngineOrchestrator,
    _stabilize_lines,
    get_elo_profile,
    select_elo_lines,
    validate_fen,
)
from src.models import (
    WDL,
    AnalysisResult,
    AnalysisTier,
    AppConfig,
    Lc0Config,
    MoveEvaluation,
    OpeningBookConfig,
    PonderingConfig,
    StockfishConfig,
    TablebaseConfig,
)


class _FakeAnalysisStream:
    """Sync context manager + async iterator matching python-chess AnalysisResult."""

    def __init__(
        self,
        infos: list[dict[str, Any]],
        *,
        delay_sec: float = 0.0,
        raise_on_step: Exception | None = None,
    ) -> None:
        self._infos = infos
        self._delay_sec = delay_sec
        self._raise_on_step = raise_on_step
        self._index = 0

    def __enter__(self) -> "_FakeAnalysisStream":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    def __aiter__(self) -> "_FakeAnalysisStream":
        return self

    async def __anext__(self) -> dict[str, Any]:
        if self._delay_sec > 0:
            await asyncio.sleep(self._delay_sec)
        if self._raise_on_step is not None and self._index == 0:
            exc = self._raise_on_step
            self._raise_on_step = None
            raise exc
        if self._index >= len(self._infos):
            raise StopAsyncIteration
        item = self._infos[self._index]
        self._index += 1
        return item


class FakeUCIEngine:
    """Mock async UCI engine compatible with SuperEngineOrchestrator."""

    def __init__(
        self,
        scripts: list[_FakeAnalysisStream],
        *,
        options: dict[str, Any] | None = None,
    ) -> None:
        self._scripts = list(scripts)
        self.options = (
            options
            if options is not None
            else {
                "Threads": object(),
                "Hash": object(),
                "UCI_ShowWDL": object(),
                "Backend": object(),
                "WeightsFile": object(),
                "MinibatchSize": object(),
            }
        )
        self.configured: dict[str, Any] = {}
        self.calls: list[tuple[str, chess.engine.Limit, int]] = []
        self.quit_called = False

    async def configure(self, options: dict[str, Any]) -> None:
        self.configured.update(options)

    async def analysis(
        self,
        board: chess.Board,
        limit: chess.engine.Limit,
        multipv: int = 1,
    ) -> _FakeAnalysisStream:
        self.calls.append((board.fen(), limit, multipv))
        if not self._scripts:
            return _FakeAnalysisStream([])
        return self._scripts.pop(0)

    async def quit(self) -> None:
        self.quit_called = True


@dataclass
class _FakeBookEntry:
    move: chess.Move
    weight: int


class _FakePolyglotReader:
    def __init__(self, entries: list[_FakeBookEntry]) -> None:
        self._entries = entries

    def find_all(self, board: chess.Board) -> list[_FakeBookEntry]:
        return list(self._entries)

    def close(self) -> None:
        return None


class _FakeSyzygyTablebase:
    def __init__(self, wdl_map: dict[str, int], dtz_map: dict[str, int]) -> None:
        self._wdl_map = wdl_map
        self._dtz_map = dtz_map

    def probe_wdl(self, board: chess.Board) -> int:
        return self._wdl_map.get(board.fen(), 0)

    def probe_dtz(self, board: chess.Board) -> int:
        return self._dtz_map.get(board.fen(), 0)

    def close(self) -> None:
        return None


def _make_config(
    *,
    use_tb_api: bool = False,
    use_cloud_eval: bool = False,
    use_chessdb: bool = False,
    lc0_enabled: bool = True,
    pondering_enabled: bool = False,
) -> AppConfig:
    return AppConfig(
        stockfish=StockfishConfig(
            binary_path="mock_sf",
            threads=4,
            hash_mb=512,
            multipv=3,
            max_depth=26,
            max_time_sec=6.0,
        ),
        lc0=Lc0Config(
            enabled=lc0_enabled,
            binary_path="mock_lc0",
            weights_path="mock_weights",
            backend="cuda-fp16",
            minibatch_size=16,
            max_nodes=15000,
            max_time_sec=6.0,
        ),
        tablebase=TablebaseConfig(
            local_syzygy_path="",
            use_lichess_api_fallback=use_tb_api,
            timeout_sec=2.0,
        ),
        opening_book=OpeningBookConfig(
            polyglot_path="",
            use_lichess_cloud_eval=use_cloud_eval,
            timeout_sec=2.0,
            use_chessdb=use_chessdb,
            chessdb_timeout_sec=0.8,
        ),
        pondering=PonderingConfig(
            enabled=pondering_enabled,
            ponder_threads=2,
            ponder_max_time_sec=1.0,
        ),
    )


def _sf_info(
    move_uci: str, cp: int, depth: int = 18, multipv: int = 1, wdl: tuple[int, int, int] | None = None
) -> dict[str, Any]:
    info: dict[str, Any] = {
        "pv": [chess.Move.from_uci(move_uci)],
        "score": chess.engine.PovScore(chess.engine.Cp(cp), chess.WHITE),
        "depth": depth,
        "multipv": multipv,
    }
    if wdl is not None:
        info["wdl"] = chess.engine.PovWdl(chess.engine.Wdl(*wdl), chess.WHITE)
    return info


def test_default_config_loads_hardware_defaults(tmp_path: Path) -> None:
    cfg = load_config(tmp_path / "missing.json")
    assert cfg.stockfish.threads == 4
    assert cfg.stockfish.hash_mb == 512
    assert cfg.stockfish.multipv == 3
    assert cfg.stockfish.max_depth == 26
    assert cfg.stockfish.max_time_sec == 6.0
    assert cfg.lc0.enabled is True
    assert cfg.lc0.backend == "cuda-fp16"
    assert cfg.lc0.minibatch_size == 16
    assert cfg.lc0.max_nodes == 15000
    assert cfg.lc0.max_time_sec == 6.0
    assert cfg.tablebase.local_syzygy_path == ""
    assert cfg.tablebase.use_lichess_api_fallback is True
    assert cfg.opening_book.polyglot_path == ""
    assert cfg.opening_book.use_lichess_cloud_eval is True
    assert cfg.show_premove is True
    assert cfg.board_rect.is_valid()


@pytest.mark.parametrize(
    "bad_fen",
    [
        "",
        "not a fen",
        "8/8/8/8/8/8/8/8 w - - 0 1",  # missing both kings
        "4k3/8/8/8/8/8/4K3/4K3 w - - 0 1",  # two white kings
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1 extra",
    ],
)
async def test_invalid_fen_rejected_before_engines(bad_fen: str) -> None:
    assert validate_fen(bad_fen) is None
    sf = FakeUCIEngine([_FakeAnalysisStream([_sf_info("e2e4", 30)])])
    lc0 = FakeUCIEngine([_FakeAnalysisStream([_sf_info("d2d4", 25)])])

    async def sf_factory(_path: str) -> FakeUCIEngine:
        return sf

    async def lc0_factory(_path: str) -> FakeUCIEngine:
        return lc0

    orch = SuperEngineOrchestrator(
        _make_config(),
        stockfish_factory=sf_factory,
        lc0_factory=lc0_factory,
    )
    await orch.start()
    result = await orch.analyze(bad_fen)
    assert result is None
    assert sf.calls == []
    assert lc0.calls == []
    await orch.stop()


async def test_tier1_local_syzygy_skips_engines() -> None:
    # 3-piece KR vs K endgame
    board = chess.Board("8/8/8/8/8/4k3/8/R3K3 w - - 0 1")
    winning_move = chess.Move.from_uci("a1a3")
    after_win = board.copy()
    after_win.push(winning_move)

    tb = _FakeSyzygyTablebase(
        wdl_map={after_win.fen(): -2},  # opponent loses -> win for side to move
        dtz_map={after_win.fen(): -15},
    )
    sf = FakeUCIEngine([])

    async def sf_factory(_path: str) -> FakeUCIEngine:
        return sf

    orch = SuperEngineOrchestrator(
        _make_config(use_tb_api=True),
        stockfish_factory=sf_factory,
        syzygy_tb=tb,
    )
    await orch.start()
    res = await orch.analyze(board.fen())
    assert res is not None
    assert res.tier == AnalysisTier.SYZYGY_LOCAL
    assert res.best_move == "a1a3"
    assert res.is_final is True
    assert res.lines[0].dtz == 15
    assert sf.calls == []
    await orch.stop()


async def test_tier1_lichess_tablebase_api_fallback() -> None:
    fen = "8/8/8/8/8/4k3/8/R3K3 w - - 0 1"

    def handler(request: httpx.Request) -> httpx.Response:
        assert "tablebase.lichess.ovh/standard" in str(request.url)
        return httpx.Response(
            200,
            json={
                "category": "win",
                "moves": [
                    {"uci": "a1a4", "category": "loss", "dtz": -21},
                    {"uci": "e1d1", "category": "loss", "dtz": -25},
                ],
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    sf = FakeUCIEngine([])

    async def sf_factory(_path: str) -> FakeUCIEngine:
        return sf

    orch = SuperEngineOrchestrator(
        _make_config(use_tb_api=True),
        stockfish_factory=sf_factory,
        http_client=client,
    )
    await orch.start()
    res = await orch.analyze(fen)
    assert res is not None
    assert res.tier == AnalysisTier.SYZYGY_API
    assert res.best_move == "a1a4"
    assert res.wdl == WDL(1000, 0, 0)
    assert sf.calls == []
    await orch.stop()
    await client.aclose()


async def test_tier2_local_polyglot_skips_engines() -> None:
    reader = _FakePolyglotReader(
        [
            _FakeBookEntry(chess.Move.from_uci("d2d4"), weight=50),
            _FakeBookEntry(chess.Move.from_uci("e2e4"), weight=120),
        ]
    )
    sf = FakeUCIEngine([])

    async def sf_factory(_path: str) -> FakeUCIEngine:
        return sf

    orch = SuperEngineOrchestrator(
        _make_config(use_cloud_eval=True),
        stockfish_factory=sf_factory,
        polyglot_reader=reader,
    )
    await orch.start()
    res = await orch.analyze(chess.STARTING_FEN)
    assert res is not None
    assert res.tier == AnalysisTier.POLYGLOT
    assert res.best_move == "e2e4"
    assert res.is_final is True
    assert sf.calls == []
    await orch.stop()


async def test_tier2_cloud_eval_and_404_fallback_to_stockfish() -> None:
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        if calls["count"] == 1:
            return httpx.Response(
                200,
                json={
                    "depth": 42,
                    "pvs": [
                        {"moves": "e2e4 e7e5 g1f3", "cp": 35},
                        {"moves": "d2d4 d7d5 c2c4", "cp": 30},
                    ],
                },
            )
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    sf = FakeUCIEngine(
        [_FakeAnalysisStream([_sf_info("c2c4", 22, depth=20, multipv=1)])]
    )

    async def sf_factory(_path: str) -> FakeUCIEngine:
        return sf

    orch = SuperEngineOrchestrator(
        _make_config(use_cloud_eval=True, lc0_enabled=False),
        stockfish_factory=sf_factory,
        http_client=client,
    )
    await orch.start()

    cloud_res = await orch.analyze(chess.STARTING_FEN)
    assert cloud_res is not None
    assert cloud_res.tier == AnalysisTier.CLOUD_EVAL
    assert cloud_res.best_move == "e2e4"
    assert cloud_res.depth == 42
    assert sf.calls == []

    # Second call gets 404 from cloud eval and falls through to Stockfish (+ threat probe)
    sf_res = await orch.analyze(chess.STARTING_FEN)
    assert sf_res is not None
    assert sf_res.tier == AnalysisTier.STOCKFISH
    assert sf_res.best_move == "c2c4"
    assert len(sf.calls) == 2

    await orch.stop()
    await client.aclose()


async def test_stockfish_auto_respawns_on_terminated_error() -> None:
    spawn_count = 0

    async def sf_factory(_path: str) -> FakeUCIEngine:
        nonlocal spawn_count
        spawn_count += 1
        if spawn_count == 1:
            return FakeUCIEngine(
                [
                    _FakeAnalysisStream(
                        [_sf_info("e2e4", 30)],
                        raise_on_step=chess.engine.EngineTerminatedError("boom"),
                    )
                ]
            )
        return FakeUCIEngine(
            [_FakeAnalysisStream([_sf_info("d2d4", 40, depth=22, multipv=1)])]
        )

    orch = SuperEngineOrchestrator(
        _make_config(lc0_enabled=False),
        stockfish_factory=sf_factory,
    )
    status = await orch.start()
    assert status.stockfish_ready is True
    assert status.lc0_ready is False

    res = await orch.analyze(chess.STARTING_FEN)
    assert spawn_count == 2
    assert res is not None
    assert res.best_move == "d2d4"
    assert res.tier == AnalysisTier.STOCKFISH
    await orch.stop()


async def test_dual_engine_sets_strategic_move_on_divergence_and_wdl() -> None:
    sf = FakeUCIEngine(
        [
            _FakeAnalysisStream(
                [
                    _sf_info("e2e4", 35, depth=18, multipv=1, wdl=(400, 500, 100)),
                    _sf_info("d2d4", 28, depth=18, multipv=2),
                ]
            ),
            _FakeAnalysisStream([]),  # threat probe after divergence analysis
            _FakeAnalysisStream(
                [_sf_info("e2e4", 35, depth=18, multipv=1, wdl=(400, 500, 100))]
            ),
            _FakeAnalysisStream([]),  # threat probe after agreement analysis
        ]
    )
    lc0 = FakeUCIEngine(
        [
            _FakeAnalysisStream(
                [_sf_info("g1f3", 20, depth=12, multipv=1, wdl=(450, 480, 70))]
            ),
            _FakeAnalysisStream(
                [_sf_info("e2e4", 33, depth=12, multipv=1, wdl=(460, 470, 70))]
            ),
        ]
    )

    async def sf_factory(_path: str) -> FakeUCIEngine:
        return sf

    async def lc0_factory(_path: str) -> FakeUCIEngine:
        return lc0

    updates: list[AnalysisResult] = []
    orch = SuperEngineOrchestrator(
        _make_config(lc0_enabled=True),
        stockfish_factory=sf_factory,
        lc0_factory=lc0_factory,
    )
    status = await orch.start()
    assert status.stockfish_ready is True
    assert status.lc0_ready is True
    assert lc0.configured["Backend"] == "cuda-fp16"
    assert lc0.configured["MinibatchSize"] == 16
    assert sf.configured["Threads"] == 4
    assert sf.configured["Hash"] == 512

    # Divergence case: SF prefers e2e4, Lc0 prefers g1f3
    res_div = await orch.analyze(chess.STARTING_FEN, on_update=updates.append)
    assert res_div is not None
    assert res_div.tier == AnalysisTier.DUAL_ENGINE
    assert res_div.best_move == "e2e4"
    assert res_div.strategic_move == "g1f3"
    assert res_div.wdl == WDL(450, 480, 70)
    assert res_div.wdl.win_pct == pytest.approx(45.0)
    assert res_div.is_final is True
    assert len(updates) >= 2

    # Agreement case: both prefer e2e4 -> strategic_move is None
    res_agree = await orch.analyze(chess.STARTING_FEN)
    assert res_agree is not None
    assert res_agree.tier == AnalysisTier.DUAL_ENGINE
    assert res_agree.best_move == "e2e4"
    assert res_agree.strategic_move is None

    await orch.stop()


async def test_graceful_degradation_when_lc0_binary_missing() -> None:
    cfg = AppConfig(
        stockfish=StockfishConfig(binary_path="assets/stockfish/nonexistent.exe"),
        lc0=Lc0Config(
            enabled=True,
            binary_path="assets/lc0/nonexistent_lc0.exe",
            weights_path="assets/lc0/nonexistent_weights.pb.gz",
        ),
    )
    orch = SuperEngineOrchestrator(cfg)
    status = await orch.start()
    assert status.stockfish_ready is False
    assert status.lc0_ready is False
    assert "not found" in status.lc0_reason.lower()
    assert "not found" in status.last_error.lower()
    await orch.stop()


async def test_new_fen_cancels_previous_analysis() -> None:
    sf = FakeUCIEngine(
        [
            _FakeAnalysisStream(
                [_sf_info("e2e4", 10, depth=10)],
                delay_sec=0.3,
            ),
            _FakeAnalysisStream(
                [_sf_info("c7c5", -20, depth=16)],
                delay_sec=0.0,
            ),
        ]
    )

    async def sf_factory(_path: str) -> FakeUCIEngine:
        return sf

    orch = SuperEngineOrchestrator(
        _make_config(lc0_enabled=False),
        stockfish_factory=sf_factory,
    )
    await orch.start()

    second_board = chess.Board()
    second_board.push_uci("e2e4")

    t1 = asyncio.create_task(orch.analyze(chess.STARTING_FEN))
    await asyncio.sleep(0.05)
    t2 = asyncio.create_task(orch.analyze(second_board.fen()))

    r1, r2 = await asyncio.gather(t1, t2)
    assert r1 is None
    assert r2 is not None
    assert r2.best_move == "c7c5"
    await orch.stop()


async def test_cloud_eval_skipped_past_move_12() -> None:
    http_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        return httpx.Response(200, json={"depth": 40, "pvs": [{"moves": "e2e4", "cp": 10}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    sf = FakeUCIEngine([_FakeAnalysisStream([_sf_info("e2e4", 25, depth=18, multipv=1)])])

    async def sf_factory(_path: str) -> FakeUCIEngine:
        return sf

    orch = SuperEngineOrchestrator(
        _make_config(use_cloud_eval=True, lc0_enabled=False),
        stockfish_factory=sf_factory,
        http_client=client,
    )
    await orch.start()

    # Move 15 middlegame position (fullmove_number = 15 > 12) -> must skip Cloud Eval!
    midgame_fen = "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 15"
    res = await orch.analyze(midgame_fen)
    assert http_calls == 0
    assert res is not None
    assert res.tier == AnalysisTier.STOCKFISH
    assert len(sf.calls) == 2

    await orch.stop()
    await client.aclose()


async def test_stockfish_configures_uci_show_wdl_without_lc0() -> None:
    sf = FakeUCIEngine(
        [_FakeAnalysisStream([_sf_info("e2e4", 35, depth=18, multipv=1, wdl=(410, 510, 80))])]
    )

    async def sf_factory(_path: str) -> FakeUCIEngine:
        return sf

    orch = SuperEngineOrchestrator(
        _make_config(lc0_enabled=False),
        stockfish_factory=sf_factory,
    )
    await orch.start()
    assert sf.configured.get("UCI_ShowWDL") is True

    res = await orch.analyze(chess.STARTING_FEN)
    assert res is not None
    assert res.wdl == WDL(410, 510, 80)
    await orch.stop()


async def test_chessdb_parsing_and_unknown_fallback() -> None:
    state = {"mode": "ok"}

    def handler(request: httpx.Request) -> httpx.Response:
        assert "chessdb.cn/cdb.php" in str(request.url)
        if state["mode"] == "ok":
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "moves": [
                        {"uci": "e2e4", "score": 32},
                        {"uci": "d2d4", "score": 25},
                    ],
                },
            )
        if state["mode"] == "unknown":
            return httpx.Response(200, json={"status": "unknown"})
        raise httpx.ReadTimeout("timeout")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    sf = FakeUCIEngine(
        [
            _FakeAnalysisStream([_sf_info("c2c4", 20, depth=16)]),  # unknown fallback
            _FakeAnalysisStream([]),                                 # threat probe
            _FakeAnalysisStream([_sf_info("d2d4", 18, depth=16)]),  # timeout fallback
            _FakeAnalysisStream([]),                                 # threat probe
        ]
    )

    async def sf_factory(_path: str) -> FakeUCIEngine:
        return sf

    orch = SuperEngineOrchestrator(
        _make_config(use_chessdb=True, use_cloud_eval=False, lc0_enabled=False),
        stockfish_factory=sf_factory,
        http_client=client,
    )
    await orch.start()

    ok_res = await orch.analyze(chess.STARTING_FEN)
    assert ok_res is not None
    assert ok_res.tier == AnalysisTier.CHESSDB
    assert ok_res.best_move == "e2e4"
    assert sf.calls == []

    state["mode"] = "unknown"
    unk_res = await orch.analyze(chess.STARTING_FEN)
    assert unk_res is not None
    assert unk_res.tier == AnalysisTier.STOCKFISH
    assert unk_res.best_move == "c2c4"

    state["mode"] = "timeout"
    to_res = await orch.analyze(chess.STARTING_FEN)
    assert to_res is not None
    assert to_res.tier == AnalysisTier.STOCKFISH

    await orch.stop()
    await client.aclose()


async def test_threat_probe_skips_when_in_check() -> None:
    # White king on e1 is in check from Black rook on e8.
    check_fen = "4r2k/8/8/8/8/8/8/4K3 w - - 0 1"
    sf = FakeUCIEngine([_FakeAnalysisStream([_sf_info("e1f1", -500, depth=14)])])

    async def sf_factory(_path: str) -> FakeUCIEngine:
        return sf

    orch = SuperEngineOrchestrator(
        _make_config(lc0_enabled=False),
        stockfish_factory=sf_factory,
    )
    await orch.start()
    res = await orch.analyze(check_fen)
    assert res is not None
    assert res.threat is None
    # Only the main Stockfish search ran; NO flipped-turn threat probe was sent.
    assert len(sf.calls) == 1
    await orch.stop()


async def test_pondering_starts_on_opp_turn_and_cancels_on_new_fen() -> None:
    # Black to move while user plays White -> should start background ponder.
    opp_board = chess.Board()
    opp_board.push_uci("e2e4")

    sf = FakeUCIEngine(
        [
            _FakeAnalysisStream([_sf_info("e7e5", -20, depth=14)]),  # main opp-turn search
            _FakeAnalysisStream([]),                                  # threat probe
            _FakeAnalysisStream([_sf_info("g1f3", 30, depth=16)], delay_sec=0.25),  # ponder
            _FakeAnalysisStream([_sf_info("g1f3", 35, depth=18)]),   # next real search
        ]
    )

    async def sf_factory(_path: str) -> FakeUCIEngine:
        return sf

    orch = SuperEngineOrchestrator(
        _make_config(lc0_enabled=False, pondering_enabled=True),
        stockfish_factory=sf_factory,
    )
    await orch.start()

    res = await orch.analyze(opp_board.fen(), player_orientation="white")
    assert res is not None
    await asyncio.sleep(0.03)
    assert orch.is_pondering is True
    assert sf.configured["Threads"] == 2

    # Next position arrives -> cancels ponder and restores normal threads.
    next_board = opp_board.copy()
    next_board.push_uci("e7e5")
    res2 = await orch.analyze(next_board.fen(), player_orientation="white")
    assert res2 is not None
    assert orch.is_pondering is False
    assert sf.configured["Threads"] == 4
    await orch.stop()


async def test_default_popen_uci_passes_create_no_window_on_windows() -> None:
    import subprocess
    from unittest.mock import patch

    from src.engine import _default_popen_uci

    captured: dict[str, Any] = {}

    async def fake_popen(binary_path: str, **kwargs: Any) -> tuple[object, object]:
        captured["binary_path"] = binary_path
        captured["kwargs"] = kwargs
        return (object(), "fake_engine")

    with (
        patch("src.engine.sys.platform", "win32"),
        patch("src.engine.chess.engine.popen_uci", fake_popen),
    ):
        eng = await _default_popen_uci("assets/stockfish/stockfish.exe")

    assert eng == "fake_engine"
    assert captured["binary_path"] == "assets/stockfish/stockfish.exe"
    expected_flag = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    assert captured["kwargs"].get("creationflags") == expected_flag


async def test_elo_mode_skips_external_tiers_and_respects_uci_elo_bounds() -> None:
    @dataclass
    class _SpinOption:
        min: int
        max: int

    http_calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        return httpx.Response(200, json={"depth": 40, "pvs": [{"moves": "e2e4", "cp": 35}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    sf_options = {
        "Threads": object(),
        "Hash": object(),
        "UCI_ShowWDL": object(),
        "UCI_LimitStrength": object(),
        "UCI_Elo": _SpinOption(min=1320, max=3190),
    }
    sf = FakeUCIEngine(
        [
            # 500 Elo search (no threat probe when show_threat=False)
            _FakeAnalysisStream(
                [
                    _sf_info("e2e4", 40, depth=2, multipv=1),
                    _sf_info("d2d4", 20, depth=2, multipv=2),
                    _sf_info("h2h3", -140, depth=2, multipv=3),
                    _sf_info("a2a3", -180, depth=2, multipv=4),
                ]
            ),
            # 1500 Elo search
            _FakeAnalysisStream(
                [
                    _sf_info("e2e4", 35, depth=10, multipv=1),
                    _sf_info("d2d4", 25, depth=10, multipv=2),
                ]
            ),
            # Max mode midgame search (dual engine with Lc0)
            _FakeAnalysisStream([_sf_info("e2e4", 35, depth=20, multipv=1)]),
        ],
        options=sf_options,
    )
    lc0 = FakeUCIEngine([_FakeAnalysisStream([_sf_info("c2c4", 30, depth=12, multipv=1)])])

    async def sf_factory(_path: str) -> FakeUCIEngine:
        return sf

    async def lc0_factory(_path: str) -> FakeUCIEngine:
        return lc0

    cfg = AppConfig(
        stockfish=StockfishConfig(binary_path="mock_sf", multipv=3, target_elo=500),
        lc0=Lc0Config(enabled=True, binary_path="mock_lc0", weights_path="mock_w"),
        tablebase=TablebaseConfig(use_lichess_api_fallback=True),
        opening_book=OpeningBookConfig(use_lichess_cloud_eval=True, use_chessdb=True),
        show_threat=False,
    )
    orch = SuperEngineOrchestrator(
        cfg,
        stockfish_factory=sf_factory,
        lc0_factory=lc0_factory,
        http_client=client,
    )
    await orch.start()

    # For 500 Elo: MUST NOT send UCI_Elo < 1320 and UCI_LimitStrength is False.
    assert sf.configured.get("UCI_LimitStrength") is False
    assert "UCI_Elo" not in sf.configured

    res_500 = await orch.analyze(chess.STARTING_FEN)
    assert res_500 is not None
    assert res_500.target_elo == 500
    assert res_500.tier == AnalysisTier.STOCKFISH
    assert http_calls == 0
    assert lc0.calls == []
    assert len(sf.calls) == 1  # threat probe skipped when show_threat=False

    # Switch to 1500 Elo -> enables UCI_LimitStrength=True & UCI_Elo=1500.
    await orch.set_target_elo(1500)
    assert sf.configured["UCI_LimitStrength"] is True
    assert sf.configured["UCI_Elo"] == 1500
    res_1500 = await orch.analyze(chess.STARTING_FEN)
    assert res_1500 is not None
    assert res_1500.target_elo == 1500

    # Switch back to Max (None) -> disables UCI_LimitStrength and re-enables Tier 2 cloud eval.
    await orch.set_target_elo(None)
    assert sf.configured["UCI_LimitStrength"] is False
    res_max = await orch.analyze(chess.STARTING_FEN)
    assert res_max is not None
    assert res_max.target_elo is None
    assert res_max.tier == AnalysisTier.CLOUD_EVAL
    assert http_calls >= 1

    # Also verify dual-engine (SF + Lc0) runs on positions past cloud-eval cutoff.
    mid_fen = "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 15"
    res_dual = await orch.analyze(mid_fen)
    assert res_dual is not None
    assert res_dual.tier == AnalysisTier.DUAL_ENGINE
    assert len(lc0.calls) == 1

    await orch.stop()
    await client.aclose()


def test_select_elo_lines_is_deterministic_and_non_op() -> None:
    board = chess.Board()
    lines = [
        MoveEvaluation("e2e4", 40, None, 4, ("e2e4",), multipv=1),
        MoveEvaluation("d2d4", 20, None, 4, ("d2d4",), multipv=2),
        MoveEvaluation("g1f3", 0, None, 4, ("g1f3",), multipv=3),
        MoveEvaluation("b2b3", -140, None, 4, ("b2b3",), multipv=4),
        MoveEvaluation("h2h3", -190, None, 4, ("h2h3",), multipv=5),
    ]
    prof_500 = get_elo_profile(500)
    assert prof_500 is not None
    prof_2500 = get_elo_profile(2500)
    assert prof_2500 is not None and prof_2500.uci_elo == 2500 and prof_2500.depth == 18
    pick_a = select_elo_lines(board, lines, prof_500, max_display_lines=3)
    pick_b = select_elo_lines(board, lines, prof_500, max_display_lines=3)
    assert pick_a == pick_b
    assert pick_a[0].multipv == 1
    assert len(pick_a) <= 3


async def test_lru_cache_hits_and_invalidates_on_elo_change() -> None:
    sf = FakeUCIEngine(
        [
            _FakeAnalysisStream([_sf_info("e2e4", 35, depth=18)]),
            _FakeAnalysisStream([_sf_info("d2d4", 20, depth=4)]),
        ]
    )

    async def sf_factory(_path: str) -> FakeUCIEngine:
        return sf

    cfg = _make_config(lc0_enabled=False)
    cfg = AppConfig(
        stockfish=cfg.stockfish,
        lc0=cfg.lc0,
        tablebase=cfg.tablebase,
        opening_book=cfg.opening_book,
        pondering=cfg.pondering,
        show_threat=False,
    )
    orch = SuperEngineOrchestrator(cfg, stockfish_factory=sf_factory, cache_size=16)
    await orch.start()

    r1 = await orch.analyze(chess.STARTING_FEN)
    r2 = await orch.analyze(chess.STARTING_FEN)
    assert r1 is not None and r2 is not None
    assert r1.best_move == r2.best_move == "e2e4"
    assert len(sf.calls) == 1  # second call served directly from LRU cache

    await orch.set_target_elo(800)  # invalidates cache
    r3 = await orch.analyze(chess.STARTING_FEN)
    assert r3 is not None
    assert r3.best_move == "d2d4"
    assert len(sf.calls) == 2

    await orch.stop()


def test_stabilize_lines_hysteresis_prevents_small_flip_and_switches_on_gain_or_confirm() -> None:
    l_a = [
        MoveEvaluation("e2e4", 30, None, 14, ("e2e4",), multipv=1),
        MoveEvaluation("d2d4", 22, None, 14, ("d2d4",), multipv=2),
    ]
    lines, locked, lcp, chall, streak = _stabilize_lines(
        l_a, [], None, None, None, 0, is_final=False
    )
    assert lines[0].move_uci == "e2e4" and locked == "e2e4" and streak == 0

    # Small +8 cp flip (< 15 cp) on MultiPV=2 reorders locked move back to #1.
    l_small = [
        MoveEvaluation("d2d4", 32, None, 15, ("d2d4",), multipv=1),
        MoveEvaluation("e2e4", 24, None, 15, ("e2e4",), multipv=2),
    ]
    lines, locked, lcp, chall, streak = _stabilize_lines(
        l_small, lines, locked, lcp, chall, streak, is_final=False
    )
    assert lines[0].move_uci == "e2e4" and locked == "e2e4"
    assert chall == "d2d4" and streak == 1

    # Second consecutive depth confirming d2d4 switches cleanly.
    lines, locked, lcp, chall, streak = _stabilize_lines(
        l_small, lines, locked, lcp, chall, streak, is_final=False
    )
    assert lines[0].move_uci == "d2d4" and locked == "d2d4" and streak == 0

    # Large >= 15 cp gain switches immediately on the first depth.
    l_big = [
        MoveEvaluation("c2c4", 55, None, 16, ("c2c4",), multipv=1),
        MoveEvaluation("d2d4", 30, None, 16, ("d2d4",), multipv=2),
    ]
    lines, locked, lcp, chall, streak = _stabilize_lines(
        l_big, lines, locked, lcp, chall, streak, is_final=False
    )
    assert lines[0].move_uci == "c2c4" and locked == "c2c4"

    # MultiPV=1 single-depth small flip holds prev_published.
    mpv1_init = [MoveEvaluation("e2e4", 30, None, 14, ("e2e4",), multipv=1)]
    p, lk, lcp, ch, st = _stabilize_lines(
        mpv1_init, [], None, None, None, 0, is_final=False
    )
    mpv1_blip = [MoveEvaluation("d2d4", 36, None, 15, ("d2d4",), multipv=1)]
    p2, lk2, _lcp2, ch2, st2 = _stabilize_lines(
        mpv1_blip, p, lk, lcp, ch, st, is_final=False
    )
    assert p2[0].move_uci == "e2e4" and lk2 == "e2e4"
    assert ch2 == "d2d4" and st2 == 1


async def test_engine_filters_bounds_and_holds_shallow_depths() -> None:
    bound_info = dict(_sf_info("h2h3", 10, depth=14, multipv=1), upperbound=True)
    sf = FakeUCIEngine(
        [
            _FakeAnalysisStream(
                [
                    _sf_info("a2a3", 5, depth=4, multipv=1),   # shallow (< 12) held
                    _sf_info("b2b3", 8, depth=10, multipv=1),  # shallow (< 12) held
                    bound_info,                                # upperbound filtered
                    _sf_info("e2e4", 35, depth=14, multipv=1), # exact d14 emitted
                ]
            ),
            _FakeAnalysisStream([]),  # threat probe
        ]
    )

    async def sf_factory(_path: str) -> FakeUCIEngine:
        return sf

    cfg = _make_config(lc0_enabled=False)
    cfg = AppConfig(
        stockfish=StockfishConfig(binary_path="mock_sf", multipv=1, max_depth=20, max_time_sec=1.0),
        lc0=cfg.lc0,
        tablebase=cfg.tablebase,
        opening_book=cfg.opening_book,
        pondering=cfg.pondering,
        show_threat=True,
    )
    updates: list[AnalysisResult] = []
    orch = SuperEngineOrchestrator(cfg, stockfish_factory=sf_factory)
    await orch.start()
    res = await orch.analyze(chess.STARTING_FEN, on_update=updates.append)
    await orch.stop()

    assert res is not None and res.best_move == "e2e4"
    assert all(u.depth >= 12 for u in updates)
    assert all(u.best_move == "e2e4" for u in updates)


async def test_chessdb_skipped_past_move_12() -> None:
    http_calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        return httpx.Response(
            200,
            json={"status": "ok", "moves": [{"uci": "e2e4", "score": 30}]},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    sf = FakeUCIEngine([_FakeAnalysisStream([_sf_info("d2d4", 25, depth=16)])])

    async def sf_factory(_path: str) -> FakeUCIEngine:
        return sf

    cfg = _make_config(use_chessdb=True, use_cloud_eval=True, lc0_enabled=False)
    cfg = AppConfig(
        stockfish=cfg.stockfish,
        lc0=cfg.lc0,
        tablebase=cfg.tablebase,
        opening_book=cfg.opening_book,
        pondering=cfg.pondering,
        show_threat=False,
    )
    orch = SuperEngineOrchestrator(cfg, stockfish_factory=sf_factory, http_client=client)
    await orch.start()

    midgame_fen = "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 15"
    res = await orch.analyze(midgame_fen)
    await orch.stop()
    await client.aclose()

    assert http_calls == 0
    assert res is not None and res.tier == AnalysisTier.STOCKFISH


async def test_elo_mode_emits_single_clean_result_without_intermediate_flicker() -> None:
    sf = FakeUCIEngine(
        [
            _FakeAnalysisStream(
                [
                    _sf_info("e2e4", 40, depth=4, multipv=1),
                    _sf_info("d2d4", 20, depth=4, multipv=2),
                    _sf_info("g1f3", 0, depth=4, multipv=3),
                    _sf_info("b2b3", -120, depth=4, multipv=4),
                ]
            )
        ]
    )

    async def sf_factory(_path: str) -> FakeUCIEngine:
        return sf

    cfg = AppConfig(
        stockfish=StockfishConfig(binary_path="mock_sf", multipv=3, target_elo=800),
        lc0=Lc0Config(enabled=False),
        tablebase=TablebaseConfig(use_lichess_api_fallback=False),
        opening_book=OpeningBookConfig(use_lichess_cloud_eval=False, use_chessdb=False),
        show_threat=False,
    )
    updates: list[AnalysisResult] = []
    orch = SuperEngineOrchestrator(cfg, stockfish_factory=sf_factory)
    await orch.start()
    res = await orch.analyze(chess.STARTING_FEN, on_update=updates.append)
    await orch.stop()

    assert res is not None and res.target_elo == 800
    assert len(updates) == 1
    assert updates[0].is_final is True

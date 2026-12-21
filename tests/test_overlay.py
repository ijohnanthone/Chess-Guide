"""Unit tests for DPI mapping, overlay geometry, formatting, and capture exclusion."""

from __future__ import annotations

import os

import chess
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from src.models import (
    WDL,
    AnalysisResult,
    AnalysisTier,
    BoardRect,
    MoveEvaluation,
    logical_to_physical_rect,
    physical_to_logical_rect,
)
from src.overlay import (
    WDA_EXCLUDEFROMCAPTURE,
    BoardOverlay,
    apply_capture_exclusion,
    compute_premove_suggestion,
    eval_for_player,
    format_eval_text,
    format_san_line,
    format_wdl_text,
    is_player_turn,
    square_to_center,
    uci_to_arrow_coords,
    wdl_for_player,
)


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app  # type: ignore[return-value]


@pytest.mark.parametrize("dpr", [1.0, 1.25, 1.5])
def test_dpi_roundtrip_primary_and_multimonitor(dpr: float) -> None:
    phys = logical_to_physical_rect(
        left=120,
        top=80,
        width=480,
        height=480,
        dpr=dpr,
        screen_logical_origin=(0, 0),
    )
    assert phys.dpi_scale == pytest.approx(dpr)
    assert phys.width == round(480 * dpr)
    assert phys.height == round(480 * dpr)

    lx, ly, lw, lh = physical_to_logical_rect(
        phys, dpr, screen_logical_origin=(0, 0)
    )
    assert (lx, ly, lw, lh) == (120, 80, 480, 480)

    # Multi-monitor offset origin (secondary monitor starting at logical x=1920)
    phys2 = logical_to_physical_rect(
        left=2020,
        top=100,
        width=500,
        height=500,
        dpr=dpr,
        screen_logical_origin=(1920, 0),
        screen_physical_origin=(2400, 0),
    )
    assert phys2.left == 2400 + round(100 * dpr)
    lx2, ly2, lw2, lh2 = physical_to_logical_rect(
        phys2,
        dpr,
        screen_logical_origin=(1920, 0),
        screen_physical_origin=(2400, 0),
    )
    assert (lx2, ly2, lw2, lh2) == (2020, 100, 500, 500)


def test_square_and_arrow_coordinates_both_orientations() -> None:
    # White orientation: a8 top-left, h1 bottom-right
    assert square_to_center("a8", 800, 800, "white") == pytest.approx((50, 50))
    assert square_to_center("h1", 800, 800, "white") == pytest.approx((750, 750))
    # Black orientation: h1 top-left, a8 bottom-right
    assert square_to_center("h1", 800, 800, "black") == pytest.approx((50, 50))
    assert square_to_center("a8", 800, 800, "black") == pytest.approx((750, 750))

    x1, y1, x2, y2 = uci_to_arrow_coords("e2e4", 800, 800, "white")
    assert x1 == pytest.approx(x2)
    assert y2 < y1  # White moves upward on screen


def test_formatting_helpers() -> None:
    ev_cp = MoveEvaluation("e2e4", 35, None, 20, ("e2e4", "e7e5"), multipv=1)
    assert format_eval_text(ev_cp) == "+0.35"

    ev_mate = MoveEvaluation("h5f7", None, 1, 12, ("h5f7",), multipv=1)
    assert format_eval_text(ev_mate) == "M1"

    san = format_san_line(chess.STARTING_FEN, ("e2e4", "e7e5", "g1f3"), max_plies=3)
    assert san == "e4 e5 Nf3"

    assert format_wdl_text(WDL(450, 480, 70)) == "W 45% · D 48% · L 7%"
    assert format_wdl_text(None) == ""


def test_player_perspective_eval_and_wdl() -> None:
    # White to move, White is +1.20 (from side-to-move POV)
    white_turn_fen = chess.STARTING_FEN
    ev = MoveEvaluation("e2e4", 120, None, 20, ("e2e4",), multipv=1)
    wdl = WDL(600, 300, 100)

    assert is_player_turn(white_turn_fen, "white") is True
    assert eval_for_player(white_turn_fen, ev, "white") == (120, None)
    assert wdl_for_player(white_turn_fen, wdl, "white") == WDL(600, 300, 100)

    assert is_player_turn(white_turn_fen, "black") is False
    assert eval_for_player(white_turn_fen, ev, "black") == (-120, None)
    assert wdl_for_player(white_turn_fen, wdl, "black") == WDL(100, 300, 600)

    # Black to move, Black is +M3 (side-to-move POV)
    black_turn_board = chess.Board()
    black_turn_board.push_uci("e2e4")
    ev_mate = MoveEvaluation("e7e5", None, 3, 20, ("e7e5",), multipv=1)
    assert is_player_turn(black_turn_board.fen(), "black") is True
    assert eval_for_player(black_turn_board.fen(), ev_mate, "black") == (None, 3)
    assert eval_for_player(black_turn_board.fen(), ev_mate, "white") == (None, -3)


def test_apply_capture_exclusion_windows_and_linux_fallback() -> None:
    seen: list[tuple[int, int]] = []

    def ok_setter(hwnd: int, flag: int) -> int:
        seen.append((hwnd, flag))
        return 1

    assert apply_capture_exclusion(12345, platform="win32", setter_fn=ok_setter) is True
    assert seen == [(12345, WDA_EXCLUDEFROMCAPTURE)]

    # Windows returning 0 -> failure -> False
    assert (
        apply_capture_exclusion(12345, platform="win32", setter_fn=lambda _h, _f: 0)
        is False
    )
    # Non-Windows platform -> False
    assert apply_capture_exclusion(12345, platform="linux") is False


def test_overlay_triggers_suppression_fallback_only_when_not_excluded(
    qapp: QApplication,
) -> None:
    suppressions: list[float] = []
    overlay = BoardOverlay(
        board_rect=BoardRect(0, 0, 400, 400),
        on_before_repaint=suppressions.append,
        suppress_duration_ms=120.0,
    )
    result = AnalysisResult(
        fen=chess.STARTING_FEN,
        tier=AnalysisTier.DUAL_ENGINE,
        lines=[MoveEvaluation("e2e4", 30, None, 18, ("e2e4",), multipv=1)],
        best_move="e2e4",
        strategic_move="d2d4",
        wdl=WDL(400, 500, 100),
        depth=18,
    )

    # Not excluded -> triggers suppression fallback.
    overlay.capture_excluded = False
    overlay.set_analysis(result)
    assert suppressions == [120.0]

    # Excluded via WDA_EXCLUDEFROMCAPTURE -> no suppression needed.
    suppressions.clear()
    overlay.capture_excluded = True
    overlay.set_analysis(result)
    assert suppressions == []
    overlay.close()


def test_compute_premove_suggestion_cases() -> None:
    # 1. YOUR TURN -> returns None
    white_res = AnalysisResult(
        fen=chess.STARTING_FEN,
        tier=AnalysisTier.STOCKFISH,
        lines=[MoveEvaluation("e2e4", 30, None, 18, ("e2e4", "e7e5"), multipv=1)],
        best_move="e2e4",
    )
    assert compute_premove_suggestion(white_res, "white") is None

    # 2. OPP TURN with PV length < 2 -> returns None
    b = chess.Board()
    b.push_uci("e2e4")
    short_pv_res = AnalysisResult(
        fen=b.fen(),
        tier=AnalysisTier.STOCKFISH,
        lines=[MoveEvaluation("e7e5", -30, None, 18, ("e7e5",), multipv=1)],
        best_move="e7e5",
    )
    assert compute_premove_suggestion(short_pv_res, "white") is None

    # 3. OPP TURN conditional (MultiPV lines differ, not a recapture)
    cond_res = AnalysisResult(
        fen=b.fen(),
        tier=AnalysisTier.STOCKFISH,
        lines=[
            MoveEvaluation("e7e5", -30, None, 18, ("e7e5", "g1f3"), multipv=1),
            MoveEvaluation("c7c5", -35, None, 18, ("c7c5", "d2d4"), multipv=2),
        ],
        best_move="e7e5",
    )
    cond = compute_premove_suggestion(cond_res, "white")
    assert cond is not None
    assert cond.opp_move_uci == "e7e5"
    assert cond.premove_uci == "g1f3"
    assert cond.opp_move_san == "e5"
    assert cond.premove_san == "Nf3"
    assert cond.is_safe is False

    # 4. OPP TURN safe via consensus (>= 2 MultiPV lines share same pv[1])
    consensus_res = AnalysisResult(
        fen=b.fen(),
        tier=AnalysisTier.STOCKFISH,
        lines=[
            MoveEvaluation("e7e5", -30, None, 18, ("e7e5", "g1f3"), multipv=1),
            MoveEvaluation("c7c5", -35, None, 18, ("c7c5", "g1f3"), multipv=2),
        ],
        best_move="e7e5",
    )
    safe_cons = compute_premove_suggestion(consensus_res, "white")
    assert safe_cons is not None
    assert safe_cons.premove_uci == "g1f3"
    assert safe_cons.is_safe is True

    # 5. OPP TURN safe via direct recapture (opp_uci[2:4] == pre_uci[2:4])
    recap_board = chess.Board("rnbqkbnr/ppp2ppp/4p3/3p4/4P3/2N5/PPPP1PPP/R1BQKBNR b KQkq - 0 3")
    recap_res = AnalysisResult(
        fen=recap_board.fen(),
        tier=AnalysisTier.STOCKFISH,
        lines=[
            MoveEvaluation("d5e4", -10, None, 18, ("d5e4", "c3e4"), multipv=1),
        ],
        best_move="d5e4",
    )
    safe_recap = compute_premove_suggestion(recap_res, "white")
    assert safe_recap is not None
    assert safe_recap.opp_move_uci == "d5e4"
    assert safe_recap.premove_uci == "c3e4"
    assert safe_recap.is_safe is True


def test_overlay_set_show_premove_toggles(qapp: QApplication) -> None:
    overlay = BoardOverlay(
        board_rect=BoardRect(0, 0, 400, 400),
        orientation="white",
        show_premove=True,
    )
    assert overlay.show_premove is True
    overlay.set_show_premove(False)
    assert overlay.show_premove is False
    overlay.set_show_premove(True)
    assert overlay.show_premove is True
    overlay.close()


def test_overlay_set_show_threat_and_pv_line_toggles(qapp: QApplication) -> None:
    overlay = BoardOverlay(
        board_rect=BoardRect(0, 0, 400, 400),
        orientation="white",
        show_threat=True,
        show_pv_line=False,
    )
    assert overlay.show_threat is True
    assert overlay.show_pv_line is False
    overlay.set_show_threat(False)
    overlay.set_show_pv_line(True)
    assert overlay.show_threat is False
    assert overlay.show_pv_line is True
    overlay.close()


def test_overlay_elo_badge_and_repaint_deduplication(qapp: QApplication) -> None:
    from src.overlay import _tier_badge

    assert _tier_badge(AnalysisTier.STOCKFISH, 4, target_elo=800) == "800 ELO d4"
    assert _tier_badge(AnalysisTier.STOCKFISH, 18, target_elo=None) == "SF19 d18"

    overlay = BoardOverlay(board_rect=BoardRect(0, 0, 400, 400), orientation="white")
    repaints = 0
    orig_request = overlay._request_repaint

    def count_repaint() -> None:
        nonlocal repaints
        repaints += 1
        orig_request()

    overlay._request_repaint = count_repaint  # type: ignore[method-assign]
    r1 = AnalysisResult(
        fen=chess.STARTING_FEN,
        tier=AnalysisTier.STOCKFISH,
        lines=[MoveEvaluation("e2e4", 30, None, 4, ("e2e4",), multipv=1)],
        best_move="e2e4",
        depth=4,
        target_elo=800,
    )
    r2_same = AnalysisResult(
        fen=chess.STARTING_FEN,
        tier=AnalysisTier.STOCKFISH,
        lines=[MoveEvaluation("e2e4", 30, None, 4, ("e2e4",), multipv=1)],
        best_move="e2e4",
        depth=4,
        target_elo=800,
        timestamp_ms=999.0,
    )
    overlay.set_analysis(r1)
    overlay.set_analysis(r2_same)
    assert repaints == 1
    assert any("800 ELO d4" in text for text, _c in overlay._cached_hud_lines)
    overlay.close()

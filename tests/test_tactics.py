"""Unit tests for fast tactical explainer and safe threat-board builder."""

from __future__ import annotations

import chess

from src.models import ThreatInfo
from src.tactics import build_threat_board, explain_tactics, is_threat_meaningful


def test_build_threat_board_skips_when_in_check() -> None:
    # White king on e1 is in check from Black rook on e8.
    board = chess.Board("4r2k/8/8/8/8/8/8/4K3 w - - 0 1")
    assert board.is_check() is True
    assert build_threat_board(board) is None


def test_build_threat_board_flips_turn_and_clears_ep_square() -> None:
    board = chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2")
    tb = build_threat_board(board)
    assert tb is not None
    assert tb.turn == chess.BLACK
    assert tb.ep_square is None
    assert tb.is_valid()


def test_explain_tactics_detects_fork() -> None:
    # White knight jumps d5 -> c7 forking Black king on e8 and rook on a8.
    board = chess.Board("r3k3/8/8/3N4/8/8/8/4K3 w - - 0 1")
    tags = explain_tactics(board, "d5c7")
    assert "Fork" in tags
    assert "Check" in tags


def test_explain_tactics_detects_pin() -> None:
    # White rook moves a1 -> e1 pinning Black knight e5 to Black king e8.
    board = chess.Board("4k3/8/8/4n3/8/8/8/R5K1 w - - 0 1")
    tags = explain_tactics(board, "a1e1")
    assert "Pin/Skewer" in tags


def test_explain_tactics_detects_mate_and_opponent_blunder() -> None:
    board = chess.Board("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1")
    tags = explain_tactics(
        board,
        "a1a8",
        current_eval_cp=10000,
        prev_eval_cp=100,
        mate_in=1,
    )
    assert "Mate in 1" in tags
    assert "Opponent Blunder!" in tags
    # Mate in 1 supersedes redundant "Check"
    assert "Check" not in tags


def test_explain_tactics_detects_wins_material() -> None:
    # White queen captures undefended Black rook on d7.
    board = chess.Board("6k1/3r4/8/8/8/8/3Q4/6K1 w - - 0 1")
    tags = explain_tactics(board, "d2d7")
    assert any(t.startswith("Wins Material (+5)") for t in tags)


def test_explain_tactics_detects_defends_threat() -> None:
    # Black queen on h4 threatens Qxf2#; White queen moves d1 -> f3 or g1 -> f3?
    # Use simpler: Black rook on d8 threatens Rxd4 winning undefended White knight on d4.
    board = chess.Board("3rk3/8/8/8/3N4/8/8/4K3 w - - 0 1")
    threat = ThreatInfo(move_uci="d8d4", score_cp=300, is_meaningful=True, move_san="Rxd4")
    # Evacuating knight d4 -> f5 defends threat
    tags_move = explain_tactics(board, "d4f5", threat=threat)
    assert "Defends Threat" in tags_move

    # Adding a defender (Ke1 -> d2? no, White bishop c1 -> e3 defends d4)
    board_b = chess.Board("3rk3/8/8/8/3N4/8/8/2B1K3 w - - 0 1")
    tags_def = explain_tactics(board_b, "c1e3", threat=threat)
    assert "Defends Threat" in tags_def


def test_is_threat_meaningful_filters_quiet_moves() -> None:
    tb = chess.Board("4k3/8/8/8/3n4/8/8/3RK3 w - - 0 1")
    # Quiet king move with low eval is not meaningful.
    assert is_threat_meaningful(tb, "e1d2", score_cp=40, mate_in=None) is False
    # Mate threat is meaningful.
    assert is_threat_meaningful(tb, "e1d2", score_cp=None, mate_in=2) is True
    # Capturing an undefended knight is meaningful even with low score_cp.
    assert is_threat_meaningful(tb, "d1d4", score_cp=50, mate_in=None) is True

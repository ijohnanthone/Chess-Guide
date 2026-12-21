"""Unit tests for GameRecorder auto-PGN export and blunder annotations."""

from __future__ import annotations

from pathlib import Path

import chess

from src.models import (
    AnalysisResult,
    AnalysisTier,
    MoveEvaluation,
    PositionUpdate,
)
from src.recorder import GameRecorder


def _analysis(fen: str, move_uci: str, cp_side_to_move: int) -> AnalysisResult:
    return AnalysisResult(
        fen=fen,
        tier=AnalysisTier.STOCKFISH,
        lines=[MoveEvaluation(move_uci, cp_side_to_move, None, 18, (move_uci,), multipv=1)],
        best_move=move_uci,
        depth=18,
        is_final=True,
    )


def test_recorder_exports_annotated_pgn_with_blunder_on_reset(tmp_path: Path) -> None:
    rec = GameRecorder(games_dir=tmp_path, min_plies_for_export=6, blunder_threshold_cp=150)
    board = chess.Board()
    rec.record_analysis(_analysis(board.fen(), "e2e4", 30))

    clean_moves = [
        ("e2e4", -25),   # White +25
        ("e7e5", 30),    # White +30
        ("g1f3", -20),   # White +20
        ("b8c6", 20),    # White +20
        ("f1c4", -200),  # White +200
        ("d7d6", 400),   # Black blunder: White jumped +200 -> +400 (swing +200 >= 150)
    ]

    for uci, cp_stm in clean_moves:
        board.push_uci(uci)
        exported = rec.record_position(
            PositionUpdate(
                fen=board.fen(),
                board_fen=board.board_fen(),
                orientation="white",
                last_move_uci=uci,
            )
        )
        assert exported is None
        rec.record_analysis(_analysis(board.fen(), "a7a6", cp_stm))

    assert rec.ply_count == 6
    assert rec.has_unexported_game is True

    # Resetting to starting position triggers auto-export.
    exported = rec.record_position(
        PositionUpdate(
            fen=chess.STARTING_FEN,
            board_fen=chess.STARTING_BOARD_FEN,
            orientation="white",
        )
    )
    assert exported is not None
    assert exported.exists()
    pgn_text = exported.read_text(encoding="utf-8")
    assert "[%eval +0.25]" in pgn_text
    assert "[%eval +4.00]" in pgn_text
    assert "Blunder!" in pgn_text
    assert rec.ply_count == 0


def test_recorder_skips_short_game_on_reset(tmp_path: Path) -> None:
    rec = GameRecorder(games_dir=tmp_path, min_plies_for_export=6)
    board = chess.Board()
    for uci in ("e2e4", "e7e5"):
        board.push_uci(uci)
        rec.record_position(
            PositionUpdate(
                fen=board.fen(),
                board_fen=board.board_fen(),
                orientation="white",
                last_move_uci=uci,
            )
        )
    exported = rec.record_position(
        PositionUpdate(
            fen=chess.STARTING_FEN,
            board_fen=chess.STARTING_BOARD_FEN,
            orientation="white",
        )
    )
    assert exported is None
    assert list(tmp_path.glob("*.pgn")) == []


def test_recorder_auto_exports_on_checkmate(tmp_path: Path) -> None:
    rec = GameRecorder(games_dir=tmp_path, min_plies_for_export=4)
    board = chess.Board()
    # Fool's mate: 1. f3 e5 2. g4 Qh4#
    exported: Path | None = None
    for uci in ("f2f3", "e7e5", "g2g4", "d8h4"):
        board.push_uci(uci)
        exported = rec.record_position(
            PositionUpdate(
                fen=board.fen(),
                board_fen=board.board_fen(),
                orientation="white",
                last_move_uci=uci,
            )
        )
    assert exported is not None
    assert exported.exists()
    assert '0-1' in exported.read_text(encoding="utf-8")
    assert rec.has_unexported_game is False


def test_recorder_handles_2ply_transition_moves_without_splitting(tmp_path: Path) -> None:
    rec = GameRecorder(games_dir=tmp_path, min_plies_for_export=2)
    board = chess.Board()
    board.push_uci("e2e4")
    board.push_uci("e7e5")

    exported = rec.record_position(
        PositionUpdate(
            fen=board.fen(),
            board_fen=board.board_fen(),
            orientation="white",
            last_move_uci="e7e5",
            transition_moves=("e2e4", "e7e5"),
        )
    )
    assert exported is None
    assert rec.ply_count == 2

    exported = rec.export_pgn()
    assert exported is not None
    pgn_text = exported.read_text(encoding="utf-8")
    assert "1. e4 e5" in pgn_text

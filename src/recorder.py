"""Automatic annotated PGN game recorder with eval comments and blunder tagging."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import chess
import chess.pgn

from src.models import AnalysisResult, PositionUpdate

logger = logging.getLogger(__name__)


@dataclass
class _RecordedPly:
    move: chess.Move
    fen_after: str
    white_cp: int | None = None
    white_mate: int | None = None
    is_blunder: bool = False


class GameRecorder:
    """Tracks live moves, Stockfish evaluations, blunders, and exports annotated PGN."""

    def __init__(
        self,
        games_dir: str | Path = "games",
        *,
        min_plies_for_export: int = 6,
        blunder_threshold_cp: int = 150,
    ) -> None:
        self.games_dir = Path(games_dir)
        self.min_plies_for_export = max(1, int(min_plies_for_export))
        self.blunder_threshold_cp = max(50, int(blunder_threshold_cp))

        self._initial_fen: str = chess.STARTING_FEN
        self._board: chess.Board = chess.Board()
        self._plies: list[_RecordedPly] = []
        self._initial_white_cp: int | None = None
        self._exported_for_current_game: bool = False
        self._last_exported_path: Path | None = None

    @property
    def ply_count(self) -> int:
        return len(self._plies)

    @property
    def last_exported_path(self) -> Path | None:
        return self._last_exported_path

    @property
    def has_unexported_game(self) -> bool:
        return (
            len(self._plies) >= self.min_plies_for_export
            and not self._exported_for_current_game
        )

    def reset(self, fen: str = chess.STARTING_FEN) -> None:
        try:
            board = chess.Board(fen)
        except ValueError:
            board = chess.Board()
        self._initial_fen = board.fen()
        self._board = board
        self._plies = []
        self._initial_white_cp = None
        self._exported_for_current_game = False

    def record_position(self, update: PositionUpdate) -> Path | None:
        """Record a recognized position update; auto-export on game end or reset."""
        exported: Path | None = None

        # New game reset detected (back to starting position after >= min plies).
        if update.board_fen == chess.STARTING_BOARD_FEN:
            if (
                len(self._plies) >= self.min_plies_for_export
                and not self._exported_for_current_game
            ):
                exported = self.export_pgn()
            if len(self._plies) > 0 or self._board.board_fen() != chess.STARTING_BOARD_FEN:
                self.reset(chess.STARTING_FEN)
            return exported

        # Duplicate position check.
        if self._board.board_fen() == update.board_fen:
            return None

        # Normal legal move transition (supports both 1-ply and 2-ply premove updates).
        moves_uci = update.transition_moves or (
            (update.last_move_uci,) if update.last_move_uci else ()
        )
        if moves_uci:
            scratch = self._board.copy()
            parsed_moves: list[chess.Move] = []
            try:
                for uci in moves_uci:
                    mv = chess.Move.from_uci(uci)
                    if mv not in scratch.legal_moves:
                        parsed_moves = []
                        break
                    scratch.push(mv)
                    parsed_moves.append(mv)
            except ValueError:
                parsed_moves = []

            # Handle mid-game start where side-to-move guess flipped before ply 1.
            if not parsed_moves and len(self._plies) == 0 and len(moves_uci) == 1:
                flipped = self._board.copy()
                flipped.turn = not flipped.turn
                if flipped.is_valid():
                    try:
                        mv = chess.Move.from_uci(moves_uci[0])
                        if mv in flipped.legal_moves:
                            self._board = flipped
                            self._initial_fen = flipped.fen()
                            parsed_moves = [mv]
                    except ValueError:
                        pass

            if parsed_moves:
                for mv in parsed_moves:
                    self._board.push(mv)
                    self._plies.append(
                        _RecordedPly(move=mv, fen_after=self._board.fen())
                    )
                self._exported_for_current_game = False
                if self._board.is_checkmate() or self._board.is_stalemate():
                    exported = self.export_pgn()
                return exported

        # Arbitrary jump (e.g., mid-game attach or new puzzle/game).
        if (
            len(self._plies) >= self.min_plies_for_export
            and not self._exported_for_current_game
        ):
            exported = self.export_pgn()
        self.reset(update.fen)
        return exported

    def record_analysis(self, result: AnalysisResult) -> None:
        """Attach Stockfish eval (White POV) to matching ply and flag blunders."""
        if not result.lines:
            return
        top = min(result.lines, key=lambda e: e.multipv)
        try:
            board = chess.Board(result.fen)
        except ValueError:
            return

        # Normalize side-to-move evaluation to White POV for standard PGN [%eval ...].
        sign = 1 if board.turn == chess.WHITE else -1
        white_cp = top.score_cp * sign if top.score_cp is not None else None
        white_mate = top.mate_in * sign if top.mate_in is not None else None

        if not self._plies:
            if board.fen() == self._initial_fen and white_cp is not None:
                self._initial_white_cp = white_cp
            return

        latest = self._plies[-1]
        if latest.fen_after != board.fen():
            return

        latest.white_cp = white_cp
        latest.white_mate = white_mate

        # Evaluate blunder swing compared to the previous ply (or initial position).
        prev_white_cp = (
            self._plies[-2].white_cp
            if len(self._plies) >= 2
            else self._initial_white_cp
        )
        if prev_white_cp is not None and white_cp is not None:
            mover_was_white = board.turn == chess.BLACK
            drop = (
                (prev_white_cp - white_cp)
                if mover_was_white
                else (white_cp - prev_white_cp)
            )
            latest.is_blunder = drop >= self.blunder_threshold_cp
        else:
            latest.is_blunder = False

    def export_pgn(
        self,
        *,
        result_str: str | None = None,
        timestamp: datetime | None = None,
    ) -> Path | None:
        """Export the current tracked game as an annotated PGN file."""
        if not self._plies:
            return None

        now = timestamp or datetime.now()
        self.games_dir.mkdir(parents=True, exist_ok=True)
        base_name = now.strftime("%Y-%m-%d_%H%M%S")
        out_path = self.games_dir / f"{base_name}.pgn"
        suffix = 2
        while out_path.exists():
            out_path = self.games_dir / f"{base_name}_{suffix}.pgn"
            suffix += 1

        game = chess.pgn.Game()
        game.headers["Event"] = "ChessLens Live Game"
        game.headers["Site"] = "Desktop"
        game.headers["Date"] = now.strftime("%Y.%m.%d")
        game.headers["White"] = "White"
        game.headers["Black"] = "Black"

        if result_str is not None:
            game.headers["Result"] = result_str
        elif self._board.is_checkmate():
            game.headers["Result"] = (
                "0-1" if self._board.turn == chess.WHITE else "1-0"
            )
        elif self._board.is_stalemate():
            game.headers["Result"] = "1/2-1/2"
        else:
            game.headers["Result"] = "*"

        if self._initial_fen != chess.STARTING_FEN:
            game.setup(chess.Board(self._initial_fen))

        node: chess.pgn.GameNode = game
        for ply in self._plies:
            node = node.add_variation(ply.move)
            comments: list[str] = []
            if ply.white_mate is not None:
                comments.append(f"[%eval #{ply.white_mate}]")
            elif ply.white_cp is not None:
                comments.append(f"[%eval {ply.white_cp / 100.0:+.2f}]")
            if ply.is_blunder:
                comments.append("Blunder!")
            if comments:
                node.comment = " ".join(comments)

        exporter = chess.pgn.StringExporter(headers=True, variations=True, comments=True)
        pgn_text = game.accept(exporter) + "\n"
        out_path.write_text(pgn_text, encoding="utf-8")

        self._exported_for_current_game = True
        self._last_exported_path = out_path
        logger.info("Exported annotated PGN (%d plies) to %s", len(self._plies), out_path)
        return out_path

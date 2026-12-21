"""Fast (<10 ms) deterministic tactical explainer and safe threat-board builder."""

from __future__ import annotations

import chess

from src.models import ThreatInfo

PIECE_VALUES: dict[chess.PieceType, int] = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}

_ORTHO_DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))
_DIAG_DIRS = ((1, 1), (1, -1), (-1, 1), (-1, -1))
_QUEEN_DIRS = _ORTHO_DIRS + _DIAG_DIRS

BLUNDER_SWING_CP = 150
THREAT_MEANINGFUL_CP = 150


def build_threat_board(board: chess.Board) -> chess.Board | None:
    """Return a validated flipped-turn copy for probing the opponent's threat.

    CRITICAL: Never flip turn when the side to move is already in check, because
    the resulting position has the non-moving king in check (illegal FEN that
    terminates Stockfish 19).
    """
    if board.is_check():
        return None
    threat_board = board.copy()
    threat_board.turn = not board.turn
    threat_board.ep_square = None
    if not threat_board.is_valid() or threat_board.is_game_over():
        return None
    return threat_board


def is_threat_meaningful(
    threat_board: chess.Board,
    move_uci: str,
    score_cp: int | None,
    mate_in: int | None,
) -> bool:
    """Return True if an opponent threat gains material or threatens mate."""
    if mate_in is not None and mate_in > 0:
        return True
    if score_cp is not None and score_cp >= THREAT_MEANINGFUL_CP:
        return True
    try:
        move = chess.Move.from_uci(move_uci)
    except ValueError:
        return False
    if move not in threat_board.legal_moves:
        return False
    if not threat_board.is_capture(move):
        return False
    attacker = threat_board.piece_at(move.from_square)
    victim = _captured_piece(threat_board, move)
    if attacker is None or victim is None:
        return False
    attacker_val = PIECE_VALUES[attacker.piece_type]
    victim_val = PIECE_VALUES[victim.piece_type]
    if victim_val >= 3:
        return True
    if victim_val > attacker_val:
        return True
    # Undefended pawn/piece capture
    after = threat_board.copy()
    after.push(move)
    if not after.is_attacked_by(after.turn, move.to_square):
        return True
    return False


def explain_tactics(
    board: chess.Board,
    best_move_uci: str | None,
    *,
    current_eval_cp: int | None = None,
    prev_eval_cp: int | None = None,
    mate_in: int | None = None,
    threat: ThreatInfo | None = None,
    player_orientation: str = "white",
    max_tags: int = 3,
) -> tuple[str, ...]:
    """Emit concise tactical tags for the top move in a validated chess position.

    `current_eval_cp`, `prev_eval_cp`, and `mate_in` are expected from the
    player's perspective (or side-to-move perspective when caller keeps them aligned).
    """
    tags: list[str] = []

    def add_tag(tag: str) -> None:
        if tag and tag not in tags:
            tags.append(tag)

    # 1. Forced mate
    if mate_in is not None and mate_in > 0:
        add_tag(f"Mate in {mate_in}")

    # 2. Opponent blunder swing
    if (
        prev_eval_cp is not None
        and current_eval_cp is not None
        and (current_eval_cp - prev_eval_cp) >= BLUNDER_SWING_CP
    ):
        add_tag("Opponent Blunder!")

    move: chess.Move | None = None
    if best_move_uci:
        try:
            candidate = chess.Move.from_uci(best_move_uci)
            if candidate in board.legal_moves:
                move = candidate
        except ValueError:
            move = None

    if move is not None:
        # 3. Direct material win
        win_gain = _estimate_material_win(board, move)
        if win_gain is not None:
            add_tag(f"Wins Material (+{win_gain})")

        # Push once for post-move tactical pattern checks
        after = board.copy()
        after.push(move)

        # 4. Fork
        if _detect_fork(after, move.to_square):
            add_tag("Fork")

        # 5. Pin / Skewer
        if _detect_pin_or_skewer(after, move.to_square):
            add_tag("Pin/Skewer")

        # 6. Check (only if not already tagged Mate in N)
        if after.is_check() and not (mate_in is not None and mate_in > 0):
            add_tag("Check")

        # 7. Defends Threat
        if threat is not None and threat.is_meaningful and _defends_threat(board, move, threat):
            add_tag("Defends Threat")

    return tuple(tags[:max_tags])


def _captured_piece(board: chess.Board, move: chess.Move) -> chess.Piece | None:
    if board.is_en_passant(move):
        return chess.Piece(chess.PAWN, not board.turn)
    return board.piece_at(move.to_square)


def _estimate_material_win(board: chess.Board, move: chess.Move) -> int | None:
    if not board.is_capture(move):
        return None
    attacker = board.piece_at(move.from_square)
    victim = _captured_piece(board, move)
    if attacker is None or victim is None:
        return None
    attacker_val = PIECE_VALUES[attacker.piece_type]
    victim_val = PIECE_VALUES[victim.piece_type]
    if victim_val <= 0:
        return None

    after = board.copy()
    after.push(move)
    defended = after.is_attacked_by(after.turn, move.to_square)
    if not defended:
        return victim_val if victim_val >= 2 else None
    diff = victim_val - attacker_val
    return diff if diff >= 1 else None


def _detect_fork(after: chess.Board, moved_sq: chess.Square) -> bool:
    """True if the piece at moved_sq attacks >= 2 valuable/undefended enemy targets."""
    mover = after.piece_at(moved_sq)
    if mover is None:
        return False
    enemy_color = after.turn  # opponent to move after our push
    mover_val = PIECE_VALUES[mover.piece_type]

    targets: list[chess.PieceType] = []
    for sq in after.attacks(moved_sq):
        target = after.piece_at(sq)
        if target is None or target.color != enemy_color:
            continue
        if target.piece_type == chess.KING:
            targets.append(target.piece_type)
            continue
        target_val = PIECE_VALUES[target.piece_type]
        if target_val > mover_val or not after.is_attacked_by(enemy_color, sq):
            targets.append(target.piece_type)

    if len(targets) < 2:
        return False
    # Require at least one non-pawn target or a King so pawn-on-pawn noise is avoided.
    return any(pt != chess.PAWN for pt in targets)


def _detect_pin_or_skewer(after: chess.Board, moved_sq: chess.Square) -> bool:
    """True if slider at moved_sq creates a pin or skewer on two enemy pieces."""
    mover = after.piece_at(moved_sq)
    if mover is None:
        return False
    if mover.piece_type == chess.ROOK:
        dirs = _ORTHO_DIRS
    elif mover.piece_type == chess.BISHOP:
        dirs = _DIAG_DIRS
    elif mover.piece_type == chess.QUEEN:
        dirs = _QUEEN_DIRS
    else:
        return False

    enemy_color = after.turn
    f0 = chess.square_file(moved_sq)
    r0 = chess.square_rank(moved_sq)

    for df, dr in dirs:
        found: list[chess.Piece] = []
        f, r = f0 + df, r0 + dr
        while 0 <= f < 8 and 0 <= r < 8:
            piece = after.piece_at(chess.square(f, r))
            if piece is not None:
                if piece.color != enemy_color:
                    break
                found.append(piece)
                if len(found) == 2:
                    break
            f += df
            r += dr

        if len(found) != 2:
            continue
        front, back = found
        front_val = PIECE_VALUES[front.piece_type]
        back_val = PIECE_VALUES[back.piece_type]

        # Pin: enemy piece shields King or strictly more valuable piece behind it.
        if back.piece_type == chess.KING and front.piece_type != chess.KING:
            return True
        if back_val > front_val and front_val >= 3:
            return True
        # Skewer: King or higher-value piece in front of a valuable rear piece.
        if front.piece_type == chess.KING and back_val >= 3:
            return True
        if front_val > back_val and front_val >= 5 and back_val >= 3:
            return True

    return False


def _defends_threat(board: chess.Board, move: chess.Move, threat: ThreatInfo) -> bool:
    """True if move captures the threat source, evacuates the target, or defends it."""
    try:
        t_move = chess.Move.from_uci(threat.move_uci)
    except ValueError:
        return False

    # Capturing the threatening piece
    if move.to_square == t_move.from_square:
        return True
    # Moving the threatened piece out of danger
    if move.from_square == t_move.to_square:
        return True

    # Adding a defender to the threatened square
    after = board.copy()
    after.push(move)
    if len(after.attackers(board.turn, t_move.to_square)) > len(
        board.attackers(board.turn, t_move.to_square)
    ):
        return True
    # Blocking a sliding threat along the ray between t_move.from_square and t_move.to_square
    between = chess.between(t_move.from_square, t_move.to_square)
    if between & chess.BB_SQUARES[move.to_square]:
        return True
    return False

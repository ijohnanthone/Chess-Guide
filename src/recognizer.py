"""CPU-only ONNX board recognizer and legal move continuity tracker."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Callable

import chess
import cv2
import numpy as np
from PIL import Image

from src.models import BoardFrame, BoardRect, PositionUpdate

logger = logging.getLogger(__name__)

CPU_ONLY_PROVIDERS = ("CPUExecutionProvider",)


def _rotate_board_fen_180(board_fen: str) -> str:
    """Flip a piece-placement FEN 180 degrees (swap rank and file order)."""
    ranks = board_fen.split("/")
    flipped_ranks = ["".join(reversed(rank)) for rank in reversed(ranks)]
    return "/".join(flipped_ranks)


def _has_plausible_piece_counts(board: chess.Board) -> bool:
    """Reject impossible ONNX piece counts (e.g., 3 rooks with 8 pawns)."""
    for color in (chess.WHITE, chess.BLACK):
        pawns = len(board.pieces(chess.PAWN, color))
        if pawns > 8:
            return False
        extra = (
            max(0, len(board.pieces(chess.QUEEN, color)) - 1)
            + max(0, len(board.pieces(chess.ROOK, color)) - 2)
            + max(0, len(board.pieces(chess.BISHOP, color)) - 2)
            + max(0, len(board.pieces(chess.KNIGHT, color)) - 2)
        )
        if extra > (8 - pawns):
            return False
    return True


def _infer_castling_rights(board: chess.Board) -> str:
    """Infer plausible castling flags when king and rook sit on home squares."""
    flags = ""
    if board.piece_at(chess.E1) == chess.Piece(chess.KING, chess.WHITE):
        if board.piece_at(chess.H1) == chess.Piece(chess.ROOK, chess.WHITE):
            flags += "K"
        if board.piece_at(chess.A1) == chess.Piece(chess.ROOK, chess.WHITE):
            flags += "Q"
    if board.piece_at(chess.E8) == chess.Piece(chess.KING, chess.BLACK):
        if board.piece_at(chess.H8) == chess.Piece(chess.ROOK, chess.BLACK):
            flags += "k"
        if board.piece_at(chess.A8) == chess.Piece(chess.ROOK, chess.BLACK):
            flags += "q"
    return flags or "-"


def _is_valid_piece_placement(board_fen: str, default_turn: str = "w") -> bool:
    """Validate a piece-placement string by checking it with python-chess."""
    turn = "b" if default_turn == "b" else "w"
    try:
        board = chess.Board(f"{board_fen} {turn} - - 0 1")
    except ValueError:
        return False
    return board.is_valid() and _has_plausible_piece_counts(board)


def build_cpu_onnx_predictor(
    weights_dir: str | Path | None = None,
    *,
    legality: bool = True,
    use_locator: bool = False,
) -> Any:
    """Create a chessimg2pos OnnxPredictorV2 pinned strictly to CPUExecutionProvider.

    Never enables CUDA/DirectML/TensorRT so Lc0 keeps exclusive RTX GPU VRAM.
    """
    from chessimg2pos.v2.onnx_predictor import OnnxPredictorV2
    from chessimg2pos.v2.weights import download_v2_onnx

    resolved = Path(
        weights_dir
        or os.environ.get("CHESSIMG2POS_V2_WEIGHTS")
        or download_v2_onnx()
    )
    board_path = resolved / "board.onnx"
    if not board_path.exists():
        raise FileNotFoundError(f"ONNX board model not found: {board_path}")

    locator_path = resolved / "locator.onnx"
    loc = str(locator_path) if (use_locator and locator_path.exists()) else None
    return OnnxPredictorV2(
        str(board_path),
        locator_path=loc,
        legality=legality,
        providers=list(CPU_ONLY_PROVIDERS),
    )


def _select_active_monitor(
    monitors: list[dict[str, int]],
    *,
    monitor_index: int = 1,
    cursor_physical_pos: tuple[int, int] | None = None,
) -> dict[str, int]:
    """Select the monitor containing cursor_physical_pos, or fallback by index."""
    if cursor_physical_pos is not None and len(monitors) > 1:
        cx, cy = cursor_physical_pos
        for mon in monitors[1:]:
            left = int(mon["left"])
            top = int(mon["top"])
            right = left + int(mon["width"])
            bottom = top + int(mon["height"])
            if left <= cx < right and top <= cy < bottom:
                return mon

    if 1 <= monitor_index < len(monitors):
        return monitors[monitor_index]
    return monitors[1 if len(monitors) > 1 else 0]


def auto_detect_board(
    *,
    weights_dir: str | Path | None = None,
    monitor_index: int = 1,
    cursor_physical_pos: tuple[int, int] | None = None,
    dpi_scale: float = 1.0,
    predictor: Any | None = None,
    mss_factory: Callable[[], Any] | None = None,
    min_board_px: int = 120,
) -> BoardRect | None:
    """Capture the active monitor and locate the chessboard via CPU-only locator.onnx.

    Returns a validated physical-pixel BoardRect, or None if no plausible board is found.
    """
    if mss_factory is None:
        from mss import MSS

        factory: Callable[[], Any] = MSS
    else:
        factory = mss_factory

    with factory() as sct:
        monitors = list(sct.monitors)
        if not monitors:
            logger.warning("auto_detect_board: no monitors reported by mss.")
            return None
        mon = _select_active_monitor(
            monitors,
            monitor_index=monitor_index,
            cursor_physical_pos=cursor_physical_pos,
        )
        raw = sct.grab(mon)
        arr = np.asarray(raw, dtype=np.uint8)
        bgr = np.ascontiguousarray(arr[:, :, :3])

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)

    if predictor is None:
        predictor = build_cpu_onnx_predictor(
            weights_dir=weights_dir,
            use_locator=True,
        )

    if getattr(predictor, "loc", None) is None and not hasattr(predictor, "locate"):
        logger.warning("auto_detect_board: locator.onnx is unavailable.")
        return None
    if hasattr(predictor, "loc") and getattr(predictor, "loc") is None:
        logger.warning("auto_detect_board: locator.onnx session is not loaded.")
        return None

    quads = predictor.locate([pil_img])
    if not quads:
        logger.info("auto_detect_board: locator returned no board candidates.")
        return None

    quad = quads[0]
    if not quad or len(quad) < 4:
        return None

    mon_w = int(mon["width"])
    mon_h = int(mon["height"])
    xs = [float(p[0]) for p in quad]
    ys = [float(p[1]) for p in quad]
    x1 = max(0.0, min(float(mon_w), min(xs)))
    y1 = max(0.0, min(float(mon_h), min(ys)))
    x2 = max(0.0, min(float(mon_w), max(xs)))
    y2 = max(0.0, min(float(mon_h), max(ys)))

    w = round(x2 - x1)
    h = round(y2 - y1)
    if w < min_board_px or h < min_board_px:
        logger.info(
            "auto_detect_board: detected box too small (%dx%d < %d).",
            w,
            h,
            min_board_px,
        )
        return None

    ratio = w / float(h)
    if not (0.75 <= ratio <= 1.33):
        logger.info(
            "auto_detect_board: detected box aspect ratio %.2f is not square enough.",
            ratio,
        )
        return None

    left = int(mon["left"]) + round(x1)
    top = int(mon["top"]) + round(y1)
    return BoardRect(
        left=left,
        top=top,
        width=w,
        height=h,
        dpi_scale=float(dpi_scale) if dpi_scale and dpi_scale > 0 else 1.0,
    )


class PositionTracker:
    """Reconstructs full FEN (turn, castling, en passant) across consecutive frames."""

    def __init__(
        self,
        *,
        orientation: str = "white",
        jump_confirm_frames: int = 1,
        min_confidence: float = 0.0,
    ) -> None:
        self.orientation = orientation if orientation in {"white", "black"} else "white"
        self.jump_confirm_frames = max(1, int(jump_confirm_frames))
        self.min_confidence = float(min_confidence)
        self._board: chess.Board | None = None
        self._pending_jump_fen: str | None = None
        self._pending_jump_count: int = 0

    @property
    def current_board(self) -> chess.Board | None:
        return self._board.copy() if self._board is not None else None

    @property
    def has_pending_jump(self) -> bool:
        return self._pending_jump_fen is not None

    def reset(self) -> None:
        self._board = None
        self._pending_jump_fen = None
        self._pending_jump_count = 0

    def set_orientation(self, orientation: str) -> None:
        if orientation in {"white", "black"}:
            self.orientation = orientation

    def flip_turn(self, *, timestamp_ms: float | None = None) -> PositionUpdate | None:
        """Toggle side-to-move on the current board (useful when starting mid-game)."""
        if self._board is None:
            return None
        candidate = self._board.copy()
        candidate.turn = not candidate.turn
        if not candidate.is_valid():
            logger.debug("Cannot flip turn: resulting position would be invalid.")
            return None
        self._board = candidate
        now_ms = time.monotonic() * 1000.0 if timestamp_ms is None else float(timestamp_ms)
        return PositionUpdate(
            fen=candidate.fen(),
            board_fen=candidate.board_fen(),
            orientation=self.orientation,
            confidence=1.0,
            timestamp_ms=now_ms,
            last_move_uci=None,
        )

    def update(
        self,
        piece_placement: str,
        *,
        confidence: float = 1.0,
        timestamp_ms: float | None = None,
        flip_if_black: bool = False,
        default_turn: str | None = None,
    ) -> PositionUpdate | None:
        """Process a recognized piece-placement FEN.

        Returns PositionUpdate only when the board changed to a valid position;
        returns None for duplicate placements or invalid recognitions.
        """
        if confidence < self.min_confidence:
            logger.debug(
                "Rejected low-confidence recognition (%.2f < %.2f): %r",
                confidence,
                self.min_confidence,
                piece_placement,
            )
            return None

        raw = piece_placement.strip().split(" ")[0]
        if not raw or len(raw.split("/")) != 8:
            return None

        board_fen = (
            _rotate_board_fen_180(raw)
            if (flip_if_black and self.orientation == "black")
            else raw
        )

        # Suppress duplicate emissions for unchanged positions.
        if self._board is not None and self._board.board_fen() == board_fen:
            self._pending_jump_fen = None
            self._pending_jump_count = 0
            return None

        now_ms = time.monotonic() * 1000.0 if timestamp_ms is None else float(timestamp_ms)

        # 1. Exact starting position reset.
        if board_fen == chess.STARTING_BOARD_FEN:
            self._pending_jump_fen = None
            self._pending_jump_count = 0
            self._board = chess.Board()
            return PositionUpdate(
                fen=self._board.fen(),
                board_fen=board_fen,
                orientation=self.orientation,
                confidence=confidence,
                timestamp_ms=now_ms,
                last_move_uci=None,
            )

        # 2. Check legal transitions from the current board.
        if self._board is not None:
            # 2a. 1-ply match on current turn.
            matched_1 = self._find_matching_1ply(self._board, board_fen)
            if matched_1 is not None:
                self._pending_jump_fen = None
                self._pending_jump_count = 0
                self._board.push(matched_1)
                return PositionUpdate(
                    fen=self._board.fen(),
                    board_fen=board_fen,
                    orientation=self.orientation,
                    confidence=confidence,
                    timestamp_ms=now_ms,
                    last_move_uci=matched_1.uci(),
                    transition_moves=(matched_1.uci(),),
                )

            # 2b. Opposite-turn 1-ply auto-correction (recovers mid-game start turn guess).
            flipped = self._board.copy()
            flipped.turn = not flipped.turn
            if flipped.is_valid():
                matched_flip = self._find_matching_1ply(flipped, board_fen)
                if matched_flip is not None:
                    self._pending_jump_fen = None
                    self._pending_jump_count = 0
                    flipped.push(matched_flip)
                    self._board = flipped
                    return PositionUpdate(
                        fen=self._board.fen(),
                        board_fen=board_fen,
                        orientation=self.orientation,
                        confidence=confidence,
                        timestamp_ms=now_ms,
                        last_move_uci=matched_flip.uci(),
                        transition_moves=(matched_flip.uci(),),
                    )

            # 2c. 2-ply match for premoves / fast replies when piece count delta <= 2.
            cur_pieces = _count_pieces(self._board.board_fen())
            new_pieces = _count_pieces(board_fen)
            if abs(cur_pieces - new_pieces) <= 2:
                matched_2 = self._find_matching_2ply(self._board, board_fen)
                if matched_2 is not None:
                    self._pending_jump_fen = None
                    self._pending_jump_count = 0
                    m1, m2 = matched_2
                    self._board.push(m1)
                    self._board.push(m2)
                    return PositionUpdate(
                        fen=self._board.fen(),
                        board_fen=board_fen,
                        orientation=self.orientation,
                        confidence=confidence,
                        timestamp_ms=now_ms,
                        last_move_uci=m2.uci(),
                        transition_moves=(m1.uci(), m2.uci()),
                    )

        # 3. Arbitrary jump / mid-game start: validate before accepting.
        turn = default_turn or ("b" if self.orientation == "black" else "w")
        if turn not in {"w", "b"}:
            turn = "w"

        if not _is_valid_piece_placement(board_fen, default_turn=turn):
            logger.debug("Rejected invalid recognized board_fen: %r", board_fen)
            return None

        if self._board is not None and self.jump_confirm_frames > 1:
            if board_fen == self._pending_jump_fen:
                self._pending_jump_count += 1
            else:
                self._pending_jump_fen = board_fen
                self._pending_jump_count = 1
            if self._pending_jump_count < self.jump_confirm_frames:
                logger.debug(
                    "Holding unconfirmed arbitrary jump (%d/%d): %r",
                    self._pending_jump_count,
                    self.jump_confirm_frames,
                    board_fen,
                )
                return None

        self._pending_jump_fen = None
        self._pending_jump_count = 0
        probe_board = chess.Board(f"{board_fen} {turn} - - 0 1")
        castling = _infer_castling_rights(probe_board)
        new_board = chess.Board(f"{board_fen} {turn} {castling} - 0 1")
        if not new_board.is_valid():
            return None

        self._board = new_board
        return PositionUpdate(
            fen=new_board.fen(),
            board_fen=board_fen,
            orientation=self.orientation,
            confidence=confidence,
            timestamp_ms=now_ms,
            last_move_uci=None,
        )

    @staticmethod
    def _find_matching_1ply(board: chess.Board, target_board_fen: str) -> chess.Move | None:
        matched: list[chess.Move] = []
        for move in board.legal_moves:
            board.push(move)
            try:
                if board.board_fen() == target_board_fen:
                    matched.append(move)
            finally:
                board.pop()
        if not matched:
            return None
        if len(matched) == 1:
            return matched[0]
        queen_promos = [m for m in matched if m.promotion == chess.QUEEN]
        return queen_promos[0] if queen_promos else matched[0]

    @staticmethod
    def _find_matching_2ply(
        board: chess.Board, target_board_fen: str
    ) -> tuple[chess.Move, chess.Move] | None:
        for m1 in board.legal_moves:
            board.push(m1)
            try:
                m2 = PositionTracker._find_matching_1ply(board, target_board_fen)
                if m2 is not None:
                    return (m1, m2)
            finally:
                board.pop()
        return None


def _count_pieces(board_fen: str) -> int:
    return sum(1 for ch in board_fen if ch.isalpha())


PredictFn = Callable[[np.ndarray], str | dict[str, Any]]
AUTO_ORIENTATION_MIN_CONFIDENCE = 0.85


class BoardRecognizer:
    """Wraps CPU-only chessimg2pos ONNX inference with PositionTracker."""

    def __init__(
        self,
        *,
        orientation: str = "white",
        predict_fn: PredictFn | None = None,
        weights_dir: str | Path | None = None,
        flip_if_black: bool = False,
        auto_orientation: bool = True,
        jump_confirm_frames: int = 1,
        min_confidence: float = 0.55,
    ) -> None:
        self._predict_fn = predict_fn
        self._weights_dir = weights_dir
        self._predictor: Any | None = None
        self._flip_if_black = flip_if_black
        self._auto_orientation = auto_orientation
        self.tracker = PositionTracker(
            orientation=orientation,
            jump_confirm_frames=jump_confirm_frames,
            min_confidence=min_confidence,
        )

    def warmup(self) -> None:
        """Eagerly load the CPU ONNX board model so the first move has zero cold-start lag."""
        if self._predict_fn is None:
            self._ensure_predictor()

    @property
    def orientation(self) -> str:
        return self.tracker.orientation

    def set_orientation(self, orientation: str) -> None:
        self.tracker.set_orientation(orientation)

    def _ensure_predictor(self) -> Any:
        if self._predictor is None:
            self._predictor = build_cpu_onnx_predictor(self._weights_dir)
        return self._predictor

    def _run_inference(
        self, image_bgr: np.ndarray
    ) -> tuple[str, float, str | None, float]:
        if self._predict_fn is not None:
            raw = self._predict_fn(image_bgr)
            if isinstance(raw, dict):
                ori = raw.get("orientation")
                ori_str = str(ori).lower() if ori in {"white", "black"} else None
                ori_conf = float(raw.get("orientation_confidence", 1.0))
                return (
                    str(raw.get("fen", "")),
                    float(raw.get("confidence", 1.0)),
                    ori_str,
                    ori_conf,
                )
            return str(raw), 1.0, None, 0.0

        # Explicitly convert BGR frames (from mss/OpenCV) to RGB before PIL/ONNX.
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        w, h = pil_img.size
        predictor = self._ensure_predictor()
        result = predictor.predict(pil_img, box=[0, 0, w, h])
        fen = str(result.get("fen", ""))
        confidence = float(result.get("confidence", 1.0))
        ori = result.get("orientation")
        ori_str = str(ori).lower() if ori in {"white", "black"} else None
        ori_conf = float(result.get("orientation_confidence", 1.0))
        return fen, confidence, ori_str, ori_conf

    def recognize(self, frame: BoardFrame) -> PositionUpdate | None:
        """Recognize a settled BoardFrame and return a PositionUpdate if changed."""
        fen_str, confidence, detected_ori, ori_conf = self._run_inference(frame.image_bgr)
        if not fen_str:
            return None
        raw_board_fen = fen_str.strip().split(" ")[0]
        is_starting_pos = (
            raw_board_fen == chess.STARTING_BOARD_FEN
            or _rotate_board_fen_180(raw_board_fen) == chess.STARTING_BOARD_FEN
        )
        can_auto_orient = self.tracker.current_board is None or is_starting_pos
        if (
            can_auto_orient
            and self._auto_orientation
            and detected_ori in {"white", "black"}
            and ori_conf >= AUTO_ORIENTATION_MIN_CONFIDENCE
            and detected_ori != self.tracker.orientation
        ):
            logger.info(
                "Auto-detected player orientation: %s (confidence=%.2f)",
                detected_ori,
                ori_conf,
            )
            self.tracker.set_orientation(detected_ori)
        return self.tracker.update(
            fen_str,
            confidence=confidence,
            timestamp_ms=frame.timestamp_ms,
            flip_if_black=self._flip_if_black,
        )

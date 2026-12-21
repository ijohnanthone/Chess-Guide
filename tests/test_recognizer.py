"""Unit tests for CPU ONNX BoardRecognizer and PositionTracker (Milestone 2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import chess
import numpy as np

from src.models import BoardFrame, BoardRect
from src.recognizer import (
    CPU_ONLY_PROVIDERS,
    BoardRecognizer,
    PositionTracker,
    _rotate_board_fen_180,
    auto_detect_board,
    build_cpu_onnx_predictor,
)


def _dummy_frame(ts_ms: float = 100.0) -> BoardFrame:
    return BoardFrame(
        image_bgr=np.zeros((64, 64, 3), dtype=np.uint8),
        timestamp_ms=ts_ms,
        rect=BoardRect(0, 0, 64, 64),
    )


def test_tracker_infers_opening_moves_and_en_passant() -> None:
    tracker = PositionTracker(orientation="white")

    # Start position
    u0 = tracker.update(chess.STARTING_BOARD_FEN, timestamp_ms=10.0)
    assert u0 is not None
    assert u0.fen == chess.STARTING_FEN
    assert u0.last_move_uci is None

    # Duplicate suppressed
    assert tracker.update(chess.STARTING_BOARD_FEN, timestamp_ms=20.0) is None

    # White plays e2e4 -> Black to move, en passant e3
    b = chess.Board()
    b.push_uci("e2e4")
    u1 = tracker.update(b.board_fen(), timestamp_ms=30.0)
    assert u1 is not None
    assert u1.last_move_uci == "e2e4"
    assert " b " in u1.fen
    assert u1.fen == b.fen()
    cur = tracker.current_board
    assert cur is not None and cur.ep_square == chess.E3

    # Black plays d7d5 -> White to move
    b.push_uci("d7d5")
    u2 = tracker.update(b.board_fen(), timestamp_ms=40.0)
    assert u2 is not None
    assert u2.last_move_uci == "d7d5"
    assert " w " in u2.fen


def test_tracker_infers_castling_and_updates_rights() -> None:
    start = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    tracker = PositionTracker(orientation="white")
    tracker._board = start.copy()  # seed known castling rights

    after_castle = start.copy()
    after_castle.push_uci("e1g1")
    upd = tracker.update(after_castle.board_fen(), timestamp_ms=50.0)
    assert upd is not None
    assert upd.last_move_uci == "e1g1"
    # White castling rights cleared, Black keeps kq.
    assert " kq " in upd.fen


def test_tracker_infers_en_passant_capture() -> None:
    start = chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2")
    tracker = PositionTracker(orientation="white")
    tracker._board = start.copy()

    after_ep = start.copy()
    after_ep.push_uci("e5d6")
    upd = tracker.update(after_ep.board_fen(), timestamp_ms=60.0)
    assert upd is not None
    assert upd.last_move_uci == "e5d6"
    assert " b " in upd.fen


def test_tracker_handles_midgame_jump_and_rejects_invalid_board() -> None:
    tracker = PositionTracker(orientation="white")
    tracker.update(chess.STARTING_BOARD_FEN)

    # Invalid placement (no kings) must be rejected without corrupting state.
    assert tracker.update("8/8/8/8/8/8/8/8") is None
    assert tracker.current_board is not None
    assert tracker.current_board.board_fen() == chess.STARTING_BOARD_FEN

    # Valid arbitrary mid-game jump resets cleanly.
    mid = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R"
    upd = tracker.update(mid, timestamp_ms=70.0)
    assert upd is not None
    assert upd.board_fen == mid
    assert upd.last_move_uci is None


def test_tracker_orientation_flip_for_black() -> None:
    tracker = PositionTracker(orientation="black")
    flipped_start = _rotate_board_fen_180(chess.STARTING_BOARD_FEN)
    upd = tracker.update(flipped_start, flip_if_black=True, timestamp_ms=80.0)
    assert upd is not None
    assert upd.board_fen == chess.STARTING_BOARD_FEN
    assert upd.orientation == "black"


def test_board_recognizer_with_injected_predictor() -> None:
    preds = iter(
        [
            {"fen": chess.STARTING_BOARD_FEN, "confidence": 0.99},
            {"fen": chess.STARTING_BOARD_FEN, "confidence": 0.98},  # duplicate
            {
                "fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR",
                "confidence": 0.97,
            },
        ]
    )
    recognizer = BoardRecognizer(
        orientation="white",
        predict_fn=lambda _img: next(preds),
    )

    u1 = recognizer.recognize(_dummy_frame(100.0))
    assert u1 is not None
    assert u1.confidence == 0.99
    assert u1.last_move_uci is None

    # Duplicate suppressed
    assert recognizer.recognize(_dummy_frame(200.0)) is None

    u2 = recognizer.recognize(_dummy_frame(300.0))
    assert u2 is not None
    assert u2.last_move_uci == "e2e4"
    assert u2.confidence == 0.97


def test_build_cpu_onnx_predictor_enforces_cpu_provider(tmp_path: Path) -> None:
    board_onnx = tmp_path / "board.onnx"
    board_onnx.write_bytes(b"fake")

    captured: dict[str, Any] = {}

    class FakeOnnxPredictorV2:
        def __init__(
            self,
            board_path: str,
            locator_path: str | None = None,
            legality: bool = True,
            providers: list[str] | None = None,
        ) -> None:
            captured["board_path"] = board_path
            captured["locator_path"] = locator_path
            captured["legality"] = legality
            captured["providers"] = providers

    with patch(
        "chessimg2pos.v2.onnx_predictor.OnnxPredictorV2",
        FakeOnnxPredictorV2,
    ):
        build_cpu_onnx_predictor(weights_dir=tmp_path)

    assert captured["board_path"] == str(board_onnx)
    assert captured["providers"] == list(CPU_ONLY_PROVIDERS)
    assert captured["providers"] == ["CPUExecutionProvider"]
    assert captured["locator_path"] is None


def test_board_recognizer_converts_bgr_to_rgb_for_onnx() -> None:
    seen_pixels: list[tuple[int, int, int]] = []

    class FakePredictor:
        def predict(self, pil_img: Any, box: list[int] | None = None) -> dict[str, Any]:
            assert box == [0, 0, 8, 8]
            seen_pixels.append(pil_img.getpixel((0, 0)))
            return {"fen": chess.STARTING_BOARD_FEN, "confidence": 0.99}

    bgr = np.zeros((8, 8, 3), dtype=np.uint8)
    bgr[:, :] = (10, 20, 200)  # B=10, G=20, R=200

    recognizer = BoardRecognizer(orientation="white")
    recognizer._predictor = FakePredictor()
    upd = recognizer.recognize(
        BoardFrame(image_bgr=bgr, timestamp_ms=10.0, rect=BoardRect(0, 0, 8, 8))
    )
    assert upd is not None
    assert seen_pixels == [(200, 20, 10)]  # R=200, G=20, B=10


def test_tracker_flip_turn_toggles_side_to_move() -> None:
    tracker = PositionTracker(orientation="white")
    assert tracker.flip_turn() is None

    u0 = tracker.update(chess.STARTING_BOARD_FEN, timestamp_ms=10.0)
    assert u0 is not None and " w " in u0.fen

    flipped = tracker.flip_turn(timestamp_ms=20.0)
    assert flipped is not None
    assert " b " in flipped.fen
    assert flipped.board_fen == chess.STARTING_BOARD_FEN


def test_board_recognizer_auto_detects_orientation() -> None:
    recognizer = BoardRecognizer(
        orientation="white",
        auto_orientation=True,
        predict_fn=lambda _img: {
            "fen": chess.STARTING_BOARD_FEN,
            "confidence": 0.96,
            "orientation": "black",
            "orientation_confidence": 0.95,
        },
    )
    upd = recognizer.recognize(_dummy_frame(100.0))
    assert upd is not None
    assert upd.orientation == "black"
    assert recognizer.orientation == "black"


def test_tracker_auto_corrects_opposite_turn_midgame() -> None:
    # Seed a midgame position with WRONG turn (White to move when Black actually moves next).
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    tracker = PositionTracker(orientation="black")
    tracker._board = board.copy()

    # Black plays ...Nf6 instead of White moving!
    actual = board.copy()
    actual.turn = chess.BLACK
    actual.push_uci("g8f6")

    upd = tracker.update(actual.board_fen(), timestamp_ms=50.0)
    assert upd is not None
    assert upd.last_move_uci == "g8f6"
    assert " w " in upd.fen


def test_tracker_handles_2ply_premove_sequence() -> None:
    tracker = PositionTracker(orientation="white")
    tracker.update(chess.STARTING_BOARD_FEN, timestamp_ms=10.0)

    # Both White (e2e4) and Black (e7e5) happened between settled captures.
    after_two = chess.Board()
    after_two.push_uci("e2e4")
    after_two.push_uci("e7e5")

    upd = tracker.update(after_two.board_fen(), timestamp_ms=120.0)
    assert upd is not None
    assert upd.last_move_uci == "e7e5"
    assert upd.transition_moves == ("e2e4", "e7e5")
    assert " w " in upd.fen
    assert "KQkq" in upd.fen


def test_auto_detect_board_translates_monitor_offset_and_uses_cpu_locator() -> None:
    class FakeMSS:
        def __init__(self) -> None:
            self.monitors = [
                {"left": 0, "top": 0, "width": 3840, "height": 1080},
                {"left": 0, "top": 0, "width": 1920, "height": 1080},
                {"left": 1920, "top": 0, "width": 1920, "height": 1080},
            ]
            self.grabbed: dict[str, int] | None = None

        def grab(self, mon: dict[str, int]) -> np.ndarray:
            self.grabbed = mon
            return np.zeros((mon["height"], mon["width"], 4), dtype=np.uint8)

        def __enter__(self) -> "FakeMSS":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    class FakeLocator:
        def __init__(self) -> None:
            self.loc = object()

        def locate(self, imgs: list[Any]) -> list[list[list[float]]]:
            assert len(imgs) == 1
            return [[[200.0, 150.0], [840.0, 150.0], [840.0, 790.0], [200.0, 790.0]]]

    fake_sct = FakeMSS()
    captured_kwargs: dict[str, Any] = {}

    def fake_build(weights_dir: Any = None, *, use_locator: bool = False, **_kw: Any) -> Any:
        captured_kwargs["weights_dir"] = weights_dir
        captured_kwargs["use_locator"] = use_locator
        return FakeLocator()

    with patch("src.recognizer.build_cpu_onnx_predictor", fake_build):
        rect = auto_detect_board(
            cursor_physical_pos=(2500, 400),
            dpi_scale=1.25,
            mss_factory=lambda: fake_sct,
        )

    assert captured_kwargs["use_locator"] is True
    assert fake_sct.grabbed == {"left": 1920, "top": 0, "width": 1920, "height": 1080}
    assert rect == BoardRect(left=2120, top=150, width=640, height=640, dpi_scale=1.25)


def test_auto_detect_board_rejects_tiny_or_non_square_boxes() -> None:
    class FakeMSS:
        def __init__(self) -> None:
            self.monitors = [
                {"left": 0, "top": 0, "width": 1920, "height": 1080},
                {"left": 0, "top": 0, "width": 1920, "height": 1080},
            ]

        def grab(self, mon: dict[str, int]) -> np.ndarray:
            return np.zeros((mon["height"], mon["width"], 4), dtype=np.uint8)

        def __enter__(self) -> "FakeMSS":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    class BadLocator:
        def __init__(self, quad: list[list[float]]) -> None:
            self.loc = object()
            self._quad = quad

        def locate(self, _imgs: list[Any]) -> list[list[list[float]]]:
            return [self._quad]

    # Too small (50x50 < 120)
    assert (
        auto_detect_board(
            predictor=BadLocator([[10, 10], [60, 10], [60, 60], [10, 60]]),
            mss_factory=FakeMSS,
        )
        is None
    )
    # Too wide / non-square (600x200)
    assert (
        auto_detect_board(
            predictor=BadLocator([[10, 10], [610, 10], [610, 210], [10, 210]]),
            mss_factory=FakeMSS,
        )
        is None
    )


def test_tracker_rejects_impossible_piece_counts() -> None:
    tracker = PositionTracker(orientation="white")
    tracker.update(chess.STARTING_BOARD_FEN, timestamp_ms=10.0)

    # Impossible: 8 white pawns + 3 white rooks (cannot happen via legal promotions).
    glitch = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RRBQKBNR"
    assert tracker.update(glitch, timestamp_ms=20.0) is None
    assert tracker.current_board is not None
    assert tracker.current_board.board_fen() == chess.STARTING_BOARD_FEN


def test_tracker_jump_confirmation_and_min_confidence() -> None:
    tracker = PositionTracker(
        orientation="white",
        jump_confirm_frames=2,
        min_confidence=0.60,
    )
    tracker.update(chess.STARTING_BOARD_FEN, confidence=0.99, timestamp_ms=10.0)

    # Low-confidence reading ignored completely.
    b_e4 = chess.Board()
    b_e4.push_uci("e2e4")
    assert tracker.update(b_e4.board_fen(), confidence=0.40, timestamp_ms=20.0) is None

    # Valid arbitrary jump held on first frame, accepted on second confirming frame.
    mid = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R"
    assert tracker.update(mid, confidence=0.95, timestamp_ms=30.0) is None
    assert tracker.has_pending_jump is True
    assert tracker.current_board is not None
    assert tracker.current_board.board_fen() == chess.STARTING_BOARD_FEN

    confirmed = tracker.update(mid, confidence=0.95, timestamp_ms=160.0)
    assert confirmed is not None
    assert tracker.has_pending_jump is False
    assert confirmed.board_fen == mid
    # Castling rights inferred plausibly on mid-game attach (both sides have R+K+R on home squares).
    assert " KQkq " in confirmed.fen


def test_tracker_midgame_attach_infers_no_castling_when_kings_moved() -> None:
    tracker = PositionTracker(orientation="white")
    fen_moved = "r4rk1/ppp2ppp/2n5/3p4/3P4/2N5/PPP2PPP/R4RK1"
    upd = tracker.update(fen_moved, timestamp_ms=10.0)
    assert upd is not None
    assert " - " in upd.fen


def test_board_recognizer_locks_orientation_midgame_and_allows_reset() -> None:
    b_e4 = chess.Board()
    b_e4.push_uci("e2e4")
    preds = iter(
        [
            {
                "fen": chess.STARTING_BOARD_FEN,
                "confidence": 0.99,
                "orientation": "white",
                "orientation_confidence": 0.96,
            },
            # Mid-game orientation flip noise must be ignored.
            {
                "fen": b_e4.board_fen(),
                "confidence": 0.98,
                "orientation": "black",
                "orientation_confidence": 0.88,
            },
            # New game reset to starting board with high confidence allows flip.
            {
                "fen": chess.STARTING_BOARD_FEN,
                "confidence": 0.99,
                "orientation": "black",
                "orientation_confidence": 0.95,
            },
        ]
    )
    recognizer = BoardRecognizer(
        orientation="white",
        auto_orientation=True,
        predict_fn=lambda _img: next(preds),
    )

    u1 = recognizer.recognize(_dummy_frame(10.0))
    assert u1 is not None and u1.orientation == "white"

    u2 = recognizer.recognize(_dummy_frame(20.0))
    assert u2 is not None and u2.orientation == "white"
    assert recognizer.orientation == "white"

    u3 = recognizer.recognize(_dummy_frame(30.0))
    assert u3 is not None and u3.orientation == "black"
    assert recognizer.orientation == "black"

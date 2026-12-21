"""Unit tests for ScreenCapturer and FrameDebouncer (Milestone 2)."""

from __future__ import annotations

import numpy as np
import pytest

from src.capture import CaptureLoop, FrameDebouncer, ScreenCapturer
from src.models import BoardFrame, BoardRect, CaptureConfig


def _solid_frame(value: int, size: int = 32) -> np.ndarray:
    return np.full((size, size, 3), value, dtype=np.uint8)


def test_debouncer_requires_two_stable_frames_over_80ms() -> None:
    rect = BoardRect(0, 0, 32, 32)
    deb = FrameDebouncer(
        stable_frames_required=2,
        stable_window_ms=80.0,
        change_threshold=2.5,
    )

    f_board_1 = _solid_frame(100)
    # First frame records baseline, never emits immediately.
    assert deb.push(f_board_1, rect, timestamp_ms=0.0) is None
    # Stable frame too soon (only 40 ms elapsed) -> must NOT emit.
    assert deb.push(f_board_1, rect, timestamp_ms=40.0) is None
    # Stable frame after >= 80 ms elapsed -> emits!
    emitted = deb.push(f_board_1, rect, timestamp_ms=90.0)
    assert emitted is not None
    assert isinstance(emitted, BoardFrame)
    assert emitted.rect == rect

    # Subsequent identical static frames must NOT re-emit.
    assert deb.push(f_board_1, rect, timestamp_ms=150.0) is None
    assert deb.push(f_board_1, rect, timestamp_ms=300.0) is None


def test_debouncer_rejects_rapid_animation_frames() -> None:
    rect = BoardRect(0, 0, 32, 32)
    deb = FrameDebouncer(
        stable_frames_required=2,
        stable_window_ms=80.0,
        change_threshold=2.5,
    )

    base = _solid_frame(50)
    assert deb.push(base, rect, timestamp_ms=0.0) is None
    assert deb.push(base, rect, timestamp_ms=100.0) is not None

    # Animate across 3 frames with deltas >= threshold.
    assert deb.push(_solid_frame(80), rect, timestamp_ms=150.0) is None
    assert deb.push(_solid_frame(110), rect, timestamp_ms=200.0) is None
    assert deb.push(_solid_frame(140), rect, timestamp_ms=250.0) is None

    # First matching frame at 290 ms is only 40 ms after 250 ms -> still debounced.
    settled = _solid_frame(140)
    assert deb.push(settled, rect, timestamp_ms=290.0) is None
    # Second stable check at 340 ms (>= 80 ms since 250 ms) -> emits.
    out = deb.push(settled, rect, timestamp_ms=340.0)
    assert out is not None
    assert int(out.image_bgr[0, 0, 0]) == 140


def test_debouncer_suppresses_return_to_same_emitted_board() -> None:
    rect = BoardRect(0, 0, 16, 16)
    deb = FrameDebouncer(
        stable_frames_required=2,
        stable_window_ms=80.0,
        change_threshold=2.5,
    )
    a = _solid_frame(20, size=16)
    b = _solid_frame(200, size=16)

    assert deb.push(a, rect, timestamp_ms=0.0) is None
    assert deb.push(a, rect, timestamp_ms=100.0) is not None
    # Brief flicker to b, then back to a (e.g., cursor/hover highlight).
    assert deb.push(b, rect, timestamp_ms=150.0) is None
    assert deb.push(a, rect, timestamp_ms=200.0) is None
    assert deb.push(a, rect, timestamp_ms=300.0) is None


def test_screen_capturer_reuses_single_mss_instance() -> None:
    created = 0
    closed = 0

    class FakeMSS:
        def __init__(self) -> None:
            nonlocal created
            created += 1
            self.grabs: list[dict[str, int]] = []

        def grab(self, monitor: dict[str, int]) -> np.ndarray:
            self.grabs.append(monitor)
            # BGRA output from mss
            return np.full(
                (monitor["height"], monitor["width"], 4), 123, dtype=np.uint8
            )

        def close(self) -> None:
            nonlocal closed
            closed += 1

    capturer = ScreenCapturer(mss_factory=FakeMSS)
    rect = BoardRect(10, 20, 64, 64)
    img1 = capturer.grab_board(rect)
    img2 = capturer.grab_board(rect)

    assert created == 1
    assert img1.shape == (64, 64, 3)
    assert img2.shape == (64, 64, 3)
    assert img1.dtype == np.uint8
    capturer.close()
    assert closed == 1


def test_capture_loop_respects_pause_and_emits_callback() -> None:
    frames = [_solid_frame(10), _solid_frame(10)]
    timestamps = iter([0.0, 120.0])
    emitted: list[BoardFrame] = []

    capturer = ScreenCapturer(capture_fn=lambda _rect: frames.pop(0))
    loop = CaptureLoop(
        BoardRect(0, 0, 32, 32),
        CaptureConfig(fps=15, stable_frames_required=2, stable_window_ms=80.0),
        on_frame=emitted.append,
        capturer=capturer,
        clock_ms=lambda: next(timestamps),
    )
    loop.set_paused(True)
    assert loop.step() is None
    assert len(frames) == 2

    loop.set_paused(False)
    assert loop.step() is None
    out = loop.step()
    assert out is not None
    assert len(emitted) == 1


def test_capture_loop_suppress_for_skips_ticks_then_resumes() -> None:
    calls = 0
    now = {"t": 0.0}

    def grab(_rect: BoardRect) -> np.ndarray:
        nonlocal calls
        calls += 1
        return _solid_frame(50)

    capturer = ScreenCapturer(capture_fn=grab)
    loop = CaptureLoop(
        BoardRect(0, 0, 32, 32),
        CaptureConfig(fps=15, stable_frames_required=2, stable_window_ms=80.0),
        on_frame=lambda _f: None,
        capturer=capturer,
        clock_ms=lambda: now["t"],
    )

    loop.suppress_for(150.0)
    assert loop.step() is None
    assert calls == 0

    now["t"] = 100.0
    assert loop.step() is None
    assert calls == 0

    now["t"] = 160.0
    assert loop.step() is None  # baseline frame captured after suppression ends
    assert calls == 1

    now["t"] = 250.0
    out = loop.step()
    assert out is not None
    assert calls == 2


def _paint_square(img: np.ndarray, row: int, col: int, value: int) -> None:
    sq_h = img.shape[0] // 8
    sq_w = img.shape[1] // 8
    img[row * sq_h : (row + 1) * sq_h, col * sq_w : (col + 1) * sq_w] = value


def test_debouncer_detects_single_pawn_move_with_low_whole_board_diff() -> None:
    rect = BoardRect(0, 0, 256, 256)
    deb = FrameDebouncer(
        stable_frames_required=2,
        stable_window_ms=80.0,
        change_threshold=2.5,
        single_square_threshold=8.0,
        multi_square_threshold=5.0,
    )
    base = np.full((256, 256, 3), 120, dtype=np.uint8)
    assert deb.push(base, rect, timestamp_ms=0.0) is None
    assert deb.push(base, rect, timestamp_ms=100.0) is not None

    # Simulate a single pawn move changing only 2 of 64 squares (e2 and e4) by +18.
    # Whole-board mean diff is only 18 * (2 / 64) = 0.5625 (well below old 2.5 threshold).
    moved = base.copy()
    _paint_square(moved, 6, 4, 138)
    _paint_square(moved, 4, 4, 138)
    whole_board_mean = float(np.mean(np.abs(moved.astype(np.float32) - base.astype(np.float32))))
    assert whole_board_mean < 1.0

    # First changed frame resets stability window.
    assert deb.push(moved, rect, timestamp_ms=150.0) is None
    # Too soon (< 80 ms) -> still debouncing.
    assert deb.push(moved, rect, timestamp_ms=190.0) is None
    # Stable for >= 80 ms -> reliably emits!
    emitted = deb.push(moved, rect, timestamp_ms=240.0)
    assert emitted is not None
    assert emitted.rect == rect


def test_debouncer_triggers_when_two_squares_exceed_multi_threshold() -> None:
    rect = BoardRect(0, 0, 256, 256)
    deb = FrameDebouncer(
        stable_frames_required=2,
        stable_window_ms=80.0,
        change_threshold=2.5,
        single_square_threshold=8.0,
        multi_square_threshold=5.0,
    )
    base = np.full((256, 256, 3), 100, dtype=np.uint8)
    assert deb.push(base, rect, timestamp_ms=0.0) is None
    assert deb.push(base, rect, timestamp_ms=100.0) is not None

    # Two squares change by +6.0 (>= 5.0 multi threshold, < 8.0 single threshold).
    moved = base.copy()
    _paint_square(moved, 6, 4, 106)
    _paint_square(moved, 4, 4, 106)
    assert deb.push(moved, rect, timestamp_ms=150.0) is None
    assert deb.push(moved, rect, timestamp_ms=250.0) is not None


def test_debouncer_ignores_minor_single_square_flicker_and_global_noise() -> None:
    rect = BoardRect(0, 0, 256, 256)
    deb = FrameDebouncer(
        stable_frames_required=2,
        stable_window_ms=80.0,
        change_threshold=2.5,
        single_square_threshold=8.0,
        multi_square_threshold=5.0,
    )
    base = np.full((256, 256, 3), 100, dtype=np.uint8)
    assert deb.push(base, rect, timestamp_ms=0.0) is None
    assert deb.push(base, rect, timestamp_ms=100.0) is not None

    # Single square subtle flicker (+4.0): below both 5.0 and 8.0.
    flicker = base.copy()
    _paint_square(flicker, 3, 3, 104)
    assert deb.push(flicker, rect, timestamp_ms=150.0) is None
    assert deb.push(flicker, rect, timestamp_ms=250.0) is None

    # Global tiny compression noise (+1): below all thresholds.
    noisy = np.full((256, 256, 3), 101, dtype=np.uint8)
    assert deb.push(noisy, rect, timestamp_ms=300.0) is None
    assert deb.push(noisy, rect, timestamp_ms=420.0) is None


def test_debouncer_waits_for_per_square_animation_to_settle() -> None:
    rect = BoardRect(0, 0, 256, 256)
    deb = FrameDebouncer(
        stable_frames_required=2,
        stable_window_ms=80.0,
        change_threshold=2.5,
        single_square_threshold=8.0,
        multi_square_threshold=5.0,
    )
    base = np.full((256, 256, 3), 80, dtype=np.uint8)
    assert deb.push(base, rect, timestamp_ms=0.0) is None
    assert deb.push(base, rect, timestamp_ms=100.0) is not None

    # Moving piece passes through squares every 30 ms.
    for idx, step_col in enumerate((1, 2, 3)):
        f = base.copy()
        _paint_square(f, 6, step_col, 140)
        assert deb.push(f, rect, timestamp_ms=130.0 + idx * 30.0) is None

    final_pos = base.copy()
    _paint_square(final_pos, 6, 4, 140)
    assert deb.push(final_pos, rect, timestamp_ms=220.0) is None
    assert deb.push(final_pos, rect, timestamp_ms=260.0) is None  # only 40 ms elapsed
    assert deb.push(final_pos, rect, timestamp_ms=310.0) is not None  # >= 80 ms elapsed


def test_capture_loop_force_capture_emits_even_when_paused_or_unchanged() -> None:
    img = _solid_frame(77, size=64)
    now = {"t": 0.0}
    emitted: list[BoardFrame] = []

    capturer = ScreenCapturer(capture_fn=lambda _rect: img)
    loop = CaptureLoop(
        BoardRect(0, 0, 64, 64),
        CaptureConfig(fps=30, stable_frames_required=2, stable_window_ms=80.0),
        on_frame=emitted.append,
        capturer=capturer,
        clock_ms=lambda: now["t"],
    )

    assert loop.step() is None
    now["t"] = 100.0
    assert loop.step() is not None
    assert len(emitted) == 1

    # Unchanged frame normally does not re-emit.
    now["t"] = 200.0
    assert loop.step() is None
    assert len(emitted) == 1

    # force_capture() bypasses both pause and unchanged-frame suppression.
    loop.set_paused(True)
    loop.force_capture()
    now["t"] = 220.0
    forced = loop.step()
    assert forced is not None
    assert len(emitted) == 2

    # Subsequent tick while still paused does not capture again.
    now["t"] = 320.0
    assert loop.step() is None
    assert len(emitted) == 2

"""Screen capture and animation debouncer for ChessLens."""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable

import numpy as np
from mss import MSS

from src.models import BoardFrame, BoardRect, CaptureConfig

logger = logging.getLogger(__name__)


def _downsample_for_diff(frame: np.ndarray) -> np.ndarray:
    """Create a compact contiguous thumbnail suitable for fast 8x8 per-square diffing."""
    h, w = frame.shape[:2]
    if h < 8 or w < 8:
        return frame.copy()
    sub = frame[::4, ::4] if (h >= 64 and w >= 64) else frame
    h8 = (sub.shape[0] // 8) * 8
    w8 = (sub.shape[1] // 8) * 8
    return np.ascontiguousarray(sub[:h8, :w8])


def _square_deltas_from_thumbs(
    thumb_a: np.ndarray, thumb_b: np.ndarray
) -> np.ndarray:
    """Compute an (8, 8) float32 grid of per-square mean abs diffs from thumbnails."""
    if thumb_a.shape != thumb_b.shape:
        return np.full((8, 8), float("inf"), dtype=np.float32)

    h, w = thumb_a.shape[:2]
    if h < 8 or w < 8:
        val = float(
            np.mean(np.abs(thumb_a.astype(np.int16) - thumb_b.astype(np.int16)))
        )
        return np.full((8, 8), val, dtype=np.float32)

    diff = np.abs(thumb_a.astype(np.int16) - thumb_b.astype(np.int16))
    th = h // 8
    tw = w // 8
    if diff.ndim == 3:
        grid = diff.reshape(8, th, 8, tw, diff.shape[2]).mean(axis=(1, 3, 4))
    else:
        grid = diff.reshape(8, th, 8, tw).mean(axis=(1, 3))
    return grid.astype(np.float32, copy=False)


def compute_square_deltas(frame_a: np.ndarray, frame_b: np.ndarray) -> np.ndarray:
    """Compute an (8, 8) float32 grid of per-square mean absolute pixel diffs."""
    if frame_a.shape != frame_b.shape:
        return np.full((8, 8), float("inf"), dtype=np.float32)
    return _square_deltas_from_thumbs(
        _downsample_for_diff(frame_a), _downsample_for_diff(frame_b)
    )


def compute_frame_delta(frame_a: np.ndarray, frame_b: np.ndarray) -> float:
    """Compute max per-square mean absolute pixel difference between two frames."""
    return float(np.max(compute_square_deltas(frame_a, frame_b)))


class FrameDebouncer:
    """Requires consecutive stable frames over a minimum time window before emitting.

    Uses 8x8 per-square diffing against the last emitted frame so subtle single-pawn
    moves reliably trigger recognition while transient animations settle cleanly.
    """

    def __init__(
        self,
        *,
        stable_frames_required: int = 2,
        stable_window_ms: float = 80.0,
        change_threshold: float = 2.5,
        single_square_threshold: float = 8.0,
        multi_square_threshold: float = 5.0,
        multi_square_min_count: int = 2,
    ) -> None:
        if stable_frames_required < 2:
            raise ValueError("stable_frames_required must be >= 2.")
        self.stable_frames_required = int(stable_frames_required)
        self.stable_window_ms = float(stable_window_ms)
        self.change_threshold = float(change_threshold)
        self.single_square_threshold = float(single_square_threshold)
        self.multi_square_threshold = float(multi_square_threshold)
        self.multi_square_min_count = int(multi_square_min_count)

        self._prev_thumb: np.ndarray | None = None
        self._prev_shape: tuple[int, ...] | None = None
        self._last_emitted_thumb: np.ndarray | None = None
        self._last_emitted_shape: tuple[int, ...] | None = None
        self._pending_change: bool = False
        self._stable_count: int = 0
        self._stable_since_ms: float | None = None

    @property
    def is_settling(self) -> bool:
        """True while a detected board change is still stabilizing."""
        return self._pending_change

    def reset(self) -> None:
        """Reset debouncer state (e.g., after board recalibration)."""
        self._prev_thumb = None
        self._prev_shape = None
        self._last_emitted_thumb = None
        self._last_emitted_shape = None
        self._pending_change = False
        self._stable_count = 0
        self._stable_since_ms = None

    def mark_emitted(self, image_bgr: np.ndarray) -> None:
        """Synchronize debouncer state after an externally forced frame emit."""
        thumb = _downsample_for_diff(image_bgr)
        self._prev_thumb = thumb
        self._prev_shape = image_bgr.shape
        self._last_emitted_thumb = thumb
        self._last_emitted_shape = image_bgr.shape
        self._pending_change = False
        self._stable_count = 0
        self._stable_since_ms = None

    def _has_board_changed_thumbs(
        self,
        thumb: np.ndarray,
        shape: tuple[int, ...],
        ref_thumb: np.ndarray,
        ref_shape: tuple[int, ...] | None,
    ) -> tuple[bool, float]:
        if ref_shape is not None and shape != ref_shape:
            return True, float("inf")
        deltas = _square_deltas_from_thumbs(thumb, ref_thumb)
        max_delta = float(np.max(deltas))
        changed_count = int(np.sum(deltas >= self.multi_square_threshold))
        changed = (
            max_delta >= self.single_square_threshold
            or changed_count >= self.multi_square_min_count
        )
        return changed, max_delta

    def push(
        self,
        image_bgr: np.ndarray,
        rect: BoardRect,
        timestamp_ms: float | None = None,
    ) -> BoardFrame | None:
        """Feed a new captured BGR frame; return a BoardFrame only once settled."""
        now_ms = time.monotonic() * 1000.0 if timestamp_ms is None else float(timestamp_ms)
        thumb = _downsample_for_diff(image_bgr)
        shape = image_bgr.shape

        if self._prev_thumb is None:
            self._prev_thumb = thumb
            self._prev_shape = shape
            self._pending_change = True
            self._stable_count = 1
            self._stable_since_ms = now_ms
            return None

        if self._prev_shape is not None and shape != self._prev_shape:
            max_step_delta = float("inf")
        else:
            step_deltas = _square_deltas_from_thumbs(thumb, self._prev_thumb)
            max_step_delta = float(np.max(step_deltas))
        self._prev_thumb = thumb
        self._prev_shape = shape

        if max_step_delta >= self.change_threshold:
            # Frame is still moving / animating; wait for it to settle.
            self._pending_change = True
            self._stable_count = 1
            self._stable_since_ms = now_ms
            return None

        # Frame is stable relative to the immediately preceding frame.
        if not self._pending_change:
            if self._last_emitted_thumb is not None:
                changed, _ = self._has_board_changed_thumbs(
                    thumb, shape, self._last_emitted_thumb, self._last_emitted_shape
                )
                if changed:
                    # Slow fade transition accumulated past threshold without a big jump.
                    self._pending_change = True
                    self._stable_count = 1
                    self._stable_since_ms = now_ms
            return None

        self._stable_count += 1
        if self._stable_since_ms is None:
            self._stable_since_ms = now_ms
        elapsed_ms = now_ms - self._stable_since_ms

        if (
            self._stable_count >= self.stable_frames_required
            and elapsed_ms >= self.stable_window_ms
        ):
            # Avoid re-emitting if the settled board matches the last emitted board.
            if self._last_emitted_thumb is not None:
                changed, _ = self._has_board_changed_thumbs(
                    thumb, shape, self._last_emitted_thumb, self._last_emitted_shape
                )
                if not changed:
                    self._pending_change = False
                    return None

            self._last_emitted_thumb = thumb
            self._last_emitted_shape = shape
            self._pending_change = False
            return BoardFrame(
                image_bgr=image_bgr.copy(),
                timestamp_ms=now_ms,
                rect=rect,
                frame_delta=max_step_delta,
            )

        return None


CaptureFn = Callable[[BoardRect], np.ndarray]


class ScreenCapturer:
    """Reuses a single mss.MSS instance for low-overhead screen region capture."""

    def __init__(
        self,
        *,
        mss_factory: Callable[[], MSS] = MSS,
        capture_fn: CaptureFn | None = None,
    ) -> None:
        self._mss_factory = mss_factory
        self._capture_fn = capture_fn
        self._sct: MSS | None = None

    def _ensure_mss(self) -> MSS:
        if self._sct is None:
            self._sct = self._mss_factory()
        return self._sct

    def grab_board(self, rect: BoardRect) -> np.ndarray:
        """Capture rect and return an HxWx3 uint8 BGR numpy array."""
        if not rect.is_valid():
            raise ValueError(f"Invalid board rect: {rect}")
        if self._capture_fn is not None:
            return self._capture_fn(rect)

        sct = self._ensure_mss()
        raw = sct.grab(rect.to_mss_monitor())
        arr = np.asarray(raw, dtype=np.uint8)
        # mss returns BGRA on Windows/macOS/X11; drop alpha channel to get BGR.
        return np.ascontiguousarray(arr[:, :, :3])

    def close(self) -> None:
        if self._sct is not None:
            try:
                self._sct.close()
            except Exception:
                pass
            self._sct = None

    def __enter__(self) -> "ScreenCapturer":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


class CaptureLoop:
    """Polling capture loop suitable for running inside a worker QThread."""

    def __init__(
        self,
        rect: BoardRect,
        config: CaptureConfig,
        on_frame: Callable[[BoardFrame], None],
        *,
        capturer: ScreenCapturer | None = None,
        clock_ms: Callable[[], float] | None = None,
    ) -> None:
        self.rect = rect
        self.config = config
        self._on_frame = on_frame
        self._capturer = capturer or ScreenCapturer()
        self._owns_capturer = capturer is None
        self._clock_ms = clock_ms or (lambda: time.monotonic() * 1000.0)
        self._debouncer = FrameDebouncer(
            stable_frames_required=config.stable_frames_required,
            stable_window_ms=config.stable_window_ms,
            change_threshold=config.change_threshold,
            single_square_threshold=config.single_square_threshold,
            multi_square_threshold=config.multi_square_threshold,
        )
        self._stop_event = threading.Event()
        self._force_event = threading.Event()
        self._wake_event = threading.Event()
        self._paused = False
        self._suppress_until_ms: float = 0.0
        self._suppress_lock = threading.Lock()
        self._last_active_mono: float = time.monotonic()

    def set_rect(self, rect: BoardRect) -> None:
        self.rect = rect
        self._debouncer.reset()
        self._last_active_mono = time.monotonic()
        self._wake_event.set()

    def set_paused(self, paused: bool) -> None:
        self._paused = paused
        if not paused:
            self._last_active_mono = time.monotonic()
            self._wake_event.set()

    def force_capture(self) -> None:
        """Request an immediate single-frame capture & emit on the next tick."""
        self._force_event.set()
        self._last_active_mono = time.monotonic()
        self._wake_event.set()

    def suppress_for(self, duration_ms: float) -> None:
        """Temporarily skip captures (used as fallback when WDA exclusion fails)."""
        deadline = self._clock_ms() + max(0.0, float(duration_ms))
        with self._suppress_lock:
            if deadline > self._suppress_until_ms:
                self._suppress_until_ms = deadline

    def _is_suppressed(self, now_ms: float) -> bool:
        with self._suppress_lock:
            return now_ms < self._suppress_until_ms

    def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()

    def step(self) -> BoardFrame | None:
        """Execute a single capture + debounce tick."""
        if self._force_event.is_set():
            self._force_event.clear()
            if not self.rect.is_valid():
                return None
            now_ms = self._clock_ms()
            image_bgr = self._capturer.grab_board(self.rect)
            self._debouncer.mark_emitted(image_bgr)
            frame = BoardFrame(
                image_bgr=image_bgr.copy(),
                timestamp_ms=now_ms,
                rect=self.rect,
                frame_delta=0.0,
            )
            self._on_frame(frame)
            return frame

        if self._paused or not self.rect.is_valid():
            return None
        now_ms = self._clock_ms()
        if self._is_suppressed(now_ms):
            return None
        image_bgr = self._capturer.grab_board(self.rect)
        frame = self._debouncer.push(
            image_bgr, self.rect, timestamp_ms=now_ms
        )
        if frame is not None:
            self._on_frame(frame)
        return frame

    def run(self) -> None:
        """Run adaptive polling loop until stop() is called."""
        active_interval = 1.0 / max(1, self.config.fps)
        idle_interval = 1.0 / max(1, min(self.config.fps, 25))
        try:
            while not self._stop_event.is_set():
                self._wake_event.clear()
                t0 = time.monotonic()
                try:
                    self.step()
                except Exception as exc:
                    logger.warning("Screen capture tick failed: %s", exc)
                if self._debouncer.is_settling:
                    self._last_active_mono = time.monotonic()
                elapsed = time.monotonic() - t0
                if self._paused and not self._force_event.is_set():
                    interval = 0.15
                elif (
                    self._debouncer.is_settling
                    or (time.monotonic() - self._last_active_mono) < 0.5
                ):
                    interval = active_interval
                else:
                    interval = idle_interval
                wait_time = max(0.0, interval - elapsed)
                self._wake_event.wait(wait_time)
        finally:
            if self._owns_capturer:
                self._capturer.close()

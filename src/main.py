"""ChessLens desktop entry point: QThread workers, overlay, hotkeys & system tray."""

from __future__ import annotations

import asyncio
import logging
from logging.handlers import RotatingFileHandler
import queue
import signal
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QColor,
    QCursor,
    QGuiApplication,
    QIcon,
    QPainter,
    QPixmap,
)
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

from src.calibrator import AutoDetectWorker, BoardCalibrator
from src.capture import CaptureLoop
from src.config import load_config, save_config
from src.controls import FloatingControlBar
from src.engine import SuperEngineOrchestrator
from src.hotkeys import HotkeyManager
from src.models import (
    ELO_PRESETS,
    AnalysisResult,
    AppConfig,
    BoardFrame,
    BoardRect,
    EngineStatus,
    PositionUpdate,
)
from src.overlay import BoardOverlay
from src.recognizer import BoardRecognizer
from src.recorder import GameRecorder

logger = logging.getLogger(__name__)


def configure_logging(log_path: str | Path = "chesslens.log") -> None:
    """Configure rotating file logging so pythonw/GUI runs never block on stdout."""
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        path,
        maxBytes=2 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    logging.basicConfig(
        level=logging.INFO,
        handlers=[handler],
        force=True,
    )
    # Keep network poll logs quiet so chesslens.log remains concise and readable.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def _build_tray_icon() -> QIcon:
    """Load assets/chesslens_logo.ico when present, else draw a built-in tray icon."""
    ico_path = Path("assets/chesslens_logo.ico")
    if ico_path.exists():
        icon = QIcon(str(ico_path))
        if not icon.isNull():
            return icon
    size = 64
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setBrush(QColor(15, 23, 42))
    painter.setPen(QColor(16, 185, 129))
    painter.drawRoundedRect(4, 4, size - 8, size - 8, 14, 14)

    # Stylized knight/lens cross glyph
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(16, 185, 129))
    painter.drawEllipse(16, 16, 32, 32)
    painter.setBrush(QColor(15, 23, 42))
    painter.drawEllipse(23, 23, 18, 18)
    painter.setBrush(QColor(139, 92, 246))
    painter.drawEllipse(28, 28, 8, 8)
    painter.end()
    return QIcon(pixmap)


class CaptureWorker(QThread):
    """Background worker owning the single reused mss.MSS capture loop."""

    frame_ready = Signal(object)  # BoardFrame

    def __init__(self, config: AppConfig, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._loop = CaptureLoop(
            rect=config.board_rect,
            config=config.capture,
            on_frame=self._emit_frame,
        )

    def _emit_frame(self, frame: BoardFrame) -> None:
        self.frame_ready.emit(frame)

    def set_rect(self, rect: BoardRect) -> None:
        self._loop.set_rect(rect)

    def set_paused(self, paused: bool) -> None:
        self._loop.set_paused(paused)

    def force_capture(self) -> None:
        self._loop.force_capture()

    def suppress_for(self, duration_ms: float) -> None:
        self._loop.suppress_for(duration_ms)

    def stop(self) -> None:
        self._loop.stop()

    def run(self) -> None:
        self._loop.run()


class RecognizerWorker(QThread):
    """Background worker running CPU-only ONNX board recognition + tracking."""

    position_ready = Signal(object)  # PositionUpdate
    recheck_requested = Signal()

    def __init__(self, orientation: str = "white", parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._queue: queue.Queue[BoardFrame | None] = queue.Queue(maxsize=1)
        self._recognizer = BoardRecognizer(
            orientation=orientation,
            jump_confirm_frames=2,
            min_confidence=0.55,
        )
        self._stop_flag = False
        self._command_queue: queue.Queue[tuple[str, Any]] = queue.Queue()

    def submit_frame(self, frame: BoardFrame) -> None:
        if self._stop_flag:
            return
        # Always keep the freshest settled frame and drop stale queued frames.
        try:
            self._queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self._queue.put_nowait(frame)
        except queue.Full:
            pass

    def set_orientation(self, orientation: str) -> None:
        self._command_queue.put(("orientation", orientation))
        self._wake()

    def flip_turn(self) -> None:
        self._command_queue.put(("flip_turn", None))
        self._wake()

    def reset_tracker(self) -> None:
        self._command_queue.put(("reset", None))
        self._wake()

    def stop(self) -> None:
        self._stop_flag = True
        self._wake()

    def _wake(self) -> None:
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass

    def _drain_commands(self) -> None:
        while True:
            try:
                cmd, arg = self._command_queue.get_nowait()
            except queue.Empty:
                break
            if cmd == "orientation":
                self._recognizer.set_orientation(str(arg))
            elif cmd == "flip_turn":
                upd = self._recognizer.tracker.flip_turn()
                if upd is not None:
                    self.position_ready.emit(upd)
            elif cmd == "reset":
                self._recognizer.tracker.reset()

    def run(self) -> None:
        # Pre-warm CPU ONNX board model in the background so the first move is instant.
        try:
            self._recognizer.warmup()
        except Exception as exc:
            logger.debug("Board recognizer warmup skipped: %s", exc)
        while not self._stop_flag:
            self._drain_commands()
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            self._drain_commands()
            if self._stop_flag or item is None:
                continue
            try:
                update = self._recognizer.recognize(item)
                if update is not None:
                    self.position_ready.emit(update)
                elif self._recognizer.tracker.has_pending_jump:
                    self.recheck_requested.emit()
            except Exception as exc:
                logger.warning("Board recognition failed: %s", exc)


class EngineWorker(QThread):
    """Background QThread running an asyncio loop for SuperEngineOrchestrator."""

    analysis_ready = Signal(object)  # AnalysisResult
    status_changed = Signal(object)  # EngineStatus

    def __init__(self, config: AppConfig, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._config = config
        self._loop: asyncio.AbstractEventLoop | None = None
        self._orchestrator: SuperEngineOrchestrator | None = None
        self._ready = False
        self._stop_requested = False
        self._last_fen: str | None = None
        self._last_orientation: str = config.orientation
        self._analysis_task: asyncio.Task[Any] | None = None

    def analyze_fen(self, fen: str, orientation: str = "white") -> None:
        self._last_fen = fen
        self._last_orientation = orientation
        loop = self._loop
        if loop is None or not self._ready or loop.is_closed():
            return
        asyncio.run_coroutine_threadsafe(self._run_analyze(fen, orientation), loop)

    def set_multipv(self, multipv: int) -> None:
        loop = self._loop
        if loop is None or not self._ready or loop.is_closed():
            return
        asyncio.run_coroutine_threadsafe(self._run_set_multipv(multipv), loop)

    def set_lc0_enabled(self, enabled: bool) -> None:
        loop = self._loop
        if loop is None or not self._ready or loop.is_closed():
            return
        asyncio.run_coroutine_threadsafe(self._run_set_lc0(enabled), loop)

    def set_target_elo(self, target_elo: int | None) -> None:
        loop = self._loop
        if loop is None or not self._ready or loop.is_closed():
            return
        asyncio.run_coroutine_threadsafe(self._run_set_target_elo(target_elo), loop)

    def set_show_threat(self, enabled: bool) -> None:
        loop = self._loop
        if loop is None or not self._ready or loop.is_closed():
            return
        asyncio.run_coroutine_threadsafe(self._run_set_show_threat(enabled), loop)

    def reset_eval_history(self) -> None:
        loop = self._loop
        if loop is None or not self._ready or loop.is_closed():
            return
        def _reset() -> None:
            if self._orchestrator is not None:
                self._orchestrator.reset_eval_history()
        try:
            loop.call_soon_threadsafe(_reset)
        except RuntimeError:
            pass

    def stop(self) -> None:
        self._stop_requested = True
        loop = self._loop
        if loop is not None and not loop.is_closed():
            def _cancel_and_stop() -> None:
                if self._orchestrator is not None:
                    self._orchestrator.cancel_active()
                loop.stop()

            try:
                loop.call_soon_threadsafe(_cancel_and_stop)
            except RuntimeError:
                pass

    async def _run_analyze(self, fen: str, orientation: str = "white") -> None:
        if self._orchestrator is None:
            return
        await self._orchestrator.analyze(
            fen,
            on_update=self.analysis_ready.emit,
            player_orientation=orientation,
        )

    async def _run_set_multipv(self, multipv: int) -> None:
        if self._orchestrator is None:
            return
        self._orchestrator.set_multipv(multipv)
        if self._last_fen:
            await self._orchestrator.analyze(
                self._last_fen,
                on_update=self.analysis_ready.emit,
                player_orientation=self._last_orientation,
            )

    async def _run_set_lc0(self, enabled: bool) -> None:
        if self._orchestrator is None:
            return
        status = await self._orchestrator.set_lc0_enabled(enabled)
        self.status_changed.emit(status)
        if self._last_fen:
            await self._orchestrator.analyze(
                self._last_fen,
                on_update=self.analysis_ready.emit,
                player_orientation=self._last_orientation,
            )

    async def _run_set_target_elo(self, target_elo: int | None) -> None:
        if self._orchestrator is None:
            return
        await self._orchestrator.set_target_elo(target_elo)
        if self._last_fen:
            await self._orchestrator.analyze(
                self._last_fen,
                on_update=self.analysis_ready.emit,
                player_orientation=self._last_orientation,
            )

    async def _run_set_show_threat(self, enabled: bool) -> None:
        if self._orchestrator is None:
            return
        self._orchestrator.set_show_threat(enabled)
        if self._last_fen:
            await self._orchestrator.analyze(
                self._last_fen,
                on_update=self.analysis_ready.emit,
                player_orientation=self._last_orientation,
            )

    def run(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        self._orchestrator = SuperEngineOrchestrator(self._config, cache_size=128)
        try:
            status = loop.run_until_complete(self._orchestrator.start())
            self._ready = True
            self.status_changed.emit(status)
            # Process any position that arrived while Stockfish/Lc0 were still booting.
            if self._last_fen and not self._stop_requested:
                loop.create_task(
                    self._run_analyze(self._last_fen, self._last_orientation)
                )
            if not self._stop_requested:
                loop.run_forever()
        except Exception as exc:
            logger.exception("EngineWorker crashed: %s", exc)
        finally:
            self._ready = False
            try:
                loop.run_until_complete(self._orchestrator.stop())
            except Exception:
                pass
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(
                    asyncio.gather(*pending, return_exceptions=True)
                )
            loop.close()
            self._loop = None


class _HotkeyBridge(QObject):
    """Marshals pynput thread callbacks safely onto the Qt GUI thread."""

    toggle_overlay = Signal()
    recalibrate = Signal()
    flip_turn = Signal()
    toggle_multipv = Signal()
    toggle_lc0 = Signal()
    toggle_threat = Signal()
    toggle_line = Signal()
    cycle_elo = Signal()
    toggle_max_plus = Signal()


class ChessLensApp(QObject):
    """Top-level controller wiring tray UI, overlay, hotkeys, and workers."""

    def __init__(self, app: QApplication, config_path: str | Path = "config.json") -> None:
        super().__init__(app)
        self._app = app
        self._config_path = Path(config_path)
        self._config = load_config(self._config_path)
        self._paused = False
        self._overlay_visible = True
        self._calibrator: BoardCalibrator | None = None
        self._auto_detector: AutoDetectWorker | None = None
        self._cached_locator: Any | None = None
        self._shutting_down = False
        self._recheck_timer = QTimer(self)
        self._recheck_timer.setSingleShot(True)
        self._recheck_timer.setInterval(130)
        self._recheck_timer.timeout.connect(self._on_recheck_timeout)

        # Create workers and game recorder
        self._capture = CaptureWorker(self._config, self)
        self._recognizer = RecognizerWorker(self._config.orientation, self)
        self._engine = EngineWorker(self._config, self)
        self._recorder = GameRecorder(games_dir="games")

        # Create click-through overlay with automatic capture-suppression fallback
        self._overlay = BoardOverlay(
            board_rect=self._config.board_rect,
            orientation=self._config.orientation,
            show_premove=self._config.show_premove,
            show_threat=self._config.show_threat,
            show_pv_line=self._config.show_pv_line,
            on_before_repaint=self._capture.suppress_for,
        )

        # Create compact floating control bar excluded from screen capture
        self._controls = FloatingControlBar()
        self._controls.set_target_elo(self._config.stockfish.target_elo)
        self._controls.set_show_threat(self._config.show_threat)
        self._controls.set_show_pv_line(self._config.show_pv_line)
        self._controls.auto_detect_clicked.connect(self.start_auto_detect)
        self._controls.select_area_clicked.connect(self.start_calibration)
        self._controls.scan_clicked.connect(self.force_scan)
        self._controls.flip_turn_clicked.connect(self.flip_turn)
        self._controls.elo_changed.connect(self.set_target_elo)
        self._controls.toggle_threat_clicked.connect(self.toggle_threat)
        self._controls.toggle_line_clicked.connect(self.toggle_pv_line)
        self._controls.toggle_overlay_clicked.connect(self.toggle_overlay)
        self._controls.toggle_pause_clicked.connect(self.toggle_pause)

        # Wire worker pipeline via Qt Signals
        self._capture.frame_ready.connect(
            self._recognizer.submit_frame, Qt.ConnectionType.QueuedConnection
        )
        self._capture.frame_ready.connect(
            self._on_frame_captured, Qt.ConnectionType.QueuedConnection
        )
        self._recognizer.position_ready.connect(
            self._on_position_ready, Qt.ConnectionType.QueuedConnection
        )
        self._recognizer.recheck_requested.connect(
            self._schedule_jump_recheck, Qt.ConnectionType.QueuedConnection
        )
        self._engine.analysis_ready.connect(
            self._on_analysis_ready, Qt.ConnectionType.QueuedConnection
        )
        self._engine.status_changed.connect(
            self._on_status_changed, Qt.ConnectionType.QueuedConnection
        )

        # Wire global hotkeys through queued bridge
        self._bridge = _HotkeyBridge(self)
        self._bridge.toggle_overlay.connect(
            self.toggle_overlay, Qt.ConnectionType.QueuedConnection
        )
        self._bridge.recalibrate.connect(
            self.start_calibration, Qt.ConnectionType.QueuedConnection
        )
        self._bridge.flip_turn.connect(
            self.flip_turn, Qt.ConnectionType.QueuedConnection
        )
        self._bridge.toggle_multipv.connect(
            self.toggle_multipv, Qt.ConnectionType.QueuedConnection
        )
        self._bridge.toggle_lc0.connect(
            self.toggle_lc0, Qt.ConnectionType.QueuedConnection
        )
        self._bridge.toggle_threat.connect(
            self.toggle_threat, Qt.ConnectionType.QueuedConnection
        )
        self._bridge.toggle_line.connect(
            self.toggle_pv_line, Qt.ConnectionType.QueuedConnection
        )
        self._bridge.cycle_elo.connect(
            self.cycle_elo, Qt.ConnectionType.QueuedConnection
        )
        self._bridge.toggle_max_plus.connect(
            self.toggle_max_plus, Qt.ConnectionType.QueuedConnection
        )
        self._hotkeys = HotkeyManager(
            on_toggle_overlay=self._bridge.toggle_overlay.emit,
            on_recalibrate=self._bridge.recalibrate.emit,
            on_flip_turn=self._bridge.flip_turn.emit,
            on_toggle_multipv=self._bridge.toggle_multipv.emit,
            on_toggle_lc0=self._bridge.toggle_lc0.emit,
            on_toggle_threat=self._bridge.toggle_threat.emit,
            on_toggle_line=self._bridge.toggle_line.emit,
            on_cycle_elo=self._bridge.cycle_elo.emit,
            on_toggle_max_plus=self._bridge.toggle_max_plus.emit,
        )

        # Build system tray UI
        self._setup_tray()

    def _setup_tray(self) -> None:
        self._tray = QSystemTrayIcon(_build_tray_icon(), self)
        self._tray.setToolTip("ChessLens — Initializing...")

        menu = QMenu()
        self._status_action = QAction("SF: Starting... | Lc0: Starting...", menu)
        self._status_action.setEnabled(False)
        menu.addAction(self._status_action)
        menu.addSeparator()

        self._pause_action = QAction("Pause Capture", menu)
        self._pause_action.triggered.connect(self.toggle_pause)
        menu.addAction(self._pause_action)

        self._overlay_action = QAction("Hide Overlay (Ctrl+Shift+H)", menu)
        self._overlay_action.triggered.connect(self.toggle_overlay)
        menu.addAction(self._overlay_action)

        auto_detect_action = QAction("Auto-Detect Board", menu)
        auto_detect_action.triggered.connect(self.start_auto_detect)
        menu.addAction(auto_detect_action)

        force_scan_action = QAction("Force Scan", menu)
        force_scan_action.triggered.connect(self.force_scan)
        menu.addAction(force_scan_action)

        recal_action = QAction("Select Area (Ctrl+Shift+R)", menu)
        recal_action.triggered.connect(self.start_calibration)
        menu.addAction(recal_action)

        flip_turn_action = QAction("Flip Turn (Ctrl+Shift+T)", menu)
        flip_turn_action.triggered.connect(self.flip_turn)
        menu.addAction(flip_turn_action)

        flip_side_action = QAction("Flip Board Orientation (W/B)", menu)
        flip_side_action.triggered.connect(self.flip_orientation)
        menu.addAction(flip_side_action)

        multipv_menu = menu.addMenu("MultiPV Lines (Ctrl+Shift+M)")
        self._multipv_group = QActionGroup(multipv_menu)
        self._multipv_group.setExclusive(True)
        self._multipv_actions: dict[int, QAction] = {}
        for pv_count in (1, 3, 5):
            act = QAction(f"{pv_count} line{'s' if pv_count > 1 else ''}", multipv_menu)
            act.setCheckable(True)
            act.setChecked(self._config.stockfish.multipv == pv_count)
            act.triggered.connect(
                lambda _checked=False, n=pv_count: self.set_multipv(n)
            )
            self._multipv_group.addAction(act)
            multipv_menu.addAction(act)
            self._multipv_actions[pv_count] = act

        elo_menu = menu.addMenu("Strength (Elo) (Ctrl+Shift+S)")
        self._elo_group = QActionGroup(elo_menu)
        self._elo_group.setExclusive(True)
        self._elo_actions: dict[int, QAction] = {}
        for elo in ELO_PRESETS:
            label = f"{elo} Elo (Max)" if elo == 2500 else f"{elo} Elo"
            act = QAction(label, elo_menu)
            act.setCheckable(True)
            act.setChecked(self._config.stockfish.target_elo == elo)
            act.triggered.connect(
                lambda _checked=False, val=elo: self.set_target_elo(val)
            )
            self._elo_group.addAction(act)
            elo_menu.addAction(act)
            self._elo_actions[elo] = act

        self._lc0_action = QAction("Use Lc0 GPU (Ctrl+Shift+L)", menu)
        self._lc0_action.setCheckable(True)
        self._lc0_action.setChecked(self._config.lc0.enabled)
        self._lc0_action.triggered.connect(self.toggle_lc0)
        menu.addAction(self._lc0_action)

        self._premove_action = QAction("Show Premove Arrow", menu)
        self._premove_action.setCheckable(True)
        self._premove_action.setChecked(self._config.show_premove)
        self._premove_action.triggered.connect(self.toggle_premove)
        menu.addAction(self._premove_action)

        self._threat_action = QAction("Opponent Threat Radar (Ctrl+Shift+E)", menu)
        self._threat_action.setCheckable(True)
        self._threat_action.setChecked(self._config.show_threat)
        self._threat_action.triggered.connect(self.toggle_threat)
        menu.addAction(self._threat_action)

        self._line_action = QAction("Continuation Line Preview (Ctrl+Shift+P)", menu)
        self._line_action.setCheckable(True)
        self._line_action.setChecked(self._config.show_pv_line)
        self._line_action.triggered.connect(self.toggle_pv_line)
        menu.addAction(self._line_action)

        menu.addSeparator()
        quit_action = QAction("Quit ChessLens", menu)
        quit_action.triggered.connect(self.shutdown)
        menu.addAction(quit_action)

        self._tray.setContextMenu(menu)
        self._tray.show()

    def start(self) -> None:
        self._overlay.show()
        self._controls.show()
        self._engine.start()
        self._recognizer.start()
        self._capture.start()
        self._hotkeys.start()

    def _save_config(self) -> None:
        try:
            save_config(self._config, self._config_path)
        except Exception as exc:
            logger.warning("Failed to save config.json: %s", exc)

    def _on_frame_captured(self, _frame: BoardFrame) -> None:
        if not self._paused:
            self._controls.set_status("scanning")

    def _on_position_ready(self, update: PositionUpdate) -> None:
        if update.orientation != self._overlay._orientation:
            self._config = replace(self._config, orientation=update.orientation)
            self._overlay.set_orientation(update.orientation)
        self._recorder.record_position(update)
        self._controls.set_status("thinking")
        self._engine.analyze_fen(update.fen, orientation=update.orientation)

    def _schedule_jump_recheck(self) -> None:
        if not self._paused and not self._recheck_timer.isActive():
            self._recheck_timer.start()

    def _on_recheck_timeout(self) -> None:
        if not self._paused and not self._shutting_down:
            self._capture.force_capture()

    def _on_analysis_ready(self, result: AnalysisResult) -> None:
        self._overlay.set_analysis(result)
        if result.is_final:
            self._recorder.record_analysis(result)
        detail = f"d{result.depth}" if result.depth > 0 else ""
        if self._paused:
            self._controls.set_status("paused")
        elif result.is_final:
            self._controls.set_status("idle", detail)
        else:
            self._controls.set_status("thinking", detail)

    def _on_status_changed(self, status: EngineStatus) -> None:
        sf_txt = "Ready" if status.stockfish_ready else "Missing"
        if status.lc0_ready:
            lc0_txt = "Ready"
        elif not self._config.lc0.enabled:
            lc0_txt = "Off"
        else:
            lc0_txt = "Unavailable"
        summary = f"SF: {sf_txt} | Lc0: {lc0_txt}"
        self._status_action.setText(summary)
        self._tray.setToolTip(f"ChessLens — {summary}")

    def toggle_pause(self) -> None:
        self._paused = not self._paused
        self._capture.set_paused(self._paused)
        self._pause_action.setText(
            "Resume Capture" if self._paused else "Pause Capture"
        )
        self._controls.set_paused(self._paused)

    def toggle_overlay(self) -> None:
        self._overlay_visible = not self._overlay_visible
        if self._overlay_visible:
            self._overlay.show()
            self._overlay_action.setText("Hide Overlay (Ctrl+Shift+H)")
        else:
            self._overlay.hide()
            self._overlay_action.setText("Show Overlay (Ctrl+Shift+H)")
        self._controls.set_overlay_visible(self._overlay_visible)

    def force_scan(self) -> None:
        """Reset position tracker and trigger an immediate single-frame capture."""
        self._controls.set_status("scanning")
        self._engine.reset_eval_history()
        self._recognizer.reset_tracker()
        self._capture.force_capture()

    def start_auto_detect(self) -> None:
        """Run CPU-only locator.onnx board detection in a background QThread."""
        if self._auto_detector is not None or self._calibrator is not None:
            return
        self._capture.set_paused(True)
        self._overlay.hide()
        self._controls.set_detecting(True)
        self._controls.set_status("scanning", "Finding...")

        cursor_pos = QCursor.pos()
        screen = QGuiApplication.screenAt(cursor_pos) or QGuiApplication.primaryScreen()
        dpi_scale = 1.0
        phys_cursor: tuple[int, int] | None = None
        if screen is not None:
            dpi_scale = float(screen.devicePixelRatio() or 1.0)
            geom = screen.geometry()
            phys_cursor = (
                round(geom.x() * dpi_scale + (cursor_pos.x() - geom.x()) * dpi_scale),
                round(geom.y() * dpi_scale + (cursor_pos.y() - geom.y()) * dpi_scale),
            )

        worker = AutoDetectWorker(
            cursor_physical_pos=phys_cursor,
            dpi_scale=dpi_scale,
            predictor=self._cached_locator,
            parent=self,
        )
        worker.locator_ready.connect(
            self._on_locator_ready, Qt.ConnectionType.QueuedConnection
        )
        worker.detected.connect(self._on_auto_detected, Qt.ConnectionType.QueuedConnection)
        worker.failed.connect(self._on_auto_detect_failed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(self._on_auto_detect_finished)
        self._auto_detector = worker
        worker.start()

    def _on_locator_ready(self, locator: Any) -> None:
        self._cached_locator = locator

    def _on_auto_detected(self, rect: BoardRect) -> None:
        logger.info("Auto-detected chessboard rect: %s", rect)
        self._controls.set_detecting(False)
        self._on_calibrated(rect)
        self._controls.set_status("scanning")
        self._capture.force_capture()

    def _on_auto_detect_failed(self, reason: str) -> None:
        logger.warning("Board auto-detection failed: %s", reason)
        self._controls.set_detecting(False)
        self._controls.set_status("error", "No board")
        if self._overlay_visible:
            self._overlay.show()
        if not self._paused:
            self._capture.set_paused(False)

    def _on_auto_detect_finished(self) -> None:
        if self._auto_detector is not None:
            worker = self._auto_detector
            self._auto_detector = None
            worker.deleteLater()

    def start_calibration(self) -> None:
        if self._calibrator is not None:
            return
        self._capture.set_paused(True)
        self._overlay.hide()
        cal = BoardCalibrator()
        cal.calibrated.connect(self._on_calibrated)
        cal.cancelled.connect(self._on_calibration_cancelled)
        self._calibrator = cal
        cal.show()
        cal.raise_()
        cal.activateWindow()

    def _on_calibrated(self, rect: BoardRect) -> None:
        self._calibrator = None
        self._config = replace(self._config, board_rect=rect)
        self._save_config()
        self._capture.set_rect(rect)
        self._engine.reset_eval_history()
        self._recognizer.reset_tracker()
        self._overlay.set_board_rect(rect)
        if self._overlay_visible:
            self._overlay.show()
        if not self._paused:
            self._capture.set_paused(False)

    def _on_calibration_cancelled(self) -> None:
        self._calibrator = None
        if self._overlay_visible:
            self._overlay.show()
        if not self._paused:
            self._capture.set_paused(False)

    def flip_turn(self) -> None:
        self._recognizer.flip_turn()

    def flip_orientation(self) -> None:
        new_ori = "black" if self._config.orientation == "white" else "white"
        self._config = replace(self._config, orientation=new_ori)
        self._save_config()
        self._recognizer.set_orientation(new_ori)
        self._overlay.set_orientation(new_ori)

    def set_multipv(self, multipv: int) -> None:
        self._config = replace(
            self._config,
            stockfish=replace(self._config.stockfish, multipv=multipv),
        )
        self._save_config()
        if multipv in self._multipv_actions:
            self._multipv_actions[multipv].setChecked(True)
        self._engine.set_multipv(multipv)

    def toggle_multipv(self) -> None:
        next_pv = 1 if self._config.stockfish.multipv != 1 else 3
        self.set_multipv(next_pv)

    def toggle_lc0(self) -> None:
        new_enabled = not self._config.lc0.enabled
        self._config = replace(
            self._config,
            lc0=replace(self._config.lc0, enabled=new_enabled),
        )
        self._save_config()
        self._lc0_action.setChecked(new_enabled)
        self._engine.set_lc0_enabled(new_enabled)

    def toggle_premove(self) -> None:
        new_enabled = not self._config.show_premove
        self._config = replace(self._config, show_premove=new_enabled)
        self._save_config()
        self._premove_action.setChecked(new_enabled)
        self._overlay.set_show_premove(new_enabled)

    def set_target_elo(self, target_elo: int | None) -> None:
        if target_elo is not None and target_elo not in ELO_PRESETS:
            target_elo = 2500
        self._config = replace(
            self._config,
            stockfish=replace(self._config.stockfish, target_elo=target_elo),
        )
        self._save_config()
        if target_elo is None:
            checked = self._elo_group.checkedAction()
            if checked is not None:
                self._elo_group.setExclusive(False)
                checked.setChecked(False)
                self._elo_group.setExclusive(True)
        elif target_elo in self._elo_actions:
            self._elo_actions[target_elo].setChecked(True)
        self._controls.set_target_elo(target_elo)
        self._engine.set_target_elo(target_elo)

    def toggle_max_plus(self) -> None:
        new_elo: int | None = 2500 if self._config.stockfish.target_elo is None else None
        self.set_target_elo(new_elo)

    def cycle_elo(self) -> None:
        try:
            idx = ELO_PRESETS.index(self._config.stockfish.target_elo)  # type: ignore[arg-type]
        except ValueError:
            idx = len(ELO_PRESETS) - 1
        self.set_target_elo(ELO_PRESETS[(idx + 1) % len(ELO_PRESETS)])

    def toggle_threat(self) -> None:
        new_enabled = not self._config.show_threat
        self._config = replace(self._config, show_threat=new_enabled)
        self._save_config()
        self._threat_action.setChecked(new_enabled)
        self._controls.set_show_threat(new_enabled)
        self._overlay.set_show_threat(new_enabled)
        self._engine.set_show_threat(new_enabled)

    def toggle_pv_line(self) -> None:
        new_enabled = not self._config.show_pv_line
        self._config = replace(self._config, show_pv_line=new_enabled)
        self._save_config()
        self._line_action.setChecked(new_enabled)
        self._controls.set_show_pv_line(new_enabled)
        self._overlay.set_show_pv_line(new_enabled)

    def shutdown(self) -> None:
        if self._shutting_down:
            return
        self._shutting_down = True
        self._hotkeys.stop()
        self._capture.stop()
        self._recognizer.stop()
        self._engine.stop()

        if self._recorder.has_unexported_game:
            try:
                self._recorder.export_pgn()
            except Exception as exc:
                logger.warning("Failed to export PGN on shutdown: %s", exc)

        for name, worker in (
            ("CaptureWorker", self._capture),
            ("RecognizerWorker", self._recognizer),
            ("EngineWorker", self._engine),
        ):
            worker.quit()
            if not worker.wait(3000):
                logger.warning("%s did not stop within 3000 ms.", name)

        if self._auto_detector is not None:
            self._auto_detector.wait(3000)
            self._auto_detector = None
        if self._calibrator is not None:
            self._calibrator.close()
            self._calibrator = None
        self._controls.close()
        self._overlay.close()
        self._tray.hide()
        self._app.quit()


def main() -> None:
    configure_logging()
    app = QApplication(sys.argv)
    app.setWindowIcon(_build_tray_icon())
    app.setQuitOnLastWindowClosed(False)

    lens = ChessLensApp(app)
    app.aboutToQuit.connect(lens.shutdown)

    # Allow Python to process Ctrl+C (SIGINT) promptly while inside app.exec().
    sigint_timer = QTimer()
    sigint_timer.setInterval(250)
    sigint_timer.timeout.connect(lambda: None)
    sigint_timer.start()

    def _handle_sigint(_signum: int, _frame: Any) -> None:
        QTimer.singleShot(0, lens.shutdown)

    previous_sigint = signal.signal(signal.SIGINT, _handle_sigint)
    lens.start()
    try:
        exit_code = app.exec()
    finally:
        sigint_timer.stop()
        signal.signal(signal.SIGINT, previous_sigint)
        lens.shutdown()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()

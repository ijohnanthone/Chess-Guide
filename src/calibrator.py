"""Fullscreen DPI-aware drag-to-select chessboard calibrator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QPoint, QRect, Qt, QThread, Signal
from PySide6.QtGui import QColor, QFont, QGuiApplication, QPainter, QPen
from PySide6.QtWidgets import QWidget

from src.models import BoardRect, logical_to_physical_rect
from src.recognizer import auto_detect_board, build_cpu_onnx_predictor

MIN_SELECTION_PX = 32

__all__ = [
    "MIN_SELECTION_PX",
    "AutoDetectWorker",
    "BoardCalibrator",
    "auto_detect_board",
    "convert_selection_to_physical",
]


class AutoDetectWorker(QThread):
    """Background worker that runs CPU-only locator.onnx board auto-detection."""

    detected = Signal(object)  # BoardRect
    failed = Signal(str)
    locator_ready = Signal(object)  # Cached CPU locator predictor

    def __init__(
        self,
        *,
        cursor_physical_pos: tuple[int, int] | None = None,
        dpi_scale: float = 1.0,
        weights_dir: str | Path | None = None,
        predictor: Any | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._cursor_physical_pos = cursor_physical_pos
        self._dpi_scale = dpi_scale
        self._weights_dir = weights_dir
        self._predictor = predictor

    def run(self) -> None:
        try:
            predictor = self._predictor
            if predictor is None:
                predictor = build_cpu_onnx_predictor(
                    weights_dir=self._weights_dir,
                    use_locator=True,
                )
                self._predictor = predictor
                self.locator_ready.emit(predictor)
            rect = auto_detect_board(
                weights_dir=self._weights_dir,
                cursor_physical_pos=self._cursor_physical_pos,
                dpi_scale=self._dpi_scale,
                predictor=predictor,
            )
        except Exception as exc:
            self.failed.emit(str(exc))
            return

        if rect is None:
            self.failed.emit("No chessboard detected on screen.")
        else:
            self.detected.emit(rect)


def convert_selection_to_physical(
    selection: QRect,
    *,
    dpr: float,
    screen_logical_origin: tuple[int, int] = (0, 0),
    screen_physical_origin: tuple[int, int] | None = None,
) -> BoardRect:
    """Convert a normalized Qt logical QRect into a physical BoardRect for mss."""
    norm = selection.normalized()
    return logical_to_physical_rect(
        left=norm.x(),
        top=norm.y(),
        width=norm.width(),
        height=norm.height(),
        dpr=dpr,
        screen_logical_origin=screen_logical_origin,
        screen_physical_origin=screen_physical_origin,
    )


class BoardCalibrator(QWidget):
    """Fullscreen translucent overlay allowing the user to drag-select the board."""

    calibrated = Signal(object)  # Emits BoardRect in physical screen pixels
    cancelled = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._origin: QPoint | None = None
        self._current: QPoint | None = None

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setCursor(Qt.CursorShape.CrossCursor)

        # Cover full virtual desktop so multi-monitor setups calibrate cleanly.
        primary = QGuiApplication.primaryScreen()
        if primary is not None:
            self.setGeometry(primary.virtualGeometry())

    def _selection_global_rect(self) -> QRect | None:
        if self._origin is None or self._current is None:
            return None
        local = QRect(self._origin, self._current).normalized()
        top_left = self.mapToGlobal(local.topLeft())
        return QRect(top_left, local.size())

    def mousePressEvent(self, event: object) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton:  # type: ignore[attr-defined]
            pos = event.position().toPoint()  # type: ignore[attr-defined]
            self._origin = pos
            self._current = pos
            self.update()
        elif event.button() == Qt.MouseButton.RightButton:  # type: ignore[attr-defined]
            self.cancelled.emit()
            self.close()

    def mouseMoveEvent(self, event: object) -> None:  # type: ignore[override]
        if self._origin is not None:
            self._current = event.position().toPoint()  # type: ignore[attr-defined]
            self.update()

    def mouseReleaseEvent(self, event: object) -> None:  # type: ignore[override]
        if (
            event.button() == Qt.MouseButton.LeftButton  # type: ignore[attr-defined]
            and self._origin is not None
        ):
            self._current = event.position().toPoint()  # type: ignore[attr-defined]
            global_rect = self._selection_global_rect()
            self._origin = None
            self._current = None

            if (
                global_rect is not None
                and global_rect.width() >= MIN_SELECTION_PX
                and global_rect.height() >= MIN_SELECTION_PX
            ):
                screen = QGuiApplication.screenAt(
                    global_rect.center()
                ) or QGuiApplication.primaryScreen()
                if screen is not None:
                    dpr = float(screen.devicePixelRatio() or 1.0)
                    geom = screen.geometry()
                    phys_rect = convert_selection_to_physical(
                        global_rect,
                        dpr=dpr,
                        screen_logical_origin=(geom.x(), geom.y()),
                    )
                else:
                    phys_rect = convert_selection_to_physical(global_rect, dpr=1.0)
                self.calibrated.emit(phys_rect)
                self.close()
            else:
                self.update()

    def keyPressEvent(self, event: object) -> None:  # type: ignore[override]
        if event.key() == Qt.Key.Key_Escape:  # type: ignore[attr-defined]
            self.cancelled.emit()
            self.close()

    def paintEvent(self, event: object) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        # Semi-transparent scrim across the screen.
        painter.fillRect(self.rect(), QColor(15, 23, 42, 115))

        # Instruction banner at top center.
        banner_text = "Drag around the chessboard  •  ESC or Right-click to cancel"
        font = QFont("Segoe UI", 12, QFont.Weight.DemiBold)
        painter.setFont(font)
        fm = painter.fontMetrics()
        bw = fm.horizontalAdvance(banner_text) + 32
        bh = fm.height() + 18
        bx = (self.width() - bw) // 2
        by = 28
        painter.setPen(QPen(QColor(255, 255, 255, 60), 1))
        painter.setBrush(QColor(15, 23, 42, 220))
        painter.drawRoundedRect(bx, by, bw, bh, 8, 8)
        painter.setPen(QColor(248, 250, 252))
        painter.drawText(
            QRect(bx, by, bw, bh),
            Qt.AlignmentFlag.AlignCenter,
            banner_text,
        )

        # Selection box with 8x8 alignment grid.
        if self._origin is not None and self._current is not None:
            sel = QRect(self._origin, self._current).normalized()
            painter.setCompositionMode(
                QPainter.CompositionMode.CompositionMode_Clear
            )
            painter.fillRect(sel, Qt.GlobalColor.transparent)
            painter.setCompositionMode(
                QPainter.CompositionMode.CompositionMode_SourceOver
            )
            painter.setPen(QPen(QColor(16, 185, 129, 240), 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(sel)

            grid_pen = QPen(QColor(16, 185, 129, 110), 1, Qt.PenStyle.DashLine)
            painter.setPen(grid_pen)
            for i in range(1, 8):
                gx = sel.x() + round(sel.width() * i / 8.0)
                gy = sel.y() + round(sel.height() * i / 8.0)
                painter.drawLine(gx, sel.y(), gx, sel.y() + sel.height())
                painter.drawLine(sel.x(), gy, sel.x() + sel.width(), gy)

        painter.end()

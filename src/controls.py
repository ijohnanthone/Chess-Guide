"""Compact, draggable, non-activating always-on-top floating control bar."""

from __future__ import annotations

import ctypes
import logging
import sys

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QColor, QGuiApplication
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QWidget,
)

from src.models import ELO_PRESETS
from src.overlay import apply_capture_exclusion

logger = logging.getLogger(__name__)

GWL_EXSTYLE = -20
WS_EX_NOACTIVATE = 0x08000000

_STATUS_COLORS: dict[str, str] = {
    "idle": "#10b981",      # Emerald
    "scanning": "#06b6d4",  # Cyan
    "thinking": "#f59e0b",  # Amber
    "paused": "#64748b",    # Slate
    "error": "#f43f5e",     # Rose
}

_STATUS_LABELS: dict[str, str] = {
    "idle": "Idle",
    "scanning": "Scanning",
    "thinking": "Thinking",
    "paused": "Paused",
    "error": "No board",
}


def _apply_no_activate_style(hwnd: int) -> bool:
    """Apply Win32 WS_EX_NOACTIVATE so button clicks do not steal window focus."""
    if sys.platform != "win32":
        return False
    try:
        user32 = ctypes.windll.user32
        get_long = getattr(user32, "GetWindowLongPtrW", None) or user32.GetWindowLongW
        set_long = getattr(user32, "SetWindowLongPtrW", None) or user32.SetWindowLongW
        get_long.argtypes = [ctypes.c_void_p, ctypes.c_int]
        get_long.restype = ctypes.c_ssize_t
        set_long.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_ssize_t]
        set_long.restype = ctypes.c_ssize_t

        ex_style = int(get_long(int(hwnd), GWL_EXSTYLE))
        if not (ex_style & WS_EX_NOACTIVATE):
            set_long(int(hwnd), GWL_EXSTYLE, ex_style | WS_EX_NOACTIVATE)
        return True
    except Exception as exc:
        logger.debug("Could not apply WS_EX_NOACTIVATE: %s", exc)
        return False


class _EloButton(QPushButton):
    """Non-activating button supporting left-click cycling and right-click toggle."""

    right_clicked = Signal()

    def mousePressEvent(self, event: object) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.RightButton:  # type: ignore[attr-defined]
            self.right_clicked.emit()
            event.accept()  # type: ignore[attr-defined]
            return
        super().mousePressEvent(event)  # type: ignore[arg-type]


class FloatingControlBar(QWidget):
    """Draggable dark mini toolbar excluded from screen capture on Windows."""

    auto_detect_clicked = Signal()
    select_area_clicked = Signal()
    scan_clicked = Signal()
    flip_turn_clicked = Signal()
    elo_changed = Signal(object)  # int | None
    max_plus_toggled = Signal()
    toggle_threat_clicked = Signal()
    toggle_line_clicked = Signal()
    toggle_overlay_clicked = Signal()
    toggle_pause_clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._drag_offset: QPoint | None = None
        self.capture_excluded: bool = False
        self._exclusion_attempted: bool = False
        self._state: str = "idle"
        self._paused: bool = False
        self._overlay_visible: bool = True
        self._show_threat: bool = True
        self._show_pv_line: bool = False
        self._target_elo: int | None = 2500

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        self._build_ui()
        self.adjustSize()
        self.position_near_top_center()

    def _build_ui(self) -> None:
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self._container = QFrame(self)
        self._container.setObjectName("barContainer")
        self._container.setStyleSheet(
            """
            QFrame#barContainer {
                background-color: rgba(15, 23, 42, 232);
                border: 1px solid rgba(148, 163, 184, 70);
                border-radius: 10px;
            }
            QLabel#gripLabel {
                color: rgba(148, 163, 184, 175);
                font-family: "Segoe UI";
                font-size: 11px;
                font-weight: 700;
                padding: 0 2px;
            }
            QLabel#statusText {
                color: #e2e8f0;
                font-family: "Segoe UI";
                font-size: 11px;
                font-weight: 600;
                padding-right: 4px;
            }
            QPushButton {
                background-color: rgba(30, 41, 59, 220);
                color: #f1f5f9;
                border: 1px solid rgba(148, 163, 184, 55);
                border-radius: 6px;
                padding: 4px 8px;
                font-family: "Segoe UI";
                font-size: 11px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: rgba(51, 65, 85, 240);
                border-color: rgba(16, 185, 129, 170);
            }
            QPushButton:pressed {
                background-color: rgba(16, 185, 129, 110);
            }
            QPushButton:disabled {
                color: #64748b;
                background-color: rgba(15, 23, 42, 160);
            }
            QPushButton#primaryBtn {
                background-color: rgba(16, 185, 129, 190);
                color: #022c22;
                border-color: rgba(52, 211, 153, 210);
            }
            QPushButton#primaryBtn:hover {
                background-color: rgba(52, 211, 153, 230);
            }
            QPushButton[activeToggle="true"] {
                background-color: rgba(139, 92, 246, 175);
                border-color: rgba(167, 139, 250, 220);
                color: #f8fafc;
            }
            QPushButton#threatBtn[activeToggle="true"] {
                background-color: rgba(225, 29, 72, 165);
                border-color: rgba(251, 113, 133, 220);
                color: #fff1f2;
            }
            QPushButton#eloBtn[eloLimited="true"] {
                background-color: rgba(217, 119, 6, 175);
                border-color: rgba(251, 191, 36, 220);
                color: #fefce8;
            }
            QPushButton#eloBtn[maxPlus="true"] {
                background-color: rgba(124, 58, 237, 210);
                border-color: rgba(196, 181, 253, 240);
                color: #f5f3ff;
            }
            """
        )

        layout = QHBoxLayout(self._container)
        layout.setContentsMargins(8, 5, 8, 5)
        layout.setSpacing(5)

        grip = QLabel("⋮⋮", self._container)
        grip.setObjectName("gripLabel")
        grip.setToolTip("Drag to move ChessLens bar")
        grip.setCursor(Qt.CursorShape.OpenHandCursor)
        layout.addWidget(grip)

        self._status_dot = QLabel(self._container)
        self._status_dot.setFixedSize(9, 9)
        layout.addWidget(self._status_dot)

        self._status_label = QLabel("Idle", self._container)
        self._status_label.setObjectName("statusText")
        self._status_label.setMinimumWidth(58)
        layout.addWidget(self._status_label)

        self._auto_btn = self._make_button(
            "Auto-Find",
            "Automatically detect the chessboard on the active monitor",
            self.auto_detect_clicked.emit,
            object_name="primaryBtn",
        )
        self._select_btn = self._make_button(
            "Select",
            "Manually drag a box around the chessboard",
            self.select_area_clicked.emit,
        )
        self._scan_btn = self._make_button(
            "Scan",
            "Force an immediate capture & reset position tracker",
            self.scan_clicked.emit,
        )
        self._flip_btn = self._make_button(
            "Flip",
            "Flip side to move (White/Black)",
            self.flip_turn_clicked.emit,
        )
        self._elo_btn = _EloButton("2500", self._container)
        self._elo_btn.setObjectName("eloBtn")
        self._elo_btn.setToolTip(
            "Cycle guide strength: 500 / 800 / 1000 / 1500 / 2000 / 2500 (Ctrl+Shift+S)"
        )
        self._elo_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._elo_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._elo_btn.clicked.connect(self._on_elo_clicked)
        self._elo_btn.right_clicked.connect(self._on_elo_right_clicked)
        self._threat_btn = self._make_button(
            "Threat",
            "Toggle opponent threat radar arrow (Ctrl+Shift+E)",
            self.toggle_threat_clicked.emit,
            object_name="threatBtn",
        )
        self._line_btn = self._make_button(
            "Line",
            "Toggle multi-move continuation preview arrows (Ctrl+Shift+P)",
            self.toggle_line_clicked.emit,
        )
        self._overlay_btn = self._make_button(
            "Hide",
            "Show or hide move arrows overlay",
            self.toggle_overlay_clicked.emit,
        )
        self._pause_btn = self._make_button(
            "Pause",
            "Pause or resume screen capture",
            self.toggle_pause_clicked.emit,
        )

        for btn in (
            self._auto_btn,
            self._select_btn,
            self._scan_btn,
            self._flip_btn,
            self._elo_btn,
            self._threat_btn,
            self._line_btn,
            self._overlay_btn,
            self._pause_btn,
        ):
            layout.addWidget(btn)

        self.set_target_elo(self._target_elo)
        self.set_show_threat(self._show_threat)
        self.set_show_pv_line(self._show_pv_line)
        outer.addWidget(self._container)
        self.set_status("idle")

    def _make_button(
        self,
        text: str,
        tooltip: str,
        handler: object,
        *,
        object_name: str | None = None,
    ) -> QPushButton:
        btn = QPushButton(text, self._container)
        if object_name:
            btn.setObjectName(object_name)
        btn.setToolTip(tooltip)
        btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.clicked.connect(handler)  # type: ignore[arg-type]
        return btn

    def ensure_capture_exclusion(self) -> bool:
        """Apply Windows WDA_EXCLUDEFROMCAPTURE and WS_EX_NOACTIVATE."""
        self._exclusion_attempted = True
        try:
            hwnd = int(self.winId())
        except Exception as exc:
            logger.warning("Could not obtain control bar HWND: %s", exc)
            self.capture_excluded = False
            return False
        _apply_no_activate_style(hwnd)
        self.capture_excluded = apply_capture_exclusion(hwnd)
        return self.capture_excluded

    def showEvent(self, event: object) -> None:  # type: ignore[override]
        super().showEvent(event)  # type: ignore[arg-type]
        if not self._exclusion_attempted:
            self.ensure_capture_exclusion()

    def position_near_top_center(self) -> None:
        """Place the floating control bar near the top-center of the primary screen."""
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return
        avail = screen.availableGeometry()
        x = avail.x() + (avail.width() - self.width()) // 2
        y = avail.y() + 12
        self.move(x, y)

    def set_status(self, state: str, detail: str = "") -> None:
        """Update status dot color and label (idle/scanning/thinking/paused/error)."""
        key = state.lower() if state.lower() in _STATUS_COLORS else "idle"
        self._state = key
        color = _STATUS_COLORS[key]
        self._status_dot.setStyleSheet(
            f"background-color: {color}; border-radius: 4px; border: none;"
        )
        base = _STATUS_LABELS[key]
        text = f"{base} {detail}" if detail else base
        self._status_label.setText(text)
        self._status_label.setToolTip(f"ChessLens status: {text}")
        self._status_label.adjustSize()

    def set_paused(self, paused: bool) -> None:
        self._paused = bool(paused)
        self._pause_btn.setText("Play" if self._paused else "Pause")
        if self._paused:
            self.set_status("paused")
        elif self._state == "paused":
            self.set_status("idle")

    def set_overlay_visible(self, visible: bool) -> None:
        self._overlay_visible = bool(visible)
        self._overlay_btn.setText("Hide" if self._overlay_visible else "Show")

    def _on_elo_clicked(self) -> None:
        try:
            idx = ELO_PRESETS.index(self._target_elo)  # type: ignore[arg-type]
        except ValueError:
            idx = len(ELO_PRESETS) - 1
        next_elo = ELO_PRESETS[(idx + 1) % len(ELO_PRESETS)]
        self.set_target_elo(next_elo)
        self.elo_changed.emit(next_elo)

    def _on_elo_right_clicked(self) -> None:
        new_elo: int | None = 2500 if self._target_elo is None else None
        self.set_target_elo(new_elo)
        self.elo_changed.emit(new_elo)
        self.max_plus_toggled.emit()

    def set_target_elo(self, target_elo: int | None) -> None:
        self._target_elo = target_elo
        if target_elo is None:
            label = "Max+"
            limited = False
            max_plus = True
        elif target_elo >= 2500:
            label = str(target_elo)
            limited = False
            max_plus = False
        else:
            label = str(target_elo)
            limited = True
            max_plus = False
        self._elo_btn.setText(label)
        self._elo_btn.setProperty("eloLimited", limited)
        self._elo_btn.setProperty("maxPlus", max_plus)
        self._elo_btn.style().unpolish(self._elo_btn)
        self._elo_btn.style().polish(self._elo_btn)

    @property
    def target_elo(self) -> int | None:
        return self._target_elo

    def set_show_threat(self, enabled: bool) -> None:
        self._show_threat = bool(enabled)
        self._threat_btn.setProperty("activeToggle", self._show_threat)
        self._threat_btn.style().unpolish(self._threat_btn)
        self._threat_btn.style().polish(self._threat_btn)

    def set_show_pv_line(self, enabled: bool) -> None:
        self._show_pv_line = bool(enabled)
        self._line_btn.setProperty("activeToggle", self._show_pv_line)
        self._line_btn.style().unpolish(self._line_btn)
        self._line_btn.style().polish(self._line_btn)

    def set_detecting(self, detecting: bool) -> None:
        self._auto_btn.setEnabled(not detecting)
        self._auto_btn.setText("Finding..." if detecting else "Auto-Find")

    @property
    def status_state(self) -> str:
        return self._state

    @property
    def status_text(self) -> str:
        return self._status_label.text()

    def mousePressEvent(self, event: object) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton:  # type: ignore[attr-defined]
            global_pos = event.globalPosition().toPoint()  # type: ignore[attr-defined]
            self._drag_offset = global_pos - self.frameGeometry().topLeft()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()  # type: ignore[attr-defined]
            return
        super().mousePressEvent(event)  # type: ignore[arg-type]

    def mouseMoveEvent(self, event: object) -> None:  # type: ignore[override]
        if (
            self._drag_offset is not None
            and (event.buttons() & Qt.MouseButton.LeftButton)  # type: ignore[attr-defined]
        ):
            global_pos = event.globalPosition().toPoint()  # type: ignore[attr-defined]
            self.move(global_pos - self._drag_offset)
            event.accept()  # type: ignore[attr-defined]
            return
        super().mouseMoveEvent(event)  # type: ignore[arg-type]

    def mouseReleaseEvent(self, event: object) -> None:  # type: ignore[override]
        if self._drag_offset is not None:
            self._drag_offset = None
            self.unsetCursor()
            event.accept()  # type: ignore[attr-defined]
            return
        super().mouseReleaseEvent(event)  # type: ignore[arg-type]

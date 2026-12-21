"""Translucent click-through PySide6 overlay with Windows capture exclusion."""

from __future__ import annotations

import ctypes
import logging
import math
import sys
from typing import Callable

import chess
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QGuiApplication,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QScreen,
)
from PySide6.QtWidgets import QWidget

from src.models import (
    WDL,
    AnalysisResult,
    AnalysisTier,
    BoardRect,
    MoveEvaluation,
    PremoveSuggestion,
    physical_to_logical_rect,
)

logger = logging.getLogger(__name__)

WDA_EXCLUDEFROMCAPTURE = 0x11

# Stockfish MultiPV palette: #1 emerald, #2 cyan, #3 amber, #4 sky, #5 lavender.
STOCKFISH_ARROW_COLORS = (
    QColor(16, 185, 129, 210),  # #1 Emerald
    QColor(6, 182, 212, 175),   # #2 Cyan
    QColor(245, 158, 11, 155),  # #3 Amber
    QColor(56, 189, 248, 140),  # #4 Sky
    QColor(165, 180, 252, 130), # #5 Lavender-Slate
)
LC0_STRATEGIC_COLOR = QColor(139, 92, 246, 220)     # Dashed Violet
PREMOVE_SAFE_COLOR = QColor(250, 204, 21, 235)      # Solid Gold (safe/recapture)
PREMOVE_CONDITIONAL_COLOR = QColor(56, 189, 248, 225)  # Dashed Sky-Blue (conditional)
THREAT_ARROW_COLOR = QColor(225, 29, 72, 205)       # Dashed Crimson (opponent threat)
PV_PLY2_COLOR = QColor(248, 113, 113, 130)          # Pale Coral (expected reply, step 2)
PV_PLY3_COLOR = QColor(110, 231, 183, 135)          # Pale Mint (follow-up, step 3)


def apply_capture_exclusion(
    hwnd: int,
    *,
    platform: str | None = None,
    setter_fn: Callable[[int, int], int] | None = None,
) -> bool:
    """Exclude a window handle from screen capture on Windows.

    Returns True only when Windows confirms SetWindowDisplayAffinity succeeded.
    On failure or non-Windows platforms, logs a warning and returns False so
    callers fall back to suppressing capture during repaints.
    """
    active_platform = sys.platform if platform is None else platform
    if active_platform != "win32":
        logger.warning(
            "WDA_EXCLUDEFROMCAPTURE unavailable on platform '%s'; "
            "using capture-suppression fallback during overlay repaints.",
            active_platform,
        )
        return False

    try:
        if setter_fn is None:
            setter = ctypes.windll.user32.SetWindowDisplayAffinity
            setter.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            setter.restype = ctypes.c_int
            ok = setter(int(hwnd), WDA_EXCLUDEFROMCAPTURE)
        else:
            ok = setter_fn(int(hwnd), WDA_EXCLUDEFROMCAPTURE)
    except Exception as exc:
        logger.warning(
            "SetWindowDisplayAffinity(0x11) raised %s; "
            "falling back to capture suppression during overlay repaints.",
            exc,
        )
        return False

    if not ok:
        logger.warning(
            "SetWindowDisplayAffinity(0x11) returned 0 for hwnd=%s; "
            "falling back to capture suppression during overlay repaints.",
            hwnd,
        )
        return False

    return True


def square_to_center(
    square_name: str,
    width: float,
    height: float,
    orientation: str = "white",
) -> tuple[float, float]:
    """Map algebraic square (e.g. 'e2') to local overlay pixel center."""
    sq = chess.parse_square(square_name)
    file_idx = chess.square_file(sq)
    rank_idx = chess.square_rank(sq)
    if orientation == "black":
        col = 7 - file_idx
        row = rank_idx
    else:
        col = file_idx
        row = 7 - rank_idx
    sq_w = width / 8.0
    sq_h = height / 8.0
    return ((col + 0.5) * sq_w, (row + 0.5) * sq_h)


def uci_to_arrow_coords(
    move_uci: str,
    width: float,
    height: float,
    orientation: str = "white",
) -> tuple[float, float, float, float]:
    """Return (x1, y1, x2, y2) arrow endpoints for a UCI move."""
    x1, y1 = square_to_center(move_uci[:2], width, height, orientation)
    x2, y2 = square_to_center(move_uci[2:4], width, height, orientation)
    return (x1, y1, x2, y2)


def format_eval_text(ev: MoveEvaluation) -> str:
    """Format centipawn, mate, or tablebase evaluation compactly."""
    if ev.mate_in is not None:
        return f"M{ev.mate_in}" if ev.mate_in > 0 else f"-M{abs(ev.mate_in)}"
    if ev.source in {"syzygy_local", "syzygy_api"}:
        if ev.score_cp and ev.score_cp > 0:
            return f"TB W ({ev.dtz})" if ev.dtz is not None else "TB W"
        if ev.score_cp and ev.score_cp < 0:
            return f"TB L ({ev.dtz})" if ev.dtz is not None else "TB L"
        return "TB D"
    if ev.score_cp is not None:
        return f"{ev.score_cp / 100.0:+.2f}"
    return "book"


def format_san_line(fen: str, pv: tuple[str, ...], max_plies: int = 4) -> str:
    """Convert UCI PV moves into SAN notation, falling back to UCI on error."""
    if not pv:
        return ""
    try:
        board = chess.Board(fen)
        san_moves: list[str] = []
        for uci in pv[:max_plies]:
            move = chess.Move.from_uci(uci)
            if move not in board.legal_moves:
                break
            san_moves.append(board.san(move))
            board.push(move)
        if san_moves:
            return " ".join(san_moves)
    except Exception:
        pass
    return " ".join(pv[:max_plies])


def is_player_turn(fen: str, player_orientation: str) -> bool:
    """Return True if the side to move in fen matches the user's board orientation."""
    try:
        board = chess.Board(fen)
    except ValueError:
        return True
    player_color = chess.BLACK if player_orientation == "black" else chess.WHITE
    return board.turn == player_color


def compute_premove_suggestion(
    result: AnalysisResult, player_orientation: str
) -> PremoveSuggestion | None:
    """Extract the player's predicted reply (pv[1]) during opponent's turn.

    Marks the premove as safe when it is a direct recapture on the same square
    or when the same reply is best against at least 2 of the top 3 MultiPV lines.
    """
    if is_player_turn(result.fen, player_orientation) or not result.lines:
        return None

    top = min(result.lines, key=lambda ev: ev.multipv)
    if len(top.pv) < 2:
        return None

    opp_uci, pre_uci = top.pv[0], top.pv[1]
    try:
        board = chess.Board(result.fen)
        opp_move = chess.Move.from_uci(opp_uci)
        if opp_move not in board.legal_moves:
            return None
        opp_san = board.san(opp_move)
        board.push(opp_move)
        pre_move = chess.Move.from_uci(pre_uci)
        if pre_move not in board.legal_moves:
            return None
        pre_san = board.san(pre_move)
    except ValueError:
        return None

    is_recapture = (
        len(opp_uci) >= 4
        and len(pre_uci) >= 4
        and opp_uci[2:4] == pre_uci[2:4]
    )
    matching_lines = sum(
        1
        for ev in sorted(result.lines, key=lambda e: e.multipv)[:3]
        if len(ev.pv) >= 2 and ev.pv[1] == pre_uci
    )
    is_safe = is_recapture or matching_lines >= 2

    return PremoveSuggestion(
        opp_move_uci=opp_uci,
        premove_uci=pre_uci,
        is_safe=is_safe,
        opp_move_san=opp_san,
        premove_san=pre_san,
    )


def eval_for_player(
    fen: str, ev: MoveEvaluation, player_orientation: str
) -> tuple[int | None, int | None]:
    """Convert side-to-move (score_cp, mate_in) into the user's own advantage."""
    sign = 1 if is_player_turn(fen, player_orientation) else -1
    score_cp = ev.score_cp * sign if ev.score_cp is not None else None
    mate_in = ev.mate_in * sign if ev.mate_in is not None else None
    return (score_cp, mate_in)


def wdl_for_player(
    fen: str, wdl: WDL | None, player_orientation: str
) -> WDL | None:
    """Convert side-to-move WDL into the user's own Win/Draw/Loss perspective."""
    if wdl is None:
        return None
    if is_player_turn(fen, player_orientation):
        return wdl
    return WDL(wins=wdl.losses, draws=wdl.draws, losses=wdl.wins)


def format_wdl_text(wdl: WDL | None) -> str:
    """Format WDL probabilities as a compact percentage string."""
    if wdl is None or wdl.total <= 0:
        return ""
    return f"W {wdl.win_pct:.0f}% · D {wdl.draw_pct:.0f}% · L {wdl.loss_pct:.0f}%"


def _tier_badge(
    tier: AnalysisTier, depth: int, target_elo: int | None = None
) -> str:
    if target_elo is not None:
        return f"{target_elo} ELO d{depth}" if depth > 0 else f"{target_elo} ELO"
    labels = {
        AnalysisTier.SYZYGY_LOCAL: "SYZYGY",
        AnalysisTier.SYZYGY_API: "TB API",
        AnalysisTier.POLYGLOT: "BOOK",
        AnalysisTier.CLOUD_EVAL: "CLOUD",
        AnalysisTier.CHESSDB: "CHESSDB",
        AnalysisTier.STOCKFISH: "SF19",
        AnalysisTier.LC0: "Lc0",
        AnalysisTier.DUAL_ENGINE: "SF19+Lc0",
    }
    label = labels.get(tier, tier.value.upper())
    return f"{label} d{depth}" if depth > 0 else label


def _resolve_screen_for_physical_rect(rect: BoardRect) -> QScreen | None:
    """Locate the QScreen containing the center of a physical BoardRect."""
    screens = QGuiApplication.screens()
    if not screens:
        return None
    cx = rect.left + rect.width / 2.0
    cy = rect.top + rect.height / 2.0
    for screen in screens:
        geom = screen.geometry()
        dpr = float(screen.devicePixelRatio() or 1.0)
        left = geom.x() * dpr
        top = geom.y() * dpr
        right = left + geom.width() * dpr
        bottom = top + geom.height() * dpr
        if left <= cx <= right and top <= cy <= bottom:
            return screen
    return QGuiApplication.primaryScreen() or screens[0]


class BoardOverlay(QWidget):
    """Frameless, always-on-top, click-through chess move overlay."""

    def __init__(
        self,
        *,
        board_rect: BoardRect | None = None,
        orientation: str = "white",
        show_premove: bool = True,
        show_threat: bool = True,
        show_pv_line: bool = False,
        on_before_repaint: Callable[[float], None] | None = None,
        suppress_duration_ms: float = 150.0,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._orientation = orientation if orientation in {"white", "black"} else "white"
        self._show_premove = bool(show_premove)
        self._show_threat = bool(show_threat)
        self._show_pv_line = bool(show_pv_line)
        self._result: AnalysisResult | None = None
        self._board_rect = board_rect or BoardRect(100, 100, 640, 640)
        self._on_before_repaint: Callable[[float], None] | None = None
        self._suppress_duration_ms = float(suppress_duration_ms)
        self.capture_excluded: bool = False
        self._exclusion_attempted: bool = False

        # Reusable fonts & pre-computed paint cache so paintEvent() does zero chess parsing.
        self._hud_font = QFont("Segoe UI", 9)
        self._hud_font.setStyleHint(QFont.StyleHint.SansSerif)
        self._hud_bold_font = QFont(self._hud_font)
        self._hud_bold_font.setBold(True)
        self._badge_font = QFont("Segoe UI", 8, QFont.Weight.Bold)
        self._cached_sig: tuple[object, ...] | None = None
        self._cached_my_turn: bool = True
        self._cached_premove: PremoveSuggestion | None = None
        self._cached_hud_lines: list[tuple[str, QColor]] = []

        # Configure frameless, translucent, click-through flags BEFORE creating native HWND.
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        self.set_board_rect(self._board_rect)
        self._on_before_repaint = on_before_repaint

    def set_on_before_repaint(
        self, callback: Callable[[float], None] | None
    ) -> None:
        self._on_before_repaint = callback

    def ensure_capture_exclusion(self) -> bool:
        """Apply Windows WDA_EXCLUDEFROMCAPTURE after native handle exists."""
        self._exclusion_attempted = True
        try:
            hwnd = int(self.winId())
        except Exception as exc:
            logger.warning("Could not obtain overlay HWND for capture exclusion: %s", exc)
            self.capture_excluded = False
            return False
        self.capture_excluded = apply_capture_exclusion(hwnd)
        return self.capture_excluded

    def showEvent(self, event: object) -> None:  # type: ignore[override]
        super().showEvent(event)  # type: ignore[arg-type]
        if not self._exclusion_attempted:
            self.ensure_capture_exclusion()

    def set_board_rect(
        self,
        rect: BoardRect,
        *,
        dpr: float | None = None,
        screen_logical_origin: tuple[int, int] = (0, 0),
        screen_physical_origin: tuple[int, int] | None = None,
    ) -> None:
        """Position overlay in Qt logical coords matching physical mss rect."""
        self._board_rect = rect
        if dpr is None:
            screen = _resolve_screen_for_physical_rect(rect)
            if screen is not None:
                dpr = float(screen.devicePixelRatio() or 1.0)
                geom = screen.geometry()
                screen_logical_origin = (geom.x(), geom.y())
            else:
                dpr = rect.dpi_scale if rect.dpi_scale > 0 else 1.0

        lx, ly, lw, lh = physical_to_logical_rect(
            rect,
            dpr,
            screen_logical_origin=screen_logical_origin,
            screen_physical_origin=screen_physical_origin,
        )
        self.setGeometry(lx, ly, lw, lh)
        self._request_repaint()

    def set_orientation(self, orientation: str) -> None:
        if orientation in {"white", "black"} and orientation != self._orientation:
            self._orientation = orientation
            self._rebuild_render_cache()
            self._request_repaint()

    @property
    def show_premove(self) -> bool:
        return self._show_premove

    def set_show_premove(self, enabled: bool) -> None:
        flag = bool(enabled)
        if flag != self._show_premove:
            self._show_premove = flag
            self._rebuild_render_cache()
            self._request_repaint()

    @property
    def show_threat(self) -> bool:
        return self._show_threat

    def set_show_threat(self, enabled: bool) -> None:
        flag = bool(enabled)
        if flag != self._show_threat:
            self._show_threat = flag
            self._rebuild_render_cache()
            self._request_repaint()

    @property
    def show_pv_line(self) -> bool:
        return self._show_pv_line

    def set_show_pv_line(self, enabled: bool) -> None:
        flag = bool(enabled)
        if flag != self._show_pv_line:
            self._show_pv_line = flag
            self._rebuild_render_cache()
            self._request_repaint()

    @staticmethod
    def _visual_signature(result: AnalysisResult | None) -> tuple[object, ...] | None:
        if result is None:
            return None
        lines_sig = tuple(
            (ev.multipv, ev.move_uci, ev.score_cp, ev.mate_in, ev.pv[:3], ev.dtz)
            for ev in sorted(result.lines, key=lambda e: e.multipv)[:5]
        )
        wdl = result.strategic_wdl or result.wdl
        wdl_sig = (wdl.wins, wdl.draws, wdl.losses) if wdl is not None else None
        threat_sig = (
            (result.threat.move_uci, result.threat.move_san, result.threat.is_meaningful)
            if result.threat is not None
            else None
        )
        return (
            result.fen,
            result.tier,
            result.depth,
            result.best_move,
            result.strategic_move,
            result.target_elo,
            lines_sig,
            wdl_sig,
            threat_sig,
            result.tactical_tags[:1],
        )

    def _rebuild_render_cache(self) -> None:
        result = self._result
        if result is None:
            self._cached_my_turn = True
            self._cached_premove = None
            self._cached_hud_lines = []
            return
        self._cached_my_turn = is_player_turn(result.fen, self._orientation)
        self._cached_premove = (
            compute_premove_suggestion(result, self._orientation)
            if (not self._cached_my_turn and self._show_premove)
            else None
        )
        self._cached_hud_lines = self._build_hud_lines(
            result, my_turn=self._cached_my_turn, premove=self._cached_premove
        )

    def set_analysis(self, result: AnalysisResult | None) -> None:
        new_sig = self._visual_signature(result)
        if result is not None and new_sig == self._cached_sig and self._result is not None:
            self._result = result
            return
        self._result = result
        self._cached_sig = new_sig
        self._rebuild_render_cache()
        self._request_repaint()

    @property
    def current_analysis(self) -> AnalysisResult | None:
        return self._result

    def _request_repaint(self) -> None:
        # When OS-level capture exclusion is unavailable or failed, briefly pause
        # screen capture so drawn arrows can never trigger a re-scan feedback loop.
        if not self.capture_excluded and self._on_before_repaint is not None:
            self._on_before_repaint(self._suppress_duration_ms)
        self.update()

    def paintEvent(self, event: object) -> None:  # type: ignore[override]
        result = self._result
        if result is None:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w = float(self.width())
        h = float(self.height())
        if w <= 1 or h <= 1:
            return

        sq_size = min(w, h) / 8.0
        my_turn = self._cached_my_turn
        alpha_scale = 1.0 if my_turn else 0.45

        # Draw dashed crimson arrow for meaningful opponent threats.
        if (
            self._show_threat
            and result.threat is not None
            and result.threat.is_meaningful
            and result.threat.move_uci
        ):
            self._draw_arrow(
                painter,
                result.threat.move_uci,
                w,
                h,
                color=THREAT_ARROW_COLOR,
                shaft_width=max(3.5, sq_size * 0.12),
                dashed=True,
            )

        # Draw optional numbered multi-move continuation preview from rank-1 PV.
        if self._show_pv_line and result.lines:
            top_line = min(result.lines, key=lambda ev: ev.multipv)
            pv = top_line.pv
            pv_shaft = max(3.0, sq_size * 0.105)
            if len(pv) >= 2:
                self._draw_arrow(
                    painter,
                    pv[1],
                    w,
                    h,
                    color=PV_PLY2_COLOR,
                    shaft_width=pv_shaft,
                    dashed=False,
                    step_label="2",
                )
            if len(pv) >= 3:
                self._draw_arrow(
                    painter,
                    pv[2],
                    w,
                    h,
                    color=PV_PLY3_COLOR,
                    shaft_width=pv_shaft,
                    dashed=False,
                    step_label="3",
                )

        # Draw Stockfish arrows from lowest rank to #1 so emerald renders on top.
        ranked = sorted(result.lines, key=lambda ev: ev.multipv, reverse=True)
        for ev in ranked:
            rank_idx = max(0, ev.multipv - 1)
            base_color = STOCKFISH_ARROW_COLORS[min(rank_idx, len(STOCKFISH_ARROW_COLORS) - 1)]
            color = QColor(base_color)
            color.setAlpha(round(base_color.alpha() * alpha_scale))
            width_factor = 0.20 if rank_idx == 0 else (0.14 if rank_idx == 1 else 0.11)
            self._draw_arrow(
                painter,
                ev.move_uci,
                w,
                h,
                color=color,
                shaft_width=max(4.0, sq_size * width_factor),
                dashed=False,
            )

        # Draw dashed violet arrow for Lc0 strategic divergence.
        if result.strategic_move and result.strategic_move != result.best_move:
            lc0_color = QColor(LC0_STRATEGIC_COLOR)
            lc0_color.setAlpha(round(LC0_STRATEGIC_COLOR.alpha() * alpha_scale))
            self._draw_arrow(
                painter,
                result.strategic_move,
                w,
                h,
                color=lc0_color,
                shaft_width=max(4.0, sq_size * 0.16),
                dashed=True,
            )

        # Draw visual Premove / Ponder arrow during opponent's turn when enabled.
        premove = self._cached_premove
        if premove is not None:
            pre_color = (
                PREMOVE_SAFE_COLOR if premove.is_safe else PREMOVE_CONDITIONAL_COLOR
            )
            self._draw_arrow(
                painter,
                premove.premove_uci,
                w,
                h,
                color=pre_color,
                shaft_width=max(4.0, sq_size * 0.18),
                dashed=not premove.is_safe,
            )

        self._draw_hud_pill(painter, self._cached_hud_lines)
        painter.end()

    def _draw_arrow(
        self,
        painter: QPainter,
        move_uci: str,
        width: float,
        height: float,
        *,
        color: QColor,
        shaft_width: float,
        dashed: bool,
        step_label: str | None = None,
    ) -> None:
        if len(move_uci) < 4:
            return
        try:
            x1, y1, x2, y2 = uci_to_arrow_coords(
                move_uci, width, height, self._orientation
            )
        except ValueError:
            return

        dx = x2 - x1
        dy = y2 - y1
        length = math.hypot(dx, dy)
        if length < 1e-3:
            return

        ux, uy = dx / length, dy / length
        head_len = min(length * 0.42, shaft_width * 2.15)
        head_w = shaft_width * 1.15
        end_shaft_x = x2 - ux * head_len
        end_shaft_y = y2 - uy * head_len

        # Subtle dark outline keeps arrows crisp over both light and dark squares.
        outline_pen = QPen(QColor(15, 23, 42, 95), shaft_width + 2.5)
        outline_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        outline_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        if dashed:
            outline_pen.setStyle(Qt.PenStyle.DashLine)
            outline_pen.setDashPattern([2.0, 1.8])
        painter.setPen(outline_pen)
        painter.drawLine(QPointF(x1, y1), QPointF(end_shaft_x, end_shaft_y))

        pen = QPen(color, shaft_width)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        if dashed:
            pen.setStyle(Qt.PenStyle.DashLine)
            pen.setDashPattern([2.0, 1.8])
        painter.setPen(pen)
        painter.drawLine(QPointF(x1, y1), QPointF(end_shaft_x, end_shaft_y))

        # Triangular arrowhead
        px, py = -uy, ux
        tip = QPointF(x2, y2)
        left_pt = QPointF(end_shaft_x + px * head_w, end_shaft_y + py * head_w)
        right_pt = QPointF(end_shaft_x - px * head_w, end_shaft_y - py * head_w)
        painter.setPen(QPen(QColor(15, 23, 42, 90), 1.2))
        painter.setBrush(color)
        painter.drawPolygon(QPolygonF([tip, left_pt, right_pt]))

        if step_label:
            badge_x = x1 + dx * 0.52
            badge_y = y1 + dy * 0.52
            self._draw_step_badge(painter, badge_x, badge_y, step_label, color)

    def _draw_step_badge(
        self,
        painter: QPainter,
        cx: float,
        cy: float,
        label: str,
        color: QColor,
    ) -> None:
        radius = 9.0
        bg = QColor(color)
        bg.setAlpha(230)
        painter.setPen(QPen(QColor(15, 23, 42, 220), 1.5))
        painter.setBrush(bg)
        painter.drawEllipse(QPointF(cx, cy), radius, radius)

        painter.setFont(self._badge_font)
        painter.setPen(QColor(15, 23, 42, 245))
        painter.drawText(
            QRectF(cx - radius, cy - radius, radius * 2, radius * 2),
            Qt.AlignmentFlag.AlignCenter,
            label,
        )

    def _build_hud_lines(
        self,
        result: AnalysisResult,
        *,
        my_turn: bool,
        premove: PremoveSuggestion | None = None,
    ) -> list[tuple[str, QColor]]:
        lines_text: list[tuple[str, QColor]] = []
        turn_label = "YOUR TURN" if my_turn else "OPP TURN"
        side_label = "Black" if self._orientation == "black" else "White"

        # Player-perspective advantage header.
        adv_color = QColor(226, 232, 240, 245)  # slate (balanced)
        adv_str = ""
        if result.lines:
            top_ev = min(result.lines, key=lambda e: e.multipv)
            p_cp, p_mate = eval_for_player(result.fen, top_ev, self._orientation)
            if p_mate is not None:
                adv_str = f"M{p_mate}" if p_mate > 0 else f"-M{abs(p_mate)}"
                adv_color = (
                    QColor(52, 211, 153, 250)
                    if p_mate > 0
                    else QColor(251, 113, 133, 250)
                )
            elif p_cp is not None:
                adv_str = f"{p_cp / 100.0:+.2f}"
                if p_cp >= 50:
                    adv_color = QColor(52, 211, 153, 250)   # emerald advantage
                elif p_cp <= -50:
                    adv_color = QColor(251, 113, 133, 250)  # rose disadvantage

        you_header = f"YOU ({side_label})"
        if adv_str:
            you_header = f"{you_header} {adv_str}"
        you_header = f"{you_header}  •  {turn_label}"
        lines_text.append((you_header, adv_color))

        sub_header = _tier_badge(result.tier, result.depth, target_elo=result.target_elo)
        player_wdl = wdl_for_player(
            result.fen, result.strategic_wdl or result.wdl, self._orientation
        )
        wdl_str = format_wdl_text(player_wdl)
        if wdl_str:
            sub_header = f"{sub_header}  |  {wdl_str}"
        lines_text.append((sub_header, QColor(148, 163, 184, 240)))

        for ev in sorted(result.lines, key=lambda e: e.multipv)[:3]:
            idx = max(0, ev.multipv - 1)
            dot_color = STOCKFISH_ARROW_COLORS[min(idx, len(STOCKFISH_ARROW_COLORS) - 1)]
            p_cp, p_mate = eval_for_player(result.fen, ev, self._orientation)
            if ev.source in {"syzygy_local", "syzygy_api"}:
                if p_cp and p_cp > 0:
                    score_str = f"TB W ({ev.dtz})" if ev.dtz is not None else "TB W"
                elif p_cp and p_cp < 0:
                    score_str = f"TB L ({ev.dtz})" if ev.dtz is not None else "TB L"
                else:
                    score_str = "TB D"
            elif p_mate is not None:
                score_str = f"M{p_mate}" if p_mate > 0 else f"-M{abs(p_mate)}"
            elif p_cp is not None:
                score_str = f"{p_cp / 100.0:+.2f}"
            else:
                score_str = "book"
            san_str = format_san_line(result.fen, ev.pv, max_plies=4)
            tag_suffix = ""
            if idx == 0 and result.tactical_tags:
                tag_suffix = f"  [{result.tactical_tags[0]}]"
            lines_text.append((f"{score_str:>6}  {san_str}{tag_suffix}", dot_color))

        if (
            self._show_threat
            and result.threat is not None
            and result.threat.is_meaningful
            and result.threat.move_uci
        ):
            threat_label = result.threat.move_san or result.threat.move_uci
            lines_text.append((f"⚠ Threat: {threat_label}", THREAT_ARROW_COLOR))

        if result.strategic_move and result.strategic_move != result.best_move:
            lc0_san = format_san_line(result.fen, (result.strategic_move,), max_plies=1)
            lines_text.append((f"   Lc0  {lc0_san}", LC0_STRATEGIC_COLOR))

        if premove is not None:
            if premove.is_safe:
                lines_text.append(
                    (
                        f"PRE ★  {premove.premove_san} (if {premove.opp_move_san})",
                        PREMOVE_SAFE_COLOR,
                    )
                )
            else:
                lines_text.append(
                    (
                        f"  PRE  if {premove.opp_move_san} → {premove.premove_san}",
                        PREMOVE_CONDITIONAL_COLOR,
                    )
                )
        return lines_text

    def _draw_hud_pill(
        self,
        painter: QPainter,
        lines_text: list[tuple[str, QColor]],
    ) -> None:
        if not lines_text:
            return
        painter.setFont(self._hud_font)
        fm = painter.fontMetrics()

        padding_x = 10
        padding_y = 7
        line_h = fm.height() + 2
        max_w = max(fm.horizontalAdvance(text) for text, _ in lines_text)
        pill_w = max_w + padding_x * 2
        pill_h = len(lines_text) * line_h + padding_y * 2

        pill_rect = QRectF(8, 8, pill_w, pill_h)
        path = QPainterPath()
        path.addRoundedRect(pill_rect, 8, 8)
        painter.setPen(QPen(QColor(255, 255, 255, 45), 1))
        painter.setBrush(QColor(15, 23, 42, 205))
        painter.drawPath(path)

        y = 8 + padding_y + fm.ascent()
        for row_idx, (text, color) in enumerate(lines_text):
            painter.setFont(self._hud_bold_font if row_idx == 0 else self._hud_font)
            painter.setPen(color)
            painter.drawText(QPointF(8 + padding_x, y), text)
            y += line_h

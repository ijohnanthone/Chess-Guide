"""Global keyboard hotkeys powered by pynput."""

from __future__ import annotations

import logging
from typing import Any, Callable

from pynput import keyboard

logger = logging.getLogger(__name__)

HOTKEY_TOGGLE_OVERLAY = "<ctrl>+<shift>+h"
HOTKEY_RECALIBRATE = "<ctrl>+<shift>+r"
HOTKEY_FLIP_TURN = "<ctrl>+<shift>+t"
HOTKEY_TOGGLE_MULTIPV = "<ctrl>+<shift>+m"
HOTKEY_TOGGLE_LC0 = "<ctrl>+<shift>+l"
HOTKEY_TOGGLE_THREAT = "<ctrl>+<shift>+e"
HOTKEY_TOGGLE_LINE = "<ctrl>+<shift>+p"
HOTKEY_CYCLE_ELO = "<ctrl>+<shift>+s"
HOTKEY_TOGGLE_MAX_PLUS = "<ctrl>+<alt>+<shift>+x"

Callback = Callable[[], None]
ListenerFactory = Callable[[dict[str, Callback]], Any]


def _default_listener_factory(bindings: dict[str, Callback]) -> Any:
    return keyboard.GlobalHotKeys(bindings)


def _safe_wrap(name: str, fn: Callback) -> Callback:
    def wrapped() -> None:
        try:
            fn()
        except Exception as exc:
            logger.warning("Global hotkey '%s' callback failed: %s", name, exc)

    return wrapped


class HotkeyManager:
    """Manages global ChessLens hotkeys on a background pynput listener thread."""

    def __init__(
        self,
        *,
        on_toggle_overlay: Callback,
        on_recalibrate: Callback,
        on_flip_turn: Callback,
        on_toggle_multipv: Callback,
        on_toggle_lc0: Callback,
        on_toggle_threat: Callback | None = None,
        on_toggle_line: Callback | None = None,
        on_cycle_elo: Callback | None = None,
        on_toggle_max_plus: Callback | None = None,
        listener_factory: ListenerFactory | None = None,
    ) -> None:
        self._listener_factory = listener_factory or _default_listener_factory
        self._bindings: dict[str, Callback] = {
            HOTKEY_TOGGLE_OVERLAY: _safe_wrap("toggle_overlay", on_toggle_overlay),
            HOTKEY_RECALIBRATE: _safe_wrap("recalibrate", on_recalibrate),
            HOTKEY_FLIP_TURN: _safe_wrap("flip_turn", on_flip_turn),
            HOTKEY_TOGGLE_MULTIPV: _safe_wrap("toggle_multipv", on_toggle_multipv),
            HOTKEY_TOGGLE_LC0: _safe_wrap("toggle_lc0", on_toggle_lc0),
        }
        if on_toggle_threat is not None:
            self._bindings[HOTKEY_TOGGLE_THREAT] = _safe_wrap(
                "toggle_threat", on_toggle_threat
            )
        if on_toggle_line is not None:
            self._bindings[HOTKEY_TOGGLE_LINE] = _safe_wrap(
                "toggle_line", on_toggle_line
            )
        if on_cycle_elo is not None:
            self._bindings[HOTKEY_CYCLE_ELO] = _safe_wrap(
                "cycle_elo", on_cycle_elo
            )
        if on_toggle_max_plus is not None:
            self._bindings[HOTKEY_TOGGLE_MAX_PLUS] = _safe_wrap(
                "toggle_max_plus", on_toggle_max_plus
            )
        self._listener: Any | None = None

    @property
    def bindings(self) -> dict[str, Callback]:
        return dict(self._bindings)

    @property
    def is_running(self) -> bool:
        return self._listener is not None

    def start(self) -> None:
        if self._listener is not None:
            return
        listener = self._listener_factory(dict(self._bindings))
        listener.daemon = True
        listener.start()
        self._listener = listener

    def stop(self) -> None:
        listener = self._listener
        if listener is None:
            return
        self._listener = None
        try:
            listener.stop()
        except Exception as exc:
            logger.debug("Error stopping hotkey listener: %s", exc)

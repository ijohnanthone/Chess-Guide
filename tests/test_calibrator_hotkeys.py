"""Unit tests for BoardCalibrator DPI conversion and HotkeyManager (Milestone 4)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QRect

from src.calibrator import convert_selection_to_physical
from src.config import load_config, save_config
from src.hotkeys import (
    HOTKEY_FLIP_TURN,
    HOTKEY_RECALIBRATE,
    HOTKEY_TOGGLE_LC0,
    HOTKEY_TOGGLE_LINE,
    HOTKEY_TOGGLE_MULTIPV,
    HOTKEY_TOGGLE_OVERLAY,
    HOTKEY_TOGGLE_THREAT,
    HotkeyManager,
)
from src.models import AppConfig


class _FakeListener:
    def __init__(self, bindings: dict[str, Callable[[], None]]) -> None:
        self.bindings = bindings
        self.started = False
        self.stopped = False
        self.daemon = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True


@pytest.mark.parametrize("dpr", [1.0, 1.25, 1.5])
def test_calibrator_converts_logical_drag_and_persists_config(
    tmp_path: Path, dpr: float
) -> None:
    # Even a reversed drag (bottom-right to top-left) normalizes cleanly.
    drag = QRect(600, 600, -400, -400)
    phys = convert_selection_to_physical(
        drag,
        dpr=dpr,
        screen_logical_origin=(0, 0),
    )
    assert phys.left == round(200 * dpr)
    assert phys.top == round(200 * dpr)
    assert phys.width == round(400 * dpr)
    assert phys.height == round(400 * dpr)
    assert phys.dpi_scale == pytest.approx(dpr)

    cfg_path = tmp_path / "config.json"
    save_config(AppConfig(board_rect=phys), cfg_path)
    loaded = load_config(cfg_path)
    assert loaded.board_rect == phys


def test_hotkey_manager_registers_all_bindings_and_isolates_errors() -> None:
    hits: list[str] = []
    created: list[_FakeListener] = []

    def factory(bindings: dict[str, Callable[[], None]]) -> _FakeListener:
        listener = _FakeListener(bindings)
        created.append(listener)
        return listener

    def boom() -> None:
        hits.append("lc0_boom")
        raise RuntimeError("transient error")

    mgr = HotkeyManager(
        on_toggle_overlay=lambda: hits.append("overlay"),
        on_recalibrate=lambda: hits.append("recalibrate"),
        on_flip_turn=lambda: hits.append("flip_turn"),
        on_toggle_multipv=lambda: hits.append("multipv"),
        on_toggle_lc0=boom,
        on_toggle_threat=lambda: hits.append("threat"),
        on_toggle_line=lambda: hits.append("line"),
        listener_factory=factory,
    )
    mgr.start()
    assert mgr.is_running
    assert len(created) == 1
    listener = created[0]
    assert listener.started is True
    assert listener.daemon is True

    expected_keys = {
        HOTKEY_TOGGLE_OVERLAY,
        HOTKEY_RECALIBRATE,
        HOTKEY_FLIP_TURN,
        HOTKEY_TOGGLE_MULTIPV,
        HOTKEY_TOGGLE_LC0,
        HOTKEY_TOGGLE_THREAT,
        HOTKEY_TOGGLE_LINE,
    }
    assert set(listener.bindings.keys()) == expected_keys

    for key in (
        HOTKEY_TOGGLE_OVERLAY,
        HOTKEY_RECALIBRATE,
        HOTKEY_FLIP_TURN,
        HOTKEY_TOGGLE_MULTIPV,
        HOTKEY_TOGGLE_LC0,
        HOTKEY_TOGGLE_THREAT,
        HOTKEY_TOGGLE_LINE,
    ):
        listener.bindings[key]()

    assert hits == [
        "overlay",
        "recalibrate",
        "flip_turn",
        "multipv",
        "lc0_boom",
        "threat",
        "line",
    ]

    mgr.stop()
    mgr.stop()  # idempotent
    assert not mgr.is_running
    assert listener.stopped is True

"""Unit tests for FloatingControlBar and rotating file logging."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
from unittest.mock import patch

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from src.controls import FloatingControlBar
from src.main import configure_logging


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app  # type: ignore[return-value]


def test_floating_control_bar_emits_all_button_signals(qapp: QApplication) -> None:
    bar = FloatingControlBar()
    events: list[str] = []

    bar.auto_detect_clicked.connect(lambda: events.append("auto"))
    bar.select_area_clicked.connect(lambda: events.append("select"))
    bar.scan_clicked.connect(lambda: events.append("scan"))
    bar.flip_turn_clicked.connect(lambda: events.append("flip"))
    bar.toggle_overlay_clicked.connect(lambda: events.append("overlay"))
    bar.toggle_pause_clicked.connect(lambda: events.append("pause"))

    bar._auto_btn.click()
    bar._select_btn.click()
    bar._scan_btn.click()
    bar._flip_btn.click()
    bar._overlay_btn.click()
    bar._pause_btn.click()

    assert events == ["auto", "select", "scan", "flip", "overlay", "pause"]
    bar.close()


def test_floating_control_bar_status_and_state_updates(qapp: QApplication) -> None:
    bar = FloatingControlBar()

    bar.set_status("thinking", "d21")
    assert bar.status_state == "thinking"
    assert "Thinking d21" in bar.status_text

    bar.set_paused(True)
    assert bar.status_state == "paused"
    assert bar._pause_btn.text() == "Play"

    bar.set_paused(False)
    assert bar.status_state == "idle"
    assert bar._pause_btn.text() == "Pause"

    bar.set_overlay_visible(False)
    assert bar._overlay_btn.text() == "Show"
    bar.set_overlay_visible(True)
    assert bar._overlay_btn.text() == "Hide"

    bar.set_detecting(True)
    assert bar._auto_btn.isEnabled() is False
    bar.set_detecting(False)
    assert bar._auto_btn.isEnabled() is True

    bar.close()


def test_floating_control_bar_applies_capture_exclusion(qapp: QApplication) -> None:
    bar = FloatingControlBar()
    with (
        patch("src.controls.apply_capture_exclusion", return_value=True) as mock_excl,
        patch("src.controls._apply_no_activate_style", return_value=True) as mock_noact,
    ):
        assert bar.ensure_capture_exclusion() is True
        assert bar.capture_excluded is True
        mock_excl.assert_called_once()
        mock_noact.assert_called_once()
    bar.close()


def test_configure_logging_writes_to_file_without_stream_handler(tmp_path: Path) -> None:
    log_file = tmp_path / "chesslens.log"
    configure_logging(log_file)
    try:
        root = logging.getLogger()
        assert len(root.handlers) == 1
        assert isinstance(root.handlers[0], RotatingFileHandler)
        logging.getLogger("chesslens.test").info("hello file log")
        root.handlers[0].flush()
        assert "hello file log" in log_file.read_text(encoding="utf-8")
    finally:
        for h in list(logging.getLogger().handlers):
            h.close()
            logging.getLogger().removeHandler(h)


def test_floating_control_bar_cycles_elo_presets(qapp: QApplication) -> None:
    bar = FloatingControlBar()
    emitted: list[int | None] = []
    bar.elo_changed.connect(emitted.append)

    assert bar.target_elo == 2500
    assert bar._elo_btn.text() == "2500"

    for expected in (500, 800, 1000, 1500, 2000, 2500):
        bar._elo_btn.click()
        assert bar.target_elo == expected
        assert bar._elo_btn.text() == str(expected)

    assert emitted == [500, 800, 1000, 1500, 2000, 2500]

    # Right-click toggles Max+ (None) <-> 2500.
    bar._elo_btn.right_clicked.emit()
    assert bar.target_elo is None
    assert bar._elo_btn.text() == "Max+"
    bar._elo_btn.right_clicked.emit()
    assert bar.target_elo == 2500
    assert bar._elo_btn.text() == "2500"
    bar.close()

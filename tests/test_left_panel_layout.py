"""Left column scrolls; window level sits above the image.

Uses the offscreen Qt platform from conftest.py. No visible display server.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from PyQt5.QtGui import QTextCursor
from PyQt5.QtWidgets import (
    QApplication,
    QAction,
    QGroupBox,
    QLabel,
    QPushButton,
    QScrollArea,
    QSplitter,
)

from mvc.views.log_level import LogLevel
from mvc.views.thermometry_view import (
    LOG_RECORD_LIMIT,
    FolderSelectionDialog,
    ThermometryView,
    load_stylesheet,
    stylesheet_path,
)


if QApplication.instance() is None:
    _QT_APP = QApplication([])
else:
    _QT_APP = QApplication.instance()

_SLACK = 2


def _show(view, width, height):
    view.resize(width, height)
    view.show()
    _QT_APP.processEvents()
    # Fonts and styles can change layout minimums after the first show.
    view._freeze_left_panel_minimum()
    view.left_panel.updateGeometry()
    view.left_panel_scroll.updateGeometry()
    _QT_APP.processEvents()


def _left_scroll(view):
    scrolls = [
        area
        for area in view.findChildren(QScrollArea)
        if area.objectName() == "left_panel_scroll"
    ]
    assert len(scrolls) == 1
    return scrolls[0]


def _nearest_group(widget):
    parent = widget.parent()
    while parent is not None:
        if isinstance(parent, QGroupBox):
            return parent
        parent = parent.parent()
    return None


def _box_in(widget, ancestor):
    """Return top, bottom, left, right of widget mapped into ancestor."""
    top_left = widget.mapTo(ancestor, widget.rect().topLeft())
    return (
        top_left.y(),
        top_left.y() + widget.height(),
        top_left.x(),
        top_left.x() + widget.width(),
    )


def _assert_fully_in_viewport(widget, viewport):
    top, bottom, left, right = _box_in(widget, viewport)
    name = widget.objectName() or type(widget).__name__
    assert top >= -_SLACK, (name, top)
    assert bottom <= viewport.height() + _SLACK, (
        name,
        bottom,
        viewport.height(),
    )
    assert left >= -_SLACK, (name, left)
    assert right <= viewport.width() + _SLACK, (name, right, viewport.width())


def _scroll_into_view(scroll, widget):
    """Move the vertical bar so widget lies fully inside the viewport."""
    bar = scroll.verticalScrollBar()
    top, bottom, _, _ = _box_in(widget, scroll.widget())
    viewport_h = scroll.viewport().height()
    target = top
    if bottom - target > viewport_h:
        target = max(0, bottom - viewport_h)
    bar.setValue(int(max(bar.minimum(), min(bar.maximum(), target))))
    _QT_APP.processEvents()
    return bar.value()


def _assert_visible_without_scrolling(view, scroll, controls):
    bar = scroll.verticalScrollBar()
    assert bar.value() == 0
    # The column is wide enough for its rows, so nothing is clipped sideways.
    assert scroll.horizontalScrollBar().maximum() == 0
    viewport = scroll.viewport()
    for widget in controls:
        assert widget.height() >= 20
        assert widget.width() >= 20
        _assert_fully_in_viewport(widget, viewport)


def _titled(view, title):
    groups = [group for group in view.findChildren(QGroupBox) if group.title() == title]
    assert len(groups) == 1, title
    return groups[0]


def test_left_panel_scroll_keeps_window_controls_visible():
    view = ThermometryView()
    try:
        scroll = _left_scroll(view)
        assert scroll.widget() is view.left_panel
        assert scroll.minimumWidth() >= 320

        splitters = [
            splitter
            for splitter in view.findChildren(QSplitter)
            if splitter.widget(0) is scroll
        ]
        assert len(splitters) == 1
        splitter = splitters[0]
        # Left column cannot be dragged to 0; the image pane still can.
        assert splitter.isCollapsible(0) is False
        assert splitter.isCollapsible(1) is True

        controls = (
            view.window_center_input,
            view.window_width_input,
            view.auto_window_button,
        )

        _show(view, 1200, 800)
        for widget in controls:
            assert widget.isEnabled()
            assert widget.height() >= 20

        window_group = _nearest_group(view.window_center_input)
        assert window_group is not None and window_group.title() == "Window"
        assert _nearest_group(view.window_width_input) is window_group
        assert _nearest_group(view.auto_window_button) is window_group
        assert not scroll.widget().isAncestorOf(window_group)

        load_group = _titled(view, "1 Load")
        process_group = _titled(view, "2 Process")
        results_group = _titled(view, "3 Results")
        for gone in ("Two-frame temperature", "Processing Options", "Sequence", "Actions"):
            assert _titled_count(view, gone) == 0
        load_top, _, _, _ = _box_in(load_group, view.left_panel)
        process_top, _, _, _ = _box_in(process_group, view.left_panel)
        results_top, _, _, _ = _box_in(results_group, view.left_panel)
        assert load_top < process_top < results_top
        assert load_group.isAncestorOf(view.load_baseline_button)
        assert load_group.isAncestorOf(view.load_sequence_button)
        assert load_group.isAncestorOf(view.load_b0_button)
        assert process_group.isAncestorOf(view.original_temp_input)
        assert process_group.isAncestorOf(view.calc_button)
        assert process_group.isAncestorOf(view.cinema_button)
        assert process_group.isAncestorOf(view.registration_site_combo)
        assert results_group.isAncestorOf(view.thermostat_button)
        assert results_group.isAncestorOf(view.save_button)
        assert results_group.isAncestorOf(view.clear_button)
        assert view.registration_site_combo.currentText() == "Abdomen"
        hint = load_group.findChild(QLabel, "loadHint")
        assert hint is not None
        assert "first frame" in hint.text()
        assert "Cinema" in hint.text()

        right = view.canvas.parentWidget()
        toolbar_bottom = _box_in(view.toolbar, right)[1]
        window_top, window_bottom, _, _ = _box_in(window_group, right)
        canvas_top, _, _, _ = _box_in(view.canvas, right)
        assert toolbar_bottom <= window_top + _SLACK
        assert window_bottom <= canvas_top + _SLACK

        paired_buddies = set()
        for label in window_group.findChildren(QLabel):
            buddy = label.buddy()
            if buddy is None:
                continue
            label_top, label_bottom, _, label_right = _box_in(label, window_group)
            spin_top, spin_bottom, spin_left, _ = _box_in(buddy, window_group)
            assert label_right <= spin_left + _SLACK
            assert label_top < spin_bottom and spin_top < label_bottom
            paired_buddies.add(buddy)
        assert view.window_center_input in paired_buddies
        assert view.window_width_input in paired_buddies

        _, button_bottom, _, _ = _box_in(view.auto_window_button, window_group)
        assert button_bottom <= window_group.height() + _SLACK
        assert view.auto_window_button.height() >= 20

        _show(view, 1200, 480)
        for widget in controls:
            assert widget.isEnabled()
            assert widget.height() >= 20
            assert not scroll.widget().isAncestorOf(widget)
        viewport = scroll.viewport()
        content_height = max(
            view.left_panel.minimumHeight(),
            view.left_panel.sizeHint().height(),
        )
        if content_height > viewport.height() + _SLACK:
            assert scroll.verticalScrollBar().maximum() > 0
            assert _scroll_into_view(scroll, results_group) > 0
            _assert_fully_in_viewport(view.clear_button, scroll.viewport())
        window_top, window_bottom, _, _ = _box_in(window_group, right)
        canvas_top, _, _, _ = _box_in(view.canvas, right)
        assert window_bottom <= canvas_top + _SLACK

        button_text = [button.text() for button in view.findChildren(QPushButton)]
        assert "Load Baseline Sequence" in button_text
        assert "Load Sequence" in button_text
        assert "Load B0 Map DICOM" in button_text
        for removed in (
            "Load 1st Real DICOM",
            "Load 1st Imaginary DICOM",
            "Load 2nd Real DICOM",
            "Load 2nd Imaginary DICOM",
        ):
            assert removed not in button_text

        for name in (
            "load_baseline_button",
            "load_sequence_button",
            "calc_button",
            "cinema_button",
            "coarse_liver_checkbox",
            "registration_site_combo",
            "original_temp_input",
        ):
            widget = getattr(view, name)
            assert widget is not None
            assert scroll.widget().isAncestorOf(widget)

        assert scroll.horizontalScrollBar().maximum() == 0
        assert not any("Xiaolei" in label.text() for label in view.findChildren(QLabel))
    finally:
        view.close()
        _QT_APP.processEvents()


def _titled_count(view, title):
    return sum(1 for group in view.findChildren(QGroupBox) if group.title() == title)


def test_log_uses_level_not_keywords():
    view = ThermometryView()
    try:
        _show(view, 1200, 800)
        view.update_status("Loaded file sorted by time. Warning Found")
        assert view.log_area.isVisible() is False
        assert "Loaded file" not in view.log_area.toPlainText()

        view.update_status("baseline kept", level=LogLevel.INFO)
        assert view.log_area.isVisible()
        text = view.log_area.toPlainText()
        assert "INFO: baseline kept" in text
        assert "Loaded file" not in text

        view.update_status("trace only", level=LogLevel.DEBUG)
        assert "trace only" not in view.log_area.toPlainText()
        view.log_level_combo.setCurrentIndex(0)
        assert view.log_level_combo.currentData() == LogLevel.DEBUG
        shown = view.log_area.toPlainText()
        assert "DEBUG: trace only" in shown
        assert "INFO: baseline kept" in shown

        view.log_level_combo.setCurrentIndex(2)
        warning_only = view.log_area.toPlainText()
        assert "baseline kept" not in warning_only
        view.update_status("registration weak", level=LogLevel.WARNING)
        assert "WARNING: registration weak" in view.log_area.toPlainText()
    finally:
        view.close()
        _QT_APP.processEvents()


def test_import_dialog_hint_is_one_line_with_a_tooltip():
    dialog = FolderSelectionDialog()
    try:
        hints = [label for label in dialog.findChildren(QLabel) if label.objectName() == "dialogHint"]
        assert len(hints) == 1
        hint = hints[0]
        assert "\n" not in hint.text()
        assert "Ctrl" in hint.text()
        assert ".dcm" in hint.text()
        assert "recursively" in hint.text()
        assert hint.toolTip()
        assert "Add Folder" in hint.toolTip()
        for label in dialog.findChildren(QLabel):
            assert "0066cc" not in label.styleSheet()
            assert "font-weight" not in label.styleSheet()
        numbered = [
            label.text()
            for label in dialog.findChildren(QLabel)
            if label.text().startswith(("1.", "2.", "3.", "4."))
        ]
        assert numbered == []
    finally:
        dialog.close()
        _QT_APP.processEvents()


def test_about_holds_the_author_and_load_menu_is_not_duplicated(monkeypatch):
    shown = {}

    def about(_parent, title, text):
        shown["title"] = title
        shown["text"] = text

    monkeypatch.setattr(
        "mvc.views.thermometry_view.QMessageBox.about",
        about,
    )
    view = ThermometryView()
    try:
        view.show_about()
        assert shown["title"] == "About MR Thermometry"
        assert "Xiaolei Zhu" in shown["text"]
        assert "zxl1412@gmail.com" in shown["text"]
        assert "Not a treatment endpoint." in shown["text"]
        assert not any("Xiaolei" in label.text() for label in view.findChildren(QLabel))

        menus = {}
        for action in view.menuBar().actions():
            menu = action.menu()
            if menu is not None:
                menus[menu.title().replace("&", "")] = menu
        assert "Batch" not in menus
        assert "Help" in menus
        load_menu = None
        for action in menus["File"].actions():
            child = action.menu()
            if child is not None and child.title().replace("&", "") == "Load":
                load_menu = child
        assert load_menu is not None
        load_texts = [action.text() for action in load_menu.actions()]
        assert load_texts == [
            "Load Baseline Sequence",
            "Load Sequence",
            "Load B0 Map DICOM",
        ]
        tool_texts = [action.text() for action in menus["Tools"].actions()]
        assert "Cinema" in tool_texts
        assert "Thermostat" in tool_texts
        about = [
            action
            for action in menus["Help"].actions()
            if action.text() == "About"
        ]
        assert len(about) == 1
        about[0].trigger()
        assert shown["title"] == "About MR Thermometry"
        action_text = [action.text() for action in view.findChildren(QAction)]
        assert action_text.count("Load Baseline Sequence") == 1
        assert action_text.count("Load Sequence") == 1
        assert action_text.count("Cinema") == 1
        assert action_text.count("Thermostat") == 1
        sheet = view.styleSheet()
        assert "font-size: 10pt" in sheet
        assert "#0066cc" not in sheet
        assert "#444444" not in sheet
    finally:
        view.close()
        _QT_APP.processEvents()


def test_log_append_keeps_a_cursor_and_reset_drops_old_lines():
    view = ThermometryView()
    try:
        _show(view, 800, 600)
        view.update_status("one", level=LogLevel.INFO)
        view.update_status("two", level=LogLevel.INFO)
        cursor = view.log_area.textCursor()
        cursor.setPosition(2)
        view.log_area.setTextCursor(cursor)
        view.update_status("three", level=LogLevel.INFO)
        assert view.log_area.textCursor().position() == 2
        assert "one" in view.log_area.toPlainText()
        assert "three" in view.log_area.toPlainText()

        view.show_error("boom")
        assert "ERROR: boom" in view.log_area.toPlainText()
        assert view.statusBar.currentMessage() == "three"
        with pytest.raises(TypeError):
            view.update_status("nope", level="INFO")
        assert view.statusBar.currentMessage() == "three"
        assert "nope" not in view.log_area.toPlainText()

        view.reset_ui()
        assert "one" not in view.log_area.toPlainText()
        assert view.log_area.isVisible() is False
    finally:
        view.close()
        _QT_APP.processEvents()


def test_log_drops_lines_past_the_cap(monkeypatch):
    monkeypatch.setattr(
        "mvc.views.thermometry_view.LOG_RECORD_LIMIT",
        3,
    )
    assert LOG_RECORD_LIMIT == 400
    view = ThermometryView()
    try:
        _show(view, 800, 600)
        view.update_status("one", level=LogLevel.INFO)
        view.update_status("two", level=LogLevel.INFO)
        view.update_status("three", level=LogLevel.INFO)
        plain = view.log_area.toPlainText()
        marker = plain.index("two")
        cursor = view.log_area.textCursor()
        cursor.setPosition(marker)
        cursor.setPosition(marker + 3, QTextCursor.KeepAnchor)
        view.log_area.setTextCursor(cursor)
        view.update_status("four", level=LogLevel.INFO)
        assert [item[2] for item in view._log_records] == ["two", "three", "four"]
        assert "one" not in view.log_area.toPlainText()
        assert view.log_area.textCursor().selectedText() == "two"
    finally:
        view.close()
        _QT_APP.processEvents()


def test_a_multiline_record_is_dropped_as_a_whole(monkeypatch):
    monkeypatch.setattr(
        "mvc.views.thermometry_view.LOG_RECORD_LIMIT",
        2,
    )
    view = ThermometryView()
    try:
        _show(view, 800, 600)
        view.show_error("Could not identify image type:\nproblem A")
        view.update_status("kept", level=LogLevel.INFO)
        view.update_status("next", level=LogLevel.INFO)
        text = view.log_area.toPlainText()
        assert "problem A" not in text
        assert "Could not identify" not in text
        assert "kept" in text
        assert "next" in text
        assert [item[2] for item in view._log_records] == ["kept", "next"]
    finally:
        view.close()
        _QT_APP.processEvents()


def test_a_selection_that_crosses_a_dropped_record_does_not_grow(monkeypatch):
    monkeypatch.setattr(
        "mvc.views.thermometry_view.LOG_RECORD_LIMIT",
        2,
    )
    view = ThermometryView()
    try:
        _show(view, 800, 600)
        view.update_status("drop-me", level=LogLevel.INFO)
        view.update_status("kept", level=LogLevel.INFO)
        plain = view.log_area.toPlainText()
        kept_at = plain.index("kept")
        cursor = view.log_area.textCursor()
        cursor.setPosition(2)
        cursor.setPosition(kept_at + 2, QTextCursor.KeepAnchor)
        view.log_area.setTextCursor(cursor)
        view.update_status("next", level=LogLevel.INFO)
        text = view.log_area.toPlainText()
        caret = view.log_area.textCursor()
        assert caret.selectedText() == ""
        assert text[caret.position():].startswith("pt")
        assert "drop-me" not in text
    finally:
        view.close()
        _QT_APP.processEvents()


def test_dropping_a_hidden_debug_line_keeps_the_info_line(monkeypatch):
    monkeypatch.setattr(
        "mvc.views.thermometry_view.LOG_RECORD_LIMIT",
        2,
    )
    view = ThermometryView()
    try:
        _show(view, 800, 600)
        view.update_status("hidden", level=LogLevel.DEBUG)
        view.update_status("visible", level=LogLevel.INFO)
        view.update_status("also", level=LogLevel.INFO)
        text = view.log_area.toPlainText()
        assert text.index("visible") < text.index("also")
        assert "hidden" not in text
        assert [item[2] for item in view._log_records] == ["visible", "also"]
    finally:
        view.close()
        _QT_APP.processEvents()


def test_missing_stylesheet_does_not_stop_startup(monkeypatch):
    monkeypatch.setattr(
        "mvc.views.thermometry_view.load_stylesheet",
        lambda: "",
    )
    view = ThermometryView()
    try:
        assert view.styleSheet() == ""
    finally:
        view.close()
        _QT_APP.processEvents()


def test_scan_and_auto_window_are_debug_logs(monkeypatch):
    view = ThermometryView()
    try:
        _show(view, 800, 600)

        class _Dialog:
            def __init__(self, *_args, **_kwargs):
                return None

            def exec_(self):
                from PyQt5.QtWidgets import QDialog

                return QDialog.Accepted

            def get_selected_folders(self):
                return ["/tmp/scan"]

            def component_pair(self):
                return None

        monkeypatch.setattr(
            "mvc.views.thermometry_view.FolderSelectionDialog",
            _Dialog,
        )
        view._choose_sequence_import("sequence")
        view.temperature_map = np.ones((4, 4))
        view.on_auto_window_level()
        logged = {(level, message) for level, _timestamp, message in view._log_records}
        assert (LogLevel.DEBUG, "Scanning 1 path(s) for DICOM and NIfTI...") in logged
        assert any(
            level == LogLevel.DEBUG and message.startswith("Auto window:")
            for level, message in logged
        )
    finally:
        view.close()
        _QT_APP.processEvents()


def test_load_stylesheet_is_empty_when_the_file_is_missing(monkeypatch, tmp_path, capsys):
    missing = tmp_path / "absent.qss"
    monkeypatch.setattr(
        "mvc.views.thermometry_view.stylesheet_path",
        lambda: str(missing),
    )
    assert load_stylesheet() == ""
    captured = capsys.readouterr().out
    assert "Stylesheet not found" in captured
    assert str(missing) in captured


def test_stylesheet_path_and_package_data():
    source = stylesheet_path()
    assert source.endswith("thermometry.qss")
    assert "font-size: 10pt" in load_stylesheet()
    setup = (Path(__file__).resolve().parents[1] / "setup.py").read_text()
    assert 'package_data={"mvc.views": ["thermometry.qss"]}' in setup


def test_frozen_stylesheet_path_uses_the_bundle_root(monkeypatch):
    monkeypatch.setattr(sys, "_MEIPASS", "/frozen/root", raising=False)
    assert stylesheet_path().replace("\\", "/") == "/frozen/root/thermometry.qss"

"""Headless checks for the sequence workflow on the main window.

These tests use fake views or an offscreen QApplication.  They do not
require a display server.  One test constructs the real window offscreen
to pin that sequence_busy is derived from the phase and is not stored
on the instance.  The rest do not.
"""

from pathlib import Path

from PyQt5.QtWidgets import QApplication
from pydicom.dataset import Dataset, FileDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from mvc.controllers.advanced_features_controller import AdvancedFeaturesController
from mvc.controllers.thermometry_controller import ThermometryController
from mvc.models.app_state import Action, AppState, Event, Phase
from mvc.controllers.app_phase import commit
from mvc.views.log_level import LogLevel
from mvc.views.thermometry_view import ThermometryView


class _Label:
    def __init__(self):
        self.text = ""

    def setText(self, value):
        self.text = value


class _StatusView:
    def __init__(self):
        self.statuses = []
        self.log_levels = []
        self.errors = []
        self.frame_counts = None
        self.all_real_files = []
        self.all_imag_files = []
        self.sequence_busy = False

    def update_status(self, message, timeout_ms=5000, level=None):
        self.statuses.append(message)
        self.log_levels.append(level)

    def show_error(self, message):
        self.errors.append(message)

    def update_dicom_info(self, _text):
        return None

    def set_frame_counts(self, real_count, imag_count, b0_count=0):
        self.frame_counts = (real_count, imag_count, b0_count)


class _LoadModel:
    def __init__(self):
        self.real1 = None
        self.imag1 = None
        self.real2 = None
        self.imag2 = None
        self.dem_b0_map = None
        self.dicom_header_info = ""

    def load_real1_dicom(self, path):
        self.real1 = path
        return True

    def load_imag1_dicom(self, path):
        self.imag1 = path
        return True

    def load_real2_dicom(self, path):
        self.real2 = path
        return True

    def load_imag2_dicom(self, path):
        self.imag2 = path
        return True

    def load_b0_map(self, path):
        self.dem_b0_map = path
        return True


def _write_dicom(path):
    meta = Dataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    dataset = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    dataset.SOPClassUID = meta.MediaStorageSOPClassUID
    dataset.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    dataset.PatientName = "TEST"
    dataset.Modality = "MR"
    dataset.save_as(
        str(path),
        implicit_vr=False,
        little_endian=True,
        enforce_file_format=True,
    )


def _frame_view():
    view = ThermometryView.__new__(ThermometryView)
    view.frame_count_label = _Label()
    view.sequence_next_label = _Label()
    return view


def test_set_frame_counts_names_the_missing_kind():
    view = _frame_view()

    view.set_frame_counts(4, 0)
    assert view.frame_count_label.text == "Sequence: 4 real, 0 imag (missing: imag)"
    assert "imag" in view.sequence_next_label.text

    view.set_frame_counts(0, 3, 1)
    assert view.frame_count_label.text == (
        "Sequence: 0 real, 3 imag, 1 B0 (missing: real)"
    )
    assert "real" in view.sequence_next_label.text

    view.set_frame_counts(5, 5)
    assert view.frame_count_label.text == "Sequence: 5 real, 5 imag"
    assert "missing" not in view.frame_count_label.text
    assert "Generate Cinema" in view.sequence_next_label.text


def test_cinema_without_a_sequence_names_the_missing_kind():
    view = ThermometryView.__new__(ThermometryView)
    view.errors = []
    view.show_error = view.errors.append
    view.all_real_files = ["r1.dcm"]
    view.all_imag_files = []

    assert view._sequence_ready_for_cinema() is False
    assert "Load Sequence" in view.errors[-1]
    assert "Missing: imag" in view.errors[-1]

    view.all_real_files = []
    view.all_imag_files = []
    assert view._sequence_ready_for_cinema() is False
    assert "Missing: real, imag" in view.errors[-1]

    view.all_real_files = ["r1.dcm"]
    view.all_imag_files = ["i1.dcm"]
    assert view._sequence_ready_for_cinema() is False
    assert "Have 1 real and 1 imaginary" in view.errors[-1]


def test_batch_load_reports_missing_imaginary_frames(tmp_path):
    _write_dicom(Path(tmp_path) / "phase1_REAL.dcm")
    _write_dicom(Path(tmp_path) / "phase2_REAL.dcm")
    view = _StatusView()
    controller = ThermometryController.__new__(ThermometryController)
    controller.view = view
    controller.model = _LoadModel()

    controller.batch_load_dicom([str(tmp_path)])

    assert view.errors == []
    assert view.frame_counts == (2, 0, 0)
    assert any("missing: imag" in message for message in view.statuses)
    assert not any("missing: imaginary" in message for message in view.statuses)


def test_batch_load_reports_both_kinds(tmp_path):
    folder = Path(tmp_path)
    _write_dicom(folder / "phase1_REAL.dcm")
    _write_dicom(folder / "phase2_REAL.dcm")
    _write_dicom(folder / "phase1_IMAG.dcm")
    _write_dicom(folder / "phase2_IMAG.dcm")
    view = _StatusView()
    controller = ThermometryController.__new__(ThermometryController)
    controller.view = view
    controller.model = _LoadModel()

    controller.batch_load_dicom([str(folder)])

    assert view.frame_counts == (2, 2, 0)
    assert any("2 real frames and 2 imaginary frames" in message for message in view.statuses)
    assert not any("missing:" in message for message in view.statuses)


class _Checked:
    def __init__(self, checked):
        self.checked = checked

    def isChecked(self):
        return self.checked


class _Spin:
    def value(self):
        return 37.0


class _Job:
    def __init__(self):
        self.started = False

    def running(self):
        return False

    def start(self, *_args):
        self.started = True


class _Signal:
    def __init__(self):
        self.slots = []

    def connect(self, slot):
        self.slots.append(slot)


class _FakeProgress:
    """Stand-in for QProgressDialog.

    Constructing a real indeterminate QProgressDialog aborts the interpreter
    when pytest has captured stderr, so this test does not open one.
    """

    def __init__(self, *_args, **_kwargs):
        self.canceled = _Signal()
        self.modality = None
        self.modal = None
        self.visible = False
        self.closed = False
        self.title = ""

    def setWindowTitle(self, title):
        self.title = title

    def setWindowModality(self, modality):
        self.modality = modality

    def setModal(self, modal):
        self.modal = modal

    def setMinimumDuration(self, _value):
        return None

    def setAutoClose(self, _value):
        return None

    def setAutoReset(self, _value):
        return None

    def show(self):
        self.visible = True

    def blockSignals(self, _blocked):
        return None

    def close(self):
        self.closed = True


def test_motion_progress_stays_non_modal(monkeypatch):
    from PyQt5.QtCore import Qt
    import mvc.controllers.thermometry_controller as controller_module

    monkeypatch.setattr(controller_module, "QProgressDialog", _FakeProgress)
    controller = ThermometryController.__new__(ThermometryController)
    controller.view = _StatusView()
    controller._wait_cursor = False
    controller._motion_generation = 1
    controller._show_motion_dialog()
    dialog = controller._motion_dialog
    assert isinstance(dialog, _FakeProgress)
    assert dialog.modality == Qt.NonModal
    assert dialog.modal is False
    assert dialog.visible is True
    assert dialog.title == "Motion correction"
    dialog.canceled.slots[0]()
    assert controller._motion_cancelled is True
    assert controller._motion_dialog is None
    assert dialog.closed is True
    assert any("Cancelling motion correction" in message for message in controller.view.statuses)
    cancel_at = next(
        index
        for index, message in enumerate(controller.view.statuses)
        if "Cancelling motion correction" in message
    )
    assert controller.view.log_levels[cancel_at] == LogLevel.DEBUG


class _Widget:
    created = []

    def __init__(self, *args, **kwargs):
        _Widget.created.append(self)
        self.args = args
        self.kwargs = kwargs
        self.children = []
        self.modality = None
        self.modal = None
        self.visible = False
        self.closed = False
        self.deleted = False
        self.signals_blocked = False
        self.clicked = _Signal()
        self.rejected = _Signal()
        self.finished = _Signal()
        self.title = ""
        self._range = None
        self.value = None
        self.text = args[0] if args else ""

    def setWindowTitle(self, title):
        self.title = title

    def setText(self, text):
        self.text = text

    def setWindowModality(self, modality):
        self.modality = modality

    def setModal(self, modal):
        self.modal = modal

    def setFixedSize(self, *_args):
        return None

    def setMinimumSize(self, *_args):
        return None

    def setRange(self, start, end):
        self._range = (start, end)

    def setValue(self, value):
        self.value = value

    def addWidget(self, widget):
        self.children.append(widget)

    def addLayout(self, layout):
        self.children.append(layout)

    def show(self):
        self.visible = True

    def raise_(self):
        return None

    def activateWindow(self):
        return None

    def exec_(self):
        raise AssertionError("dialog must not be application-modal")

    def blockSignals(self, blocked):
        self.signals_blocked = blocked

    def close(self):
        self.closed = True
        if not self.signals_blocked:
            for slot in list(self.finished.slots):
                slot()

    def deleteLater(self):
        self.deleted = True


class _Axes:
    def errorbar(self, *_args, **_kwargs):
        return None

    def fill_between(self, *_args, **_kwargs):
        return None

    def set_xlabel(self, *_args, **_kwargs):
        return None

    def set_ylabel(self, *_args, **_kwargs):
        return None

    def set_title(self, *_args, **_kwargs):
        return None

    def grid(self, *_args, **_kwargs):
        return None

    def legend(self, *_args, **_kwargs):
        return None


def _install_widget_fakes(monkeypatch):
    import mvc.controllers.advanced_features_controller as features

    monkeypatch.setattr(features, "QDialog", _Widget)
    monkeypatch.setattr(features, "QVBoxLayout", _Widget)
    monkeypatch.setattr(features, "QHBoxLayout", _Widget)
    monkeypatch.setattr(features, "QLabel", _Widget)
    monkeypatch.setattr(features, "QProgressBar", _Widget)
    monkeypatch.setattr(features, "QPushButton", _Widget)
    monkeypatch.setattr(features, "FigureCanvas", lambda *_args, **_kwargs: _Widget())
    monkeypatch.setattr(features, "NavigationToolbar", lambda *_args, **_kwargs: _Widget())
    monkeypatch.setattr(features.plt, "subplots", lambda: (object(), _Axes()))


def test_cinema_progress_stays_non_modal_and_keeps_cancel(monkeypatch):
    from PyQt5.QtCore import Qt

    _install_widget_fakes(monkeypatch)
    _Widget.created = []
    view = _StatusView()
    view.all_real_files = ["r0", "r1"]
    view.all_imag_files = ["i0", "i1"]
    view.original_temp_input = _Spin()
    view.gaussian_filter_checkbox = _Checked(False)
    view.b0_correction_checkbox = _Checked(False)
    view.motion_correction_checkbox = _Checked(False)

    controller = AdvancedFeaturesController.__new__(AdvancedFeaturesController)
    controller.view = view
    controller.registrar = None
    controller.registration_config = None
    controller._cinema_stop = None
    controller._cinema_job = _Job()

    controller.generate_cinema()

    dialog = controller.progress_dialog
    assert view.errors == []
    assert controller._cinema_job.started is True
    assert dialog.modality == Qt.NonModal
    assert dialog.modal is False
    assert dialog.visible is True
    cancel = next(widget for widget in _Widget.created if widget.text == "Cancel")
    cancel.clicked.slots[0]()
    assert controller._cinema_stop.is_set()
    generated_at = next(
        index
        for index, message in enumerate(view.statuses)
        if message == "Generating temperature map sequence..."
    )
    assert view.log_levels[generated_at] == LogLevel.DEBUG


def test_cinema_names_a_missing_kind_without_opening_a_dialog():
    view = _StatusView()
    view.all_real_files = ["r0", "r1"]
    view.all_imag_files = []
    controller = AdvancedFeaturesController.__new__(AdvancedFeaturesController)
    controller.view = view

    controller.generate_cinema()

    assert "Load Sequence" in view.errors[-1]
    assert "Missing: imag" in view.errors[-1]


def test_thermostat_curve_returns_while_non_modal(monkeypatch):
    from PyQt5.QtCore import Qt

    _install_widget_fakes(monkeypatch)
    _Widget.created = []
    view = _StatusView()

    class Model:
        def __init__(self):
            self.cleared = 0
            self.temperature_curve_data = {"kept": True}

        def clear_data(self):
            self.cleared += 1
            self.temperature_curve_data = None

    controller = AdvancedFeaturesController.__new__(AdvancedFeaturesController)
    controller.view = view
    controller.thermostat_model = Model()
    curve = {
        "time_points": [0, 1],
        "mean_temps": [37.0, 38.0],
        "std_devs": [0.1, 0.1],
        "min_temps": [36.0, 37.0],
        "max_temps": [38.0, 39.0],
    }

    controller.show_thermostat_dialog(curve)
    first = controller._thermostat_dialog
    assert first.modality == Qt.NonModal
    assert first.modal is False
    assert first.visible is True
    assert controller.thermostat_model.cleared == 0

    controller.show_thermostat_dialog(curve)
    assert controller._thermostat_dialog is not first
    assert first.closed is True
    assert first.deleted is True
    assert controller.thermostat_model.temperature_curve_data == {"kept": True}
    assert controller.thermostat_model.cleared == 0
    controller._thermostat_dialog.close()
    assert controller.thermostat_model.cleared == 1
    assert controller._thermostat_dialog is None

    controller.thermostat_model.save_temperature_curve_data = lambda _path: True
    import mvc.controllers.advanced_features_controller as features

    monkeypatch.setattr(
        features.QFileDialog,
        "getSaveFileName",
        lambda *_args, **_kwargs: ("curve.csv", "csv"),
    )
    # The dialog was closed above, which drops the model. Reopen and save.
    controller.thermostat_model.temperature_curve_data = {"kept": True}
    controller.show_thermostat_dialog(curve)
    save = next(
        widget for widget in reversed(_Widget.created) if widget.text == "Save Data"
    )
    save.clicked.slots[0]()
    saved_at = next(
        index
        for index, message in enumerate(view.statuses)
        if message == "Temperature curve data saved to curve.csv"
    )
    assert view.log_levels[saved_at] == LogLevel.INFO


class _Button:
    def __init__(self, enabled=True):
        self.enabled = enabled

    def isEnabled(self):
        return self.enabled

    def setEnabled(self, enabled):
        self.enabled = enabled


def test_running_cinema_refuses_reload_and_recalculation(monkeypatch):
    """A non-modal progress dialog must not let a second load replace the sequence."""
    _install_widget_fakes(monkeypatch)
    view = _StatusView()
    view.all_real_files = ["r0", "r1"]
    view.all_imag_files = ["i0", "i1"]
    view.frame_counts = (2, 2, 0)
    view.original_temp_input = _Spin()
    view.gaussian_filter_checkbox = _Checked(False)
    view.b0_correction_checkbox = _Checked(False)
    view.motion_correction_checkbox = _Checked(False)
    view.load_sequence_button = _Button()
    view.calc_button = _Button(enabled=False)

    cinema = AdvancedFeaturesController.__new__(AdvancedFeaturesController)
    cinema.view = view
    cinema.registrar = None
    cinema.registration_config = None
    cinema._cinema_stop = None
    cinema._cinema_job = _Job()
    cinema.generate_cinema()

    assert view.sequence_busy is True
    assert view.load_sequence_button.enabled is False
    assert view.calc_button.enabled is False
    assert view.errors == []

    thermo = ThermometryController.__new__(ThermometryController)
    thermo.view = view
    thermo.model = _LoadModel()
    thermo.model.real1 = "kept"
    calculated = []
    thermo.calculate_temperature = lambda *_args, **_kwargs: calculated.append(True)

    thermo.batch_load_dicom(["/does/not/need/to/exist"])
    assert view.all_real_files == ["r0", "r1"]
    assert view.all_imag_files == ["i0", "i1"]
    assert view.frame_counts == (2, 2, 0)
    assert thermo.model.real1 == "kept"
    assert "already running" in view.errors[-1]
    assert "loading another sequence" in view.errors[-1]

    thermo.begin_calculate_temperature(37.0, False, False, True)
    assert calculated == []
    assert "already running" in view.errors[-1]
    assert "calculating a temperature" in view.errors[-1]

    folder_view = ThermometryView.__new__(ThermometryView)
    folder_view.app_state = AppState(phase=Phase.CINEMA_RUNNING)
    folder_view.errors = []
    folder_view.show_error = folder_view.errors.append
    folder_view.on_batch_load_folders()
    assert "loading another sequence" in folder_view.errors[-1]

    cinema._cinema_finished(["frame"])
    assert view.sequence_busy is False
    assert view.load_sequence_button.enabled is True
    # No job is left.  Cinema must not write back the disabled snapshot it
    # used to take when the sequence started.
    assert view.calc_button.enabled is True
    assert not hasattr(cinema, "_sequence_button_state")


_QT_APP = None


def _app():
    """Keep one QApplication.  A temporary one is destroyed immediately."""
    global _QT_APP
    if QApplication.instance() is None:
        _QT_APP = QApplication([])
    elif _QT_APP is None:
        _QT_APP = QApplication.instance()
    return _QT_APP


def test_sequence_busy_starts_false():
    """A window that has never run Cinema reports idle from the phase.

    The flag is not an instance attribute.  Reading it must not need getattr.
    """
    _app()
    view = ThermometryView()
    try:
        assert isinstance(ThermometryView.sequence_busy, property)
        assert "sequence_busy" not in view.__dict__
        assert view.sequence_busy is False
        assert view.app_state.phase is Phase.EMPTY
        assert view.calc_button.isEnabled()
        assert view.load_sequence_button.isEnabled()
        assert "already running" not in view.calc_button.toolTip()
    finally:
        view.close()


class _GateView(_StatusView):
    """Buttons plus the inputs Cinema reads.  Enablement comes from the phase."""

    def __init__(self):
        super().__init__()
        self.load_baseline_button = _Button()
        self.load_sequence_button = _Button()
        self.calc_button = _Button()
        self.cinema_button = _Button()
        self.original_temp_input = _Spin()
        self.gaussian_filter_checkbox = _Checked(False)
        self.b0_correction_checkbox = _Checked(False)
        self.motion_correction_checkbox = _Checked(False)
        self.all_real_files = ["r0", "r1"]
        self.all_imag_files = ["i0", "i1"]
        self.temperature_updates = []

    def update_temperature_display(self, temperature_map):
        self.temperature_updates.append(temperature_map)


class _TempModel:
    def __init__(self):
        import numpy as np

        self.real1 = np.ones((4, 4))
        self.imag1 = np.zeros((4, 4))
        self.real2 = np.full((4, 4), 2.0)
        self.imag2 = np.full((4, 4), 3.0)
        self.temperature_map = np.zeros((4, 4))
        self.registration_result = None
        self.calc_kwargs = None
        self.pixel_spacing_mm = None

    def calculate_temperature(self, **kwargs):
        self.calc_kwargs = kwargs
        return True


class _BlockingRegistrar:
    def __init__(self):
        import threading

        self.started = threading.Event()
        self.release = threading.Event()

    def register_complex(self, **_kwargs):
        import numpy as np

        from mvc.models.registration import RegistrationConfig, RegistrationResult

        self.started.set()
        assert self.release.wait(3)
        return RegistrationResult(
            warped_real=np.full((4, 4), 4.0),
            warped_imag=np.full((4, 4), 5.0),
            transform=object(),
            config=RegistrationConfig(),
            metric_name="MattesMutualInformation",
            final_metric=-0.2,
            dice=0.95,
            iterations=4,
            stop_condition="converged",
            elapsed_s=0.01,
        )


def _pump(predicate, timeout=3.0):
    import time

    app = _app()
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    return False


def _overlap(monkeypatch):
    """Motion job blocked, then Cinema started on the same view."""
    import mvc.controllers.thermometry_controller as thermo_module
    from mvc.models.registration import RegistrationConfig

    _app()
    _install_widget_fakes(monkeypatch)
    monkeypatch.setattr(thermo_module, "QProgressDialog", _FakeProgress)
    view = _GateView()
    registrar = _BlockingRegistrar()
    thermo = ThermometryController.__new__(ThermometryController)
    thermo.model = _TempModel()
    thermo.view = view
    thermo.registrar = registrar
    thermo.registration_config = RegistrationConfig()
    cinema = AdvancedFeaturesController.__new__(AdvancedFeaturesController)
    cinema.view = view
    cinema.registrar = registrar
    cinema.registration_config = thermo.registration_config
    cinema._cinema_stop = None
    cinema._cinema_job = _Job()
    thermo.begin_calculate_temperature(37.0, False, False, True)
    try:
        assert registrar.started.wait(3)
        assert view.calc_button.enabled is False
        assert view.app_state.phase is Phase.MOTION_RUNNING
        cinema.generate_cinema()
        assert view.sequence_busy is True
        assert view.calc_button.enabled is False
        assert view.load_sequence_button.enabled is False
    except Exception:
        registrar.release.set()
        if getattr(thermo, "_motion_job", None) is not None:
            _pump(lambda: not thermo._motion_job.running())
        raise
    return view, thermo, cinema, registrar


def _release_motion(thermo, registrar):
    registrar.release.set()
    assert _pump(lambda: not thermo._motion_job.running())
    if getattr(thermo, "_wait_cursor", False):
        thermo._restore_cursor()


def test_calc_enabled_when_motion_finishes_before_cinema_ends(monkeypatch):
    """#37: motion completes during Cinema, then Cinema ends with no job left."""
    view, thermo, cinema, registrar = _overlap(monkeypatch)
    try:
        registrar.release.set()
        assert _pump(lambda: thermo.model.calc_kwargs is not None)
        assert not thermo._motion_job.running()
        # Cinema is still the phase, so Calculate is not turned on early and
        # then snapped back off.
        assert view.sequence_busy is True
        assert view.calc_button.enabled is False
        assert view.app_state.phase is Phase.CINEMA_RUNNING
        assert view.app_state.motion_pending is False
        cinema._cinema_finished(["frame"])
        assert view.sequence_busy is False
        assert not thermo._motion_job.running()
        assert view.calc_button.enabled is True
        assert view.load_sequence_button.enabled is True
        assert view.app_state.phase is Phase.READY
        assert not hasattr(cinema, "_sequence_button_state")
    finally:
        _release_motion(thermo, registrar)


def test_calc_enabled_when_motion_is_cancelled_during_cinema(monkeypatch):
    """#37: cancelling motion during Cinema must not leave Calculate disabled."""
    view, thermo, cinema, registrar = _overlap(monkeypatch)
    try:
        thermo._cancel_motion_correction()
        assert view.sequence_busy is True
        assert view.calc_button.enabled is False
        assert view.app_state.motion_pending is False
        registrar.release.set()
        assert _pump(lambda: not thermo._motion_job.running())
        assert thermo.model.calc_kwargs is None
        cinema._cinema_failed("stopped")
        assert view.sequence_busy is False
        assert not thermo._motion_job.running()
        assert view.calc_button.enabled is True
        assert view.load_sequence_button.enabled is True
        assert view.app_state.phase is Phase.LOADED
    finally:
        _release_motion(thermo, registrar)


def test_calc_stays_disabled_if_cinema_ends_while_motion_is_still_running(monkeypatch):
    view, thermo, cinema, registrar = _overlap(monkeypatch)
    try:
        cinema._cinema_finished(None)
        assert view.sequence_busy is False
        assert view.app_state.phase is Phase.MOTION_RUNNING
        assert view.calc_button.enabled is False
        assert thermo._motion_job.running()
        registrar.release.set()
        assert _pump(lambda: thermo.model.calc_kwargs is not None)
        assert not thermo._motion_job.running()
        assert view.calc_button.enabled is True
        assert view.app_state.phase is Phase.READY
    finally:
        _release_motion(thermo, registrar)


def _phase_thermo(phase, **flags):
    view = _GateView()
    view.app_state = AppState(phase=phase, **flags)
    thermo = ThermometryController.__new__(ThermometryController)
    thermo.view = view
    thermo.model = _TempModel()
    thermo.registrar = None
    thermo.registration_config = None
    return view, thermo


def test_cinema_does_not_start_while_calculating(monkeypatch):
    _install_widget_fakes(monkeypatch)
    view, _thermo = _phase_thermo(Phase.CALCULATING, images_ready=True)
    cinema = AdvancedFeaturesController.__new__(AdvancedFeaturesController)
    cinema.view = view
    cinema.registrar = None
    cinema.registration_config = None
    cinema._cinema_stop = None
    cinema._cinema_job = _Job()
    cinema.generate_cinema()
    assert view.app_state.phase is Phase.CALCULATING
    assert view.sequence_busy is False
    assert cinema._cinema_job.started is False
    assert any("already running" in item for item in view.errors)


def test_sync_calculate_is_refused_while_motion_is_running():
    view, thermo = _phase_thermo(
        Phase.MOTION_RUNNING, motion_pending=True, images_ready=True
    )
    called = []
    thermo.calculate_temperature = lambda *_args, **_kwargs: called.append(True)
    thermo.begin_calculate_temperature(37.0, False, False, False)
    assert called == []
    assert view.app_state.phase is Phase.MOTION_RUNNING
    assert any("already running" in item for item in view.errors)


def test_sequence_load_is_refused_while_motion_is_running():
    view, thermo = _phase_thermo(
        Phase.MOTION_RUNNING, motion_pending=True, images_ready=True
    )
    thermo.batch_load_dicom(["/does/not/need/to/exist"])
    assert view.app_state.phase is Phase.MOTION_RUNNING
    assert view.app_state.images_ready is True
    assert any("already running" in item for item in view.errors)


def test_b0_load_is_refused_during_cinema():
    view, thermo = _phase_thermo(Phase.CINEMA_RUNNING, images_ready=True)

    def _refuse(_path):
        raise AssertionError("B0 was loaded during Cinema")

    thermo.model.load_b0_map = _refuse
    thermo.load_b0_map("/tmp/b0.dcm")
    assert any("B0" in item for item in view.errors)
    assert view.app_state.phase is Phase.CINEMA_RUNNING


def test_reset_during_cinema_keeps_the_phase_and_the_model():
    view, thermo = _phase_thermo(
        Phase.CINEMA_RUNNING, images_ready=True, temperature_ready=True
    )
    thermo.model.real1 = "keep"
    thermo.reset_data()
    assert thermo.model.real1 == "keep"
    assert view.app_state.phase is Phase.CINEMA_RUNNING
    assert view.app_state.temperature_ready is True
    assert any("resetting" in item for item in view.errors)


def test_reset_from_ready_clears_the_phase():
    view, thermo = _phase_thermo(
        Phase.READY, temperature_ready=True, images_ready=True
    )
    thermo.model.real1 = "drop"

    def _clear():
        thermo.model.real1 = None

    thermo.model.clear_data = _clear
    view.reset_ui = lambda: None
    thermo.reset_data()
    assert thermo.model.real1 is None
    assert view.app_state.phase is Phase.EMPTY
    assert view.app_state.temperature_ready is False
    assert view.app_state.images_ready is False
    # Reset clears the two-frame buffers only.  The loaded sequence stays.
    assert view.all_real_files == ["r0", "r1"]
    assert view.all_imag_files == ["i0", "i1"]


def test_display_error_does_not_stick_motion(monkeypatch):
    view, thermo = _phase_thermo(
        Phase.MOTION_RUNNING, motion_pending=True, images_ready=True
    )

    def _boom(_temperature_map):
        raise RuntimeError("display failed")

    view.update_temperature_display = _boom
    thermo._motion_cancelled = False
    thermo._motion_generation = 3
    thermo._motion_dialog = None
    thermo._wait_cursor = False
    try:
        thermo._finish_background_registration(
            None,
            "registration blew up",
            37.0,
            False,
            False,
            thermo._image_snapshot(),
            3,
        )
    except RuntimeError as exc:
        assert "display failed" in str(exc)
    else:
        raise AssertionError("display error was swallowed")
    assert view.app_state.phase is not Phase.MOTION_RUNNING
    assert view.calc_button.enabled is True


def test_motion_dialog_failure_rolls_the_phase_back(monkeypatch):
    import mvc.controllers.thermometry_controller as thermo_module
    from mvc.models.registration import RegistrationConfig

    class _BoomDialog:
        def __init__(self, *_args, **_kwargs):
            raise RuntimeError("no dialog")

    _app()
    monkeypatch.setattr(thermo_module, "QProgressDialog", _BoomDialog)
    view, thermo = _phase_thermo(Phase.LOADED, images_ready=True)
    thermo.registrar = _BlockingRegistrar()
    thermo.registration_config = RegistrationConfig()
    thermo.begin_calculate_temperature(37.0, False, False, True)
    assert view.app_state.phase is not Phase.MOTION_RUNNING
    assert view.calc_button.enabled is True
    assert any("no dialog" in item for item in view.errors)
    assert not thermo.registrar.started.is_set()


def test_a_second_cinema_error_does_not_finish_the_one_already_running():
    """An exception before this call enters must not end the running Cinema."""
    view, _thermo = _phase_thermo(
        Phase.CINEMA_RUNNING, images_ready=True, temperature_ready=True
    )
    view.calc_button.enabled = False

    def _boom(message):
        view.errors.append(message)
        raise RuntimeError("show_error failed")

    view.show_error = _boom
    cinema = AdvancedFeaturesController.__new__(AdvancedFeaturesController)
    cinema.view = view
    cinema.registrar = None
    cinema.registration_config = None
    cinema._cinema_stop = None
    cinema._cinema_job = _Job()
    try:
        cinema.generate_cinema()
    except RuntimeError as exc:
        assert "show_error failed" in str(exc)
    else:
        raise AssertionError("the refusal error was swallowed")
    assert view.app_state.phase is Phase.CINEMA_RUNNING
    assert view.app_state.temperature_ready is True
    assert view.calc_button.enabled is False
    assert cinema._cinema_job.started is False


def test_thermostat_is_refused_while_cinema_is_running():
    view, _thermo = _phase_thermo(Phase.CINEMA_RUNNING, images_ready=True)
    cinema = AdvancedFeaturesController.__new__(AdvancedFeaturesController)
    cinema.view = view
    cinema.generate_thermostat()
    assert view.app_state.phase is Phase.CINEMA_RUNNING
    assert any("already running" in item for item in view.errors)
    assert any("thermostat" in item for item in view.errors)


def test_motion_start_failure_rolls_the_phase_back(monkeypatch):
    import mvc.controllers.thermometry_controller as thermo_module
    from mvc.models.registration import RegistrationConfig

    class _BadStart:
        def running(self):
            return False

        def start(self, *_args):
            raise RuntimeError("start failed")

    _app()
    monkeypatch.setattr(thermo_module, "QProgressDialog", _FakeProgress)
    view, thermo = _phase_thermo(Phase.LOADED, images_ready=True)
    thermo.registrar = _BlockingRegistrar()
    thermo.registration_config = RegistrationConfig()
    thermo._motion_job = _BadStart()
    thermo.begin_calculate_temperature(37.0, False, False, True)
    assert view.app_state.phase is not Phase.MOTION_RUNNING
    assert view.calc_button.enabled is True
    assert any("start failed" in item for item in view.errors)
    assert not thermo.registrar.started.is_set()


def test_closing_the_motion_dialog_still_settles_the_phase():
    view, thermo = _phase_thermo(
        Phase.MOTION_RUNNING, motion_pending=True, images_ready=True
    )

    class _BadClose:
        def blockSignals(self, _blocked):
            return None

        def close(self):
            raise RuntimeError("close failed")

    thermo._motion_dialog = _BadClose()
    thermo._motion_cancelled = False
    thermo._motion_generation = 4
    thermo._wait_cursor = True
    thermo._finish_background_registration(
        None,
        "registration blew up",
        37.0,
        False,
        False,
        thermo._image_snapshot(),
        4,
    )
    # close() failed and was contained, so the result path still ran and
    # the wait cursor was restored.
    # close() failed, so the reference stays and the next cleanup can retry.
    assert thermo._motion_dialog is not None
    assert thermo._wait_cursor is False
    assert any("registration blew up" in item for item in view.errors)
    assert view.app_state.phase is not Phase.MOTION_RUNNING
    assert view.calc_button.enabled is True


def test_on_reset_emits_and_does_not_reset_the_widgets_itself():
    """The controller owns the single reset_ui.  The view only emits."""
    _app()
    view = ThermometryView()
    try:
        calls = []
        view.reset_ui = lambda: calls.append("ui")
        view.reset_signal.connect(lambda: calls.append("signal"))
        view.on_reset()
        assert calls == ["signal"]
    finally:
        view.close()


def test_reset_data_resets_the_widgets_once():
    view, thermo = _phase_thermo(
        Phase.READY, temperature_ready=True, images_ready=True
    )
    calls = []
    view.reset_ui = lambda: calls.append("ui")
    thermo.model.clear_data = lambda: None
    thermo.reset_data()
    assert calls == ["ui"]
    assert any("All data reset" in item for item in view.statuses)
    assert view.log_levels[-1] == LogLevel.INFO
    assert view.app_state.phase is Phase.EMPTY


def test_reset_reports_when_the_phase_changes_after_the_clear():
    view, thermo = _phase_thermo(
        Phase.READY, temperature_ready=True, images_ready=True
    )

    def _clear():
        thermo.model.real1 = None
        view.app_state = AppState(phase=Phase.CINEMA_RUNNING, images_ready=True)

    thermo.model.clear_data = _clear
    view.reset_ui = lambda: (_ for _ in ()).throw(AssertionError("reset ui"))
    thermo.reset_data()
    assert thermo.model.real1 is None
    assert view.app_state.phase is Phase.CINEMA_RUNNING
    assert any("phase had already changed" in item for item in view.errors)


def test_cinema_menu_actions_follow_the_phase():
    _app()
    view = ThermometryView()
    try:
        assert set(view._gated_actions) == {
            Action.LOAD_BASELINE,
            Action.LOAD_SEQUENCE,
            Action.LOAD_B0,
            Action.CINEMA,
            Action.THERMOSTAT,
            Action.RESET,
        }
        gated = [
            widget
            for widgets in view._gated_actions.values()
            for widget in widgets
        ]
        # File → Load is the only load menu, so each action has one widget.
        assert len(gated) == 6
        assert all(len(widgets) == 1 for widgets in view._gated_actions.values())
        originals = [widget.toolTip() for widget in gated]
        assert all(widget.isEnabled() for widget in gated)
        commit(view, Event.CINEMA_STARTED)
        assert all(not widget.isEnabled() for widget in gated)
        assert all("already running" in widget.toolTip() for widget in gated)
        commit(view, Event.CINEMA_FINISHED)
        assert all(widget.isEnabled() for widget in gated)
        assert [widget.toolTip() for widget in gated] == originals
    finally:
        view.close()


def test_cinema_refresh_failure_does_not_leave_cinema_running():
    view = _GateView()
    view.app_state = AppState(phase=Phase.LOADED, images_ready=True)

    def _apply(state):
        if state.phase is Phase.CINEMA_RUNNING:
            raise RuntimeError("refresh failed")

    view.apply_app_state = _apply
    cinema = AdvancedFeaturesController.__new__(AdvancedFeaturesController)
    cinema.view = view
    cinema.registrar = None
    cinema.registration_config = None
    cinema._cinema_stop = None
    cinema._cinema_job = _Job()
    cinema.generate_cinema()
    assert view.app_state.phase is Phase.LOADED
    assert view.calc_button.enabled is True
    assert cinema._cinema_job.started is False
    assert any("refresh failed" in item for item in view.errors)


def test_a_dialog_that_failed_to_close_is_closed_on_the_next_attempt():
    _view, thermo = _phase_thermo(Phase.LOADED, images_ready=True)

    class _Dialog:
        def __init__(self):
            self.closes = 0

        def blockSignals(self, _blocked):
            return None

        def close(self):
            self.closes += 1
            if self.closes == 1:
                raise RuntimeError("close failed")

    dialog = _Dialog()
    thermo._motion_dialog = dialog
    thermo._close_motion_dialog()
    assert thermo._motion_dialog is dialog
    thermo._close_motion_dialog()
    assert thermo._motion_dialog is None
    assert dialog.closes == 2


def test_a_second_close_failure_does_not_replace_the_open_dialog(monkeypatch):
    import mvc.controllers.thermometry_controller as thermo_module

    class _MustNotBuild:
        def __init__(self, *_args, **_kwargs):
            raise AssertionError("built a dialog that would orphan the open one")

    _app()
    monkeypatch.setattr(thermo_module, "QProgressDialog", _MustNotBuild)
    _view, thermo = _phase_thermo(Phase.LOADED, images_ready=True)

    class _Sticky:
        def blockSignals(self, _blocked):
            return None

        def close(self):
            raise RuntimeError("close failed")

    sticky = _Sticky()
    thermo._motion_dialog = sticky
    try:
        thermo._show_motion_dialog()
    except RuntimeError as exc:
        assert "previous motion" in str(exc)
    else:
        raise AssertionError("a dialog that will not close was replaced")
    assert thermo._motion_dialog is sticky


def test_a_cinema_start_keeps_a_progress_dialog_that_will_not_close(capsys):
    view = _GateView()
    view.app_state = AppState(phase=Phase.LOADED, images_ready=True)
    cinema = AdvancedFeaturesController.__new__(AdvancedFeaturesController)
    cinema.view = view
    cinema.registrar = None
    cinema.registration_config = None
    cinema._cinema_stop = None
    cinema._cinema_job = _Job()

    class _Sticky:
        def blockSignals(self, _blocked):
            return None

        def close(self):
            raise RuntimeError("close failed")

    sticky = _Sticky()
    cinema.progress_dialog = sticky
    cinema.generate_cinema()
    assert cinema.progress_dialog is sticky
    assert view.app_state.phase is Phase.LOADED
    assert cinema._cinema_job.started is False
    assert any("previous Cinema" in item for item in view.errors)
    assert capsys.readouterr().err.count("Traceback") == 1


def test_motion_calculate_keeps_a_dialog_that_will_not_close(monkeypatch, capsys):
    import mvc.controllers.thermometry_controller as thermo_module
    from mvc.models.registration import RegistrationConfig

    class _MustNotBuild:
        def __init__(self, *_args, **_kwargs):
            raise AssertionError("built a dialog that would orphan the open one")

    _app()
    monkeypatch.setattr(thermo_module, "QProgressDialog", _MustNotBuild)
    view, thermo = _phase_thermo(Phase.LOADED, images_ready=True)
    thermo.registrar = _BlockingRegistrar()
    thermo.registration_config = RegistrationConfig()

    class _Sticky:
        def blockSignals(self, _blocked):
            return None

        def close(self):
            raise RuntimeError("close failed")

    sticky = _Sticky()
    thermo._motion_dialog = sticky
    thermo.begin_calculate_temperature(37.0, False, False, True)
    assert thermo._motion_dialog is sticky
    assert view.app_state.phase is Phase.LOADED
    assert view.calc_button.enabled is True
    assert thermo._wait_cursor is False
    assert not thermo.registrar.started.is_set()
    assert any("previous motion" in item for item in view.errors)
    assert capsys.readouterr().err.count("Traceback") == 1


def test_dialog_still_open_is_one_shared_class():
    from mvc.controllers.app_phase import DialogStillOpen
    import mvc.controllers.advanced_features_controller as features
    import mvc.controllers.thermometry_controller as thermo

    assert features.DialogStillOpen is DialogStillOpen
    assert thermo.DialogStillOpen is DialogStillOpen


def test_a_block_failure_and_a_close_failure_are_both_logged(capsys):
    view = _GateView()
    view.app_state = AppState(phase=Phase.LOADED, images_ready=True)
    cinema = AdvancedFeaturesController.__new__(AdvancedFeaturesController)
    cinema.view = view
    cinema.registrar = None
    cinema.registration_config = None
    cinema._cinema_stop = None
    cinema._cinema_job = _Job()

    class _Sticky:
        def blockSignals(self, _blocked):
            raise RuntimeError("block failed")

        def close(self):
            raise RuntimeError("close failed")

    sticky = _Sticky()
    cinema.progress_dialog = sticky
    cinema.generate_cinema()
    err = capsys.readouterr().err
    assert err.count("Traceback") == 2
    assert "block failed" in err
    assert "close failed" in err
    assert cinema.progress_dialog is sticky
    assert view.app_state.phase is Phase.LOADED


def test_a_motion_block_failure_and_a_close_failure_are_both_logged(
    monkeypatch, capsys
):
    import mvc.controllers.thermometry_controller as thermo_module
    from mvc.models.registration import RegistrationConfig

    class _MustNotBuild:
        def __init__(self, *_args, **_kwargs):
            raise AssertionError("built a dialog that would orphan the open one")

    class _Sticky:
        def blockSignals(self, _blocked):
            raise RuntimeError("block failed")

        def close(self):
            raise RuntimeError("close failed")

    _app()
    monkeypatch.setattr(thermo_module, "QProgressDialog", _MustNotBuild)
    view, thermo = _phase_thermo(Phase.LOADED, images_ready=True)
    thermo.registrar = _BlockingRegistrar()
    thermo.registration_config = RegistrationConfig()
    thermo._motion_dialog = _Sticky()
    thermo.begin_calculate_temperature(37.0, False, False, True)
    err = capsys.readouterr().err
    assert err.count("Traceback") == 2
    assert "block failed" in err
    assert "close failed" in err
    assert thermo._motion_dialog is not None
    assert view.app_state.phase is Phase.LOADED


def test_a_new_block_failure_on_the_retry_is_logged(capsys):
    view = _GateView()
    view.app_state = AppState(phase=Phase.LOADED, images_ready=True)
    cinema = AdvancedFeaturesController.__new__(AdvancedFeaturesController)
    cinema.view = view
    cinema.registrar = None
    cinema.registration_config = None
    cinema._cinema_stop = None
    cinema._cinema_job = _Job()

    class _Sticky:
        def __init__(self):
            self.blocks = 0

        def blockSignals(self, _blocked):
            self.blocks += 1
            if self.blocks > 1:
                raise RuntimeError("block failed on retry")

        def close(self):
            raise RuntimeError("close failed")

    cinema.progress_dialog = _Sticky()
    cinema.generate_cinema()
    err = capsys.readouterr().err
    assert "close failed" in err
    assert "block failed on retry" in err
    assert err.count("Traceback") == 2
    assert cinema.progress_dialog is not None


def test_a_close_that_returns_false_keeps_the_dialog(capsys):
    view = _GateView()
    view.app_state = AppState(phase=Phase.LOADED, images_ready=True)
    cinema = AdvancedFeaturesController.__new__(AdvancedFeaturesController)
    cinema.view = view
    cinema.registrar = None
    cinema.registration_config = None
    cinema._cinema_stop = None
    cinema._cinema_job = _Job()

    class _Ignored:
        def blockSignals(self, _blocked):
            return None

        def close(self):
            return False

    sticky = _Ignored()
    cinema.progress_dialog = sticky
    cinema.generate_cinema()
    err = capsys.readouterr().err
    assert err.count("close() returned False") == 1
    assert cinema.progress_dialog is sticky
    assert view.app_state.phase is Phase.LOADED
    assert any("previous Cinema" in item for item in view.errors)
    cinema._close_cinema_progress(log=False)
    assert capsys.readouterr().err.count("close() returned False") == 0
    assert cinema.progress_dialog is sticky


def test_a_motion_close_that_returns_false_keeps_the_dialog(monkeypatch, capsys):
    import mvc.controllers.thermometry_controller as thermo_module
    from mvc.models.registration import RegistrationConfig

    class _MustNotBuild:
        def __init__(self, *_args, **_kwargs):
            raise AssertionError("built a dialog that would orphan the open one")

    class _Ignored:
        def blockSignals(self, _blocked):
            return None

        def close(self):
            return False

    _app()
    monkeypatch.setattr(thermo_module, "QProgressDialog", _MustNotBuild)
    view, thermo = _phase_thermo(Phase.LOADED, images_ready=True)
    thermo.registrar = _BlockingRegistrar()
    thermo.registration_config = RegistrationConfig()
    sticky = _Ignored()
    thermo._motion_dialog = sticky
    thermo.begin_calculate_temperature(37.0, False, False, True)
    err = capsys.readouterr().err
    assert err.count("_motion_dialog close() returned False") == 1
    assert thermo._motion_dialog is sticky
    assert view.app_state.phase is Phase.LOADED
    assert any("previous motion" in item for item in view.errors)
    thermo._close_motion_dialog(log=False)
    assert capsys.readouterr().err.count("close() returned False") == 0
    assert thermo._motion_dialog is sticky


def test_a_motion_dialog_that_later_closes_drops_its_refused_id(capsys):
    _view, thermo = _phase_thermo(Phase.LOADED, images_ready=True)

    class _ThenCloses:
        def __init__(self):
            self.closes = 0

        def blockSignals(self, _blocked):
            return None

        def close(self):
            self.closes += 1
            if self.closes == 2:
                return None
            return False

    dialog = _ThenCloses()
    thermo._motion_dialog = dialog
    assert thermo._close_motion_dialog() is False
    assert id(dialog) in thermo._dialog_refused_logged
    assert thermo._close_motion_dialog() is True
    assert thermo._motion_dialog is None
    assert id(dialog) not in thermo._dialog_refused_logged
    capsys.readouterr()
    thermo._motion_dialog = dialog
    assert thermo._close_motion_dialog(log=False) is False
    assert capsys.readouterr().err.count("_motion_dialog close() returned False") == 1


def test_a_motion_retry_logs_a_new_block_failure(monkeypatch, capsys):
    import mvc.controllers.thermometry_controller as thermo_module
    from mvc.models.registration import RegistrationConfig

    class _MustNotBuild:
        def __init__(self, *_args, **_kwargs):
            raise AssertionError("built a dialog that would orphan the open one")

    class _Sticky:
        def __init__(self):
            self.blocks = 0

        def blockSignals(self, _blocked):
            self.blocks += 1
            if self.blocks > 1:
                raise RuntimeError("block failed on retry")

        def close(self):
            raise RuntimeError("close failed")

    _app()
    monkeypatch.setattr(thermo_module, "QProgressDialog", _MustNotBuild)
    view, thermo = _phase_thermo(Phase.LOADED, images_ready=True)
    thermo.registrar = _BlockingRegistrar()
    thermo.registration_config = RegistrationConfig()
    thermo._motion_dialog = _Sticky()
    thermo.begin_calculate_temperature(37.0, False, False, True)
    err = capsys.readouterr().err
    assert "close failed" in err
    assert "block failed on retry" in err
    assert err.count("Traceback") == 2
    assert thermo._motion_dialog is not None
    assert view.app_state.phase is Phase.LOADED


def test_the_first_close_of_a_new_motion_dialog_is_logged(monkeypatch, capsys):
    import mvc.controllers.thermometry_controller as thermo_module
    from mvc.models.registration import RegistrationConfig

    class _CloseFails(_FakeProgress):
        def close(self):
            raise RuntimeError("close failed")

    class _BadStart(_Job):
        def start(self, *_args):
            raise RuntimeError("job start failed")

    _app()
    monkeypatch.setattr(thermo_module, "QProgressDialog", _CloseFails)
    view, thermo = _phase_thermo(Phase.LOADED, images_ready=True)
    thermo.registrar = _BlockingRegistrar()
    thermo.registration_config = RegistrationConfig()
    thermo._motion_job = _BadStart()
    thermo.begin_calculate_temperature(37.0, False, False, True)
    err = capsys.readouterr().err
    assert "job start failed" in err
    assert "close failed" in err
    assert err.count("Traceback") == 2
    assert thermo._motion_dialog is not None
    assert view.app_state.phase is Phase.LOADED
    assert not thermo.registrar.started.is_set()


def test_the_first_close_of_a_new_cinema_dialog_is_logged(monkeypatch, capsys):
    import mvc.controllers.advanced_features_controller as features

    class _CloseFails(_Widget):
        def close(self):
            raise RuntimeError("close failed")

    _install_widget_fakes(monkeypatch)
    monkeypatch.setattr(features, "QDialog", _CloseFails)
    view = _GateView()
    view.app_state = AppState(phase=Phase.LOADED, images_ready=True)
    cinema = AdvancedFeaturesController.__new__(AdvancedFeaturesController)
    cinema.view = view
    cinema.registrar = None
    cinema.registration_config = None
    cinema._cinema_stop = None

    class _BadStart(_Job):
        def start(self, *_args):
            raise RuntimeError("job start failed")

    cinema._cinema_job = _BadStart()
    cinema.generate_cinema()
    err = capsys.readouterr().err
    assert "job start failed" in err
    assert "close failed" in err
    assert err.count("Traceback") == 2
    assert cinema.progress_dialog is not None
    assert view.app_state.phase is Phase.LOADED


def test_show_cinema_dialog_closes_a_leftover_before_the_player(monkeypatch):
    import numpy as np
    import mvc.controllers.advanced_features_controller as features

    class _Slider(_Widget):
        def __init__(self, *_args, **_kwargs):
            super().__init__(*_args, **_kwargs)
            del self.value
            self._reading = 0
            self.valueChanged = _Signal()

        def setMinimum(self, *_args):
            return None

        def setMaximum(self, *_args):
            return None

        def setTickPosition(self, *_args):
            return None

        def setTickInterval(self, *_args):
            return None

        def setValue(self, value):
            self._reading = value

        def value(self):
            return self._reading

    class _Timer:
        def __init__(self):
            self.timeout = _Signal()

        def setInterval(self, *_args):
            return None

        def start(self):
            return None

        def stop(self):
            return None

    class _Image:
        def set_array(self, *_args):
            return None

    class _Bar:
        def set_label(self, *_args):
            return None

    class _Fig:
        def colorbar(self, *_args, **_kwargs):
            return _Bar()

    class _PlayerAxes(_Axes):
        def imshow(self, *_args, **_kwargs):
            return _Image()

        def set_xticks(self, *_args):
            return None

        def set_yticks(self, *_args):
            return None

    _install_widget_fakes(monkeypatch)
    _Slider.TicksBelow = features.QSlider.TicksBelow
    monkeypatch.setattr(features, "QSlider", _Slider)
    monkeypatch.setattr(features, "QTimer", _Timer)
    monkeypatch.setattr(features.plt, "subplots", lambda: (_Fig(), _PlayerAxes()))
    view = _GateView()
    view.window_center_input = _Spin()
    view.window_width_input = _Spin()
    cinema = AdvancedFeaturesController.__new__(AdvancedFeaturesController)
    cinema.view = view
    cinema._show_thermal_dose = lambda _sequence: None

    class _Old:
        def __init__(self):
            self.closed = False

        def blockSignals(self, _blocked):
            return None

        def close(self):
            self.closed = True

    old = _Old()
    cinema.progress_dialog = old
    frame = np.zeros((2, 2))
    cinema.show_cinema_dialog([frame])
    assert old.closed is True
    assert cinema.progress_dialog is None
    assert view.temperature_sequence == [frame]
    assert cinema._cinema_dialog.visible is True
    assert cinema._cinema_dialog.title == "Temperature Map Cinema"

    class _Saved:
        def save_sequence_video(self, *_args, **_kwargs):
            return True

    cinema.cinema_model = _Saved()
    monkeypatch.setattr(
        features.QFileDialog,
        "getSaveFileName",
        lambda *_args, **_kwargs: ("out.mp4", "mp4"),
    )
    save = next(
        widget for widget in reversed(_Widget.created) if widget.text == "Save Video"
    )
    save.clicked.slots[0]()
    saved_at = next(
        index
        for index, message in enumerate(view.statuses)
        if message == "Video saved to out.mp4"
    )
    assert view.log_levels[saved_at] == LogLevel.INFO


def test_a_cinema_start_closes_a_leftover_dialog_then_opens_one(monkeypatch):
    _install_widget_fakes(monkeypatch)
    view = _GateView()
    view.app_state = AppState(phase=Phase.LOADED, images_ready=True)
    cinema = AdvancedFeaturesController.__new__(AdvancedFeaturesController)
    cinema.view = view
    cinema.registrar = None
    cinema.registration_config = None
    cinema._cinema_stop = None
    cinema._cinema_job = _Job()

    class _Old:
        def __init__(self):
            self.closed = False

        def blockSignals(self, _blocked):
            return None

        def close(self):
            self.closed = True

    old = _Old()
    cinema.progress_dialog = old
    cinema.generate_cinema()
    assert old.closed is True
    assert cinema.progress_dialog is not old
    assert cinema._cinema_job.started is True
    assert view.app_state.phase is Phase.CINEMA_RUNNING


def test_a_new_motion_dialog_closes_the_one_still_open(monkeypatch):
    import mvc.controllers.thermometry_controller as thermo_module

    _app()
    monkeypatch.setattr(thermo_module, "QProgressDialog", _FakeProgress)
    _view, thermo = _phase_thermo(Phase.LOADED, images_ready=True)

    class _Old:
        def __init__(self):
            self.closed = False

        def blockSignals(self, _blocked):
            return None

        def close(self):
            self.closed = True

    old = _Old()
    thermo._motion_dialog = old
    thermo._show_motion_dialog()
    assert old.closed is True
    assert thermo._motion_dialog is not old


def test_show_cinema_dialog_closes_a_progress_dialog_that_stayed_open():
    view = _GateView()
    cinema = AdvancedFeaturesController.__new__(AdvancedFeaturesController)
    cinema.view = view

    class _Old:
        def __init__(self):
            self.closed = False

        def blockSignals(self, _blocked):
            return None

        def close(self):
            self.closed = True

    old = _Old()
    cinema.progress_dialog = old
    cinema.show_cinema_dialog([])
    assert old.closed is True
    assert cinema.progress_dialog is None
    assert any("Failed to generate" in item for item in view.errors)


def test_cinema_failure_still_reports_when_the_progress_close_fails():
    view = _GateView()
    view.app_state = AppState(phase=Phase.CINEMA_RUNNING, images_ready=True)
    cinema = AdvancedFeaturesController.__new__(AdvancedFeaturesController)
    cinema.view = view

    class _BadClose:
        def blockSignals(self, _blocked):
            return None

        def close(self):
            raise RuntimeError("close failed")

    cinema.progress_dialog = _BadClose()
    cinema._cinema_failed("worker failed")
    assert cinema.progress_dialog is not None
    assert any("worker failed" in item for item in view.errors)
    assert view.app_state.phase is not Phase.CINEMA_RUNNING


def test_cancel_still_reports_when_the_dialog_close_fails():
    view, thermo = _phase_thermo(
        Phase.MOTION_RUNNING, motion_pending=True, images_ready=True
    )

    class _BadClose:
        def blockSignals(self, _blocked):
            return None

        def close(self):
            raise RuntimeError("close failed")

    thermo._motion_dialog = _BadClose()
    thermo._motion_generation = 1
    thermo._wait_cursor = True
    thermo._cancel_motion_correction()
    assert view.app_state.phase is not Phase.MOTION_RUNNING
    assert view.calc_button.enabled is True
    assert thermo._wait_cursor is False
    assert any("Cancelling motion correction" in item for item in view.statuses)
    cancel_at = next(
        index
        for index, message in enumerate(view.statuses)
        if "Cancelling motion correction" in message
    )
    assert view.log_levels[cancel_at] == LogLevel.DEBUG

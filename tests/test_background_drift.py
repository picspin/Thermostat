"""Background drift and fat-reference checks.  No real patient images.

The PRF formula is not under test here beyond staying in place: these
tests only check that a smooth phase ramp can be removed from a
constant-temperature reference without erasing a focal phase shift.
"""

import numpy as np

from mvc.controllers.thermometry_controller import (
    drift_order_from_view,
    fat_reference_from_view,
)
from mvc.models.cinema_model import (
    CinemaModel,
    _summarize_drift_notes,
    drift_summary_timeout_ms,
)
from mvc.models.sequence_import import LoadedFrame, ScalarHeader
from mvc.models.thermometry_model import (
    ThermometryModel,
    drift_reference_mask,
    fat_reference_mask,
    subtract_polynomial_drift,
)
from mvc.views.thermometry_view import ThermometryView


def _coordinates(shape):
    rows, cols = shape
    y_idx, x_idx = np.mgrid[0:rows, 0:cols]
    x_norm = (x_idx - (cols - 1) / 2.0) / (cols / 2.0)
    y_norm = (y_idx - (rows - 1) / 2.0) / (rows / 2.0)
    return x_norm, y_norm


def _model_with_phase(phase):
    model = ThermometryModel()
    model.te = 10.0
    model.b0 = 3.0
    model.real1 = np.ones(phase.shape)
    model.imag1 = np.zeros(phase.shape)
    model.real2 = np.cos(phase)
    model.imag2 = np.sin(phase)
    return model


def _center(shape, radius):
    rows, cols = shape
    y_idx, x_idx = np.mgrid[0:rows, 0:cols]
    return (np.abs(y_idx - rows // 2) <= radius) & (np.abs(x_idx - cols // 2) <= radius)


def test_order_1_removes_a_ramp_and_keeps_a_focal_shift():
    shape = (32, 32)
    x_norm, _y_norm = _coordinates(shape)
    hotspot = _center(shape, 2)
    phase = 0.25 * x_norm
    phase = phase + np.where(hotspot, 0.45, 0.0)
    model = _model_with_phase(phase)

    assert model.calculate_temperature(
        37.0, apply_drift_correction=True, drift_order=1
    )

    border, mode = drift_reference_mask(np.ones(shape, dtype=bool))
    assert mode == "band"
    assert np.max(np.abs(model.phase_diff[border])) < 0.05
    assert np.mean(model.phase_diff[hotspot]) > 0.35
    assert "order-1" in model.drift_note
    assert "PRF formula was not changed" in model.drift_note


def test_unchecked_drift_leaves_the_ramp_in_place():
    shape = (32, 32)
    x_norm, _y_norm = _coordinates(shape)
    phase = 0.25 * x_norm
    model = _model_with_phase(phase)

    assert model.calculate_temperature(37.0, apply_drift_correction=False)

    assert np.max(np.abs(model.phase_diff - phase)) < 1e-6
    assert model.drift_note == ""


def test_drawn_roi_is_excluded_from_the_fit():
    shape = (32, 32)
    x_norm, _y_norm = _coordinates(shape)
    hotspot = _center(shape, 3)
    phase = 0.2 * x_norm + np.where(hotspot, 0.5, 0.0)
    model = _model_with_phase(phase)

    assert model.calculate_temperature(
        37.0,
        apply_drift_correction=True,
        drift_order=1,
        drift_exclude_mask=hotspot,
    )

    outside = ~hotspot
    assert np.max(np.abs(model.phase_diff[outside])) < 0.08
    assert np.mean(model.phase_diff[hotspot]) > 0.4
    assert "outside the drawn ROI" in model.drift_note


def test_order_2_removes_a_quadratic_ramp():
    shape = (32, 32)
    _x_norm, y_norm = _coordinates(shape)
    phase = 0.15 * y_norm ** 2
    corrected, note = subtract_polynomial_drift(
        phase, np.ones(shape, dtype=bool), order=2
    )

    assert corrected is not None
    assert note == ""
    assert np.max(np.abs(corrected)) < 1e-6


def test_fat_reference_removes_drift_and_keeps_the_water_hotspot():
    shape = (32, 32)
    x_norm, _y_norm = _coordinates(shape)
    fat, _mode = drift_reference_mask(np.ones(shape, dtype=bool))
    hotspot = _center(shape, 2)
    assert not np.any(fat & hotspot)
    frequency_hz = -3.5e-6 * 42.58e6 * 3.0
    delta_te_s = 1.0 / (2.0 * np.pi * abs(frequency_hz))
    expected = float(np.angle(np.exp(1j * 2.0 * np.pi * frequency_hz * delta_te_s)))
    echo_phase = np.where(fat, expected, 0.0)
    echoes = [
        (10.0, np.ones(shape), np.zeros(shape)),
        (10.0 + delta_te_s * 1000.0, np.cos(echo_phase), np.sin(echo_phase)),
    ]
    mask, note = fat_reference_mask(echoes, 3.0, np.ones(shape, dtype=bool))
    assert note is None
    assert np.all(mask == fat)

    phase = 0.22 * x_norm + np.where(hotspot, 0.5, 0.0)
    model = _model_with_phase(phase)
    model.baseline_echoes = echoes

    assert model.calculate_temperature(37.0, apply_fat_reference=True, drift_order=1)

    assert np.max(np.abs(model.phase_diff[fat])) < 0.05
    assert np.mean(model.phase_diff[hotspot]) > 0.4
    assert "Fat internal reference" in model.drift_note


def test_fat_reference_without_echoes_does_not_change_phase():
    shape = (32, 32)
    x_norm, _y_norm = _coordinates(shape)
    phase = 0.22 * x_norm
    model = _model_with_phase(phase)

    assert model.calculate_temperature(37.0, apply_fat_reference=True)

    assert np.max(np.abs(model.phase_diff - phase)) < 1e-6
    assert "not applied" in model.drift_note


class _Flag:
    def __init__(self, checked=False, enabled=True, data=2):
        self._checked = checked
        self._enabled = enabled
        self._data = data

    def isChecked(self):
        return self._checked

    def isEnabled(self):
        return self._enabled

    def setEnabled(self, enabled):
        self._enabled = enabled

    def setChecked(self, checked):
        self._checked = checked

    def currentData(self):
        return self._data

    def setCurrentIndex(self, _index):
        return None

    def setEnabledOrder(self, enabled):
        self._enabled = enabled


def test_water_fat_checkbox_stays_off_until_multi_echo_is_read():
    view = ThermometryView.__new__(ThermometryView)
    view.water_fat_checkbox = _Flag(checked=True, enabled=False)
    view.drift_correction_checkbox = _Flag(checked=False)
    view.drift_order_combo = _Flag()
    view.drift_order_combo.setEnabled = view.drift_order_combo.setEnabledOrder

    view.set_multi_echo(1, [10.0])

    assert view.multi_echo is False
    assert view.water_fat_checkbox.isEnabled() is False
    assert view.water_fat_checkbox.isChecked() is False
    assert fat_reference_from_view(view) is False

    view.set_multi_echo(2, [10.0, 12.0])
    view.water_fat_checkbox.setChecked(True)

    assert view.multi_echo is True
    assert view.echo_times_ms == [10.0, 12.0]
    assert fat_reference_from_view(view) is True
    assert drift_order_from_view(view) == 2


def test_wrapped_reference_phase_is_not_fitted():
    shape = (32, 32)
    x_norm, _y_norm = _coordinates(shape)
    phase = np.angle(np.exp(1j * 3.6 * x_norm))
    corrected, note = subtract_polynomial_drift(
        phase, np.ones(shape, dtype=bool), order=1
    )

    assert corrected is None
    assert "too close to ±π" in note


def test_one_sided_reference_lowers_order_2():
    shape = (64, 64)
    _x_norm, y_norm = _coordinates(shape)
    phase = 0.1 * y_norm
    reference = np.zeros(shape, dtype=bool)
    reference[:, :8] = True

    corrected, note = subtract_polynomial_drift(phase, reference, order=2)

    assert corrected is not None
    assert "lowered from 2 to 1" in note
    assert np.max(np.abs(corrected[:, :8])) < 0.05


def test_collinear_reference_is_refused():
    shape = (40, 40)
    x_norm, _y_norm = _coordinates(shape)
    phase = 0.2 * x_norm
    reference = np.zeros(shape, dtype=bool)
    reference[20, :] = True

    corrected, note = subtract_polynomial_drift(phase, reference, order=2)

    assert corrected is None
    assert "not subtracted" in note or "both image directions" in note


def test_roi_shape_mismatch_uses_the_band_and_says_so():
    shape = (32, 32)
    x_norm, _y_norm = _coordinates(shape)
    phase = 0.2 * x_norm
    model = _model_with_phase(phase)

    assert model.calculate_temperature(
        37.0,
        apply_drift_correction=True,
        drift_order=1,
        drift_exclude_mask=np.ones((10, 10), dtype=bool),
    )

    assert "did not match" in model.drift_note
    assert "outside the drawn ROI" not in model.drift_note
    border, _mode = drift_reference_mask(np.ones(shape, dtype=bool))
    assert np.max(np.abs(model.phase_diff[border])) < 0.05


def test_full_heating_roi_is_not_subtracted():
    shape = (32, 32)
    x_norm, _y_norm = _coordinates(shape)
    phase = 0.2 * x_norm
    model = _model_with_phase(phase)
    heated = np.ones(shape, dtype=bool)

    assert model.calculate_temperature(
        37.0,
        apply_drift_correction=True,
        drift_order=1,
        drift_exclude_mask=heated,
    )

    assert "not subtracted" in model.drift_note
    assert np.max(np.abs(model.phase_diff - phase)) < 1e-6


def test_echo_spacing_that_does_not_separate_fat_is_refused():
    shape = (16, 16)
    echoes = [
        (10.0, np.ones(shape), np.zeros(shape)),
        (10.001, np.ones(shape), np.zeros(shape)),
    ]

    mask, note = fat_reference_mask(echoes, 3.0, np.ones(shape, dtype=bool))

    assert mask is None
    assert "does not separate" in note


def test_drift_still_runs_when_b0_correction_is_also_on():
    shape = (32, 32)
    x_norm, _y_norm = _coordinates(shape)
    model = _model_with_phase(0.25 * x_norm)
    model.dem_b0_map = np.zeros(shape)

    assert model.calculate_temperature(
        37.0,
        apply_b0_correction=True,
        apply_drift_correction=True,
        drift_order=1,
    )

    border, _mode = drift_reference_mask(np.ones(shape, dtype=bool))
    assert np.max(np.abs(model.phase_diff[border])) < 0.05
    assert "order-1" in model.drift_note


def test_uniform_reference_phase_is_called_out():
    shape = (32, 32)
    phase = np.full(shape, 0.5)
    corrected, note = subtract_polynomial_drift(
        phase, np.ones(shape, dtype=bool), order=1
    )

    assert corrected is not None
    assert np.max(np.abs(corrected)) < 1e-6
    assert "uniform phase" in note
    assert "not kept" in note


class _Signal:
    def __init__(self):
        self.payload = []

    def emit(self, *args):
        self.payload.append(args)


def test_cinema_reports_a_frame_whose_drift_was_not_applied():
    shape = (32, 32)
    header = ScalarHeader(te=10.0, b0=3.0)
    x_norm, _y_norm = _coordinates(shape)
    wrapped = np.angle(np.exp(1j * 3.6 * x_norm))
    real_frames = [
        LoadedFrame(np.ones(shape), header, name="baseline"),
        LoadedFrame(np.cos(wrapped), header, name="wrapped"),
        LoadedFrame(np.cos(wrapped), header, name="wrapped-again"),
    ]
    imag_frames = [
        LoadedFrame(np.zeros(shape), header, name="baseline-i"),
        LoadedFrame(np.sin(wrapped), header, name="wrapped-i"),
        LoadedFrame(np.sin(wrapped), header, name="wrapped-again-i"),
    ]
    # The second pair is told it has two echoes so the cinema path keeps them.
    echo = (
        10.0,
        LoadedFrame(np.ones(shape), header, name="echo-real"),
        LoadedFrame(np.zeros(shape), header, name="echo-imag"),
    )
    later = (
        12.0,
        LoadedFrame(np.ones(shape), header, name="echo2-real"),
        LoadedFrame(np.full(shape, 0.2), header, name="echo2-imag"),
    )
    model = ThermometryModel()
    seen = []
    original = model.calculate_temperature

    def _record(**kwargs):
        ok = original(**kwargs)
        echoes = model.baseline_echoes
        seen.append(0 if not echoes else len(echoes))
        return ok

    model.calculate_temperature = _record
    cinema = CinemaModel.__new__(CinemaModel)
    cinema.thermometry_model = model
    cinema.temperature_sequence = []
    cinema.validity_sequence = []
    cinema.error_occurred = _Signal()
    cinema.calculation_progress = _Signal()
    cinema.calculation_complete = _Signal()

    sequence = cinema.calculate_temperature_sequence(
        real_frames,
        imag_frames,
        37.0,
        apply_drift_correction=True,
        drift_order=1,
        echo_stacks=[[echo, later], None, None],
    )

    assert sequence is not None and len(sequence) == 2
    assert "not applied on" in cinema.drift_summary
    assert "1/2" in cinema.drift_summary
    assert seen == [2, 0]


def test_rejected_fat_fit_falls_back_to_the_tissue_band_when_drift_is_on():
    shape = (32, 32)
    x_norm, _y_norm = _coordinates(shape)
    fat = _center(shape, 4)
    frequency_hz = -3.5e-6 * 42.58e6 * 3.0
    delta_te_s = 1.0 / (2.0 * np.pi * abs(frequency_hz))
    expected = float(np.angle(np.exp(1j * 2.0 * np.pi * frequency_hz * delta_te_s)))
    echo_phase = np.where(fat, expected, 0.0)
    phase = np.where(fat, 2.9, 0.2 * x_norm)
    model = _model_with_phase(phase)
    model.baseline_echoes = [
        (10.0, np.ones(shape), np.zeros(shape)),
        (10.0 + delta_te_s * 1000.0, np.cos(echo_phase), np.sin(echo_phase)),
    ]

    assert model.calculate_temperature(
        37.0,
        apply_drift_correction=True,
        apply_fat_reference=True,
        drift_order=1,
    )

    border, _mode = drift_reference_mask(np.ones(shape, dtype=bool))
    assert np.max(np.abs(model.phase_diff[border])) < 0.05
    assert "not applied" in model.drift_note
    assert "polynomial subtracted" in model.drift_note

    fat_only = _model_with_phase(phase)
    fat_only.baseline_echoes = model.baseline_echoes
    assert fat_only.calculate_temperature(37.0, apply_fat_reference=True, drift_order=1)
    assert "polynomial subtracted" not in fat_only.drift_note
    assert np.max(np.abs(fat_only.phase_diff[border] - phase[border])) < 1e-6


def test_dim_noise_does_not_reject_a_bright_reference():
    shape = (32, 32)
    phase = np.zeros(shape)
    phase[:, 16:] = np.random.default_rng(1).normal(0.0, 0.6, size=(32, 16))
    weights = np.ones(shape)
    weights[:, :16] = 100.0
    corrected, note = subtract_polynomial_drift(
        phase, np.ones(shape, dtype=bool), order=1, weights=weights
    )

    assert corrected is not None
    assert "residual" not in note


def test_bright_noise_is_still_rejected():
    shape = (32, 32)
    phase = np.zeros(shape)
    phase[:, :16] = np.random.default_rng(2).normal(0.0, 0.6, size=(32, 16))
    weights = np.ones(shape)
    weights[:, :16] = 100.0
    corrected, note = subtract_polynomial_drift(
        phase, np.ones(shape, dtype=bool), order=1, weights=weights
    )

    assert corrected is None
    assert "residual" in note


def test_cinema_summary_counts_only_frames_that_were_not_corrected():
    fell_back = (
        "Water–fat calibration was not applied: too close to ±π. "
        "Background drift: order-1 polynomial subtracted on the outer high-signal band."
    )
    summary = _summarize_drift_notes([fell_back], 1)
    assert "not applied on" not in summary
    assert "polynomial subtracted" in summary

    lowered = (
        "Background drift: order-1 polynomial subtracted. "
        "Order lowered from 2 to 1 because the reference does not cover both image axes."
    )
    quiet = "Background drift: order-1 polynomial subtracted on the outer high-signal band."
    summary = _summarize_drift_notes([lowered, quiet], 2)
    assert "lowered from 2 to 1 on 1/2" in summary
    assert drift_summary_timeout_ms(summary) == 0
    assert drift_summary_timeout_ms(quiet) == 5000

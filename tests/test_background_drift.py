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

    border = drift_reference_mask(np.ones(shape, dtype=bool))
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
    corrected = subtract_polynomial_drift(
        phase, np.ones(shape, dtype=bool), order=2
    )

    assert corrected is not None
    assert np.max(np.abs(corrected)) < 1e-6


def test_fat_reference_removes_drift_and_keeps_the_water_hotspot():
    shape = (32, 32)
    x_norm, _y_norm = _coordinates(shape)
    fat = drift_reference_mask(np.ones(shape, dtype=bool))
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

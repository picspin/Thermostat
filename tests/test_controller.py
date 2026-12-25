"""Controller integration tests: registration result handling and fallbacks."""

import logging

import numpy as np

from mvc.controllers.thermometry_controller import ThermometryController
from mvc.models.registration import RegistrationConfig, RegistrationResult
from mvc.views.log_level import LogLevel


class FakeView:
    def __init__(self):
        self.statuses = []
        self.errors = []
        self.levels = []
        self.temperature_updates = []

    def update_status(self, message, timeout_ms=5000, level=None):
        self.statuses.append(message)
        self.levels.append(level)
        self.status_timeouts = getattr(self, "status_timeouts", [])
        self.status_timeouts.append(timeout_ms)

    def show_error(self, message):
        self.errors.append(message)

    def update_temperature_display(self, temperature_map):
        self.temperature_updates.append(temperature_map)


class FakeModel:
    def __init__(self):
        self.real1 = np.ones((8, 8))
        self.imag1 = np.zeros((8, 8))
        self.real2 = np.full((8, 8), 2.0)
        self.imag2 = np.full((8, 8), 3.0)
        self.temperature_map = np.zeros((8, 8))
        self.registration_result = None
        self.calc_kwargs = None
        self.calculate_ok = True

    def calculate_temperature(self, **kwargs):
        self.calc_kwargs = kwargs
        return self.calculate_ok


class FakeRegistrar:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def register_complex(self, **kwargs):
        self.calls.append(kwargs)
        return self.result


def _result(dice=0.95, status="ok", warped_real=None, warped_imag=None):
    shape = (8, 8)
    return RegistrationResult(
        warped_real=np.full(shape, 4.0) if warped_real is None else warped_real,
        warped_imag=np.full(shape, 5.0) if warped_imag is None else warped_imag,
        transform=object(),
        config=RegistrationConfig(),
        metric_name="MattesMutualInformation",
        final_metric=-1.0,
        dice=dice,
        iterations=5,
        stop_condition="converged",
        elapsed_s=0.01,
        status=status,
    )


def _controller(result):
    model = FakeModel()
    view = FakeView()
    registrar = FakeRegistrar(result)
    controller = ThermometryController.__new__(ThermometryController)
    controller.model = model
    controller.view = view
    controller.registrar = registrar
    controller.registration_config = RegistrationConfig()
    return controller, model, view, registrar


def test_apply_motion_correction_stores_result_without_mutating_originals():
    result = _result(dice=0.95)
    controller, model, view, registrar = _controller(result)

    assert controller.apply_motion_correction() is True

    assert model.registration_result is result
    np.testing.assert_array_equal(model.real2, np.full((8, 8), 2.0))
    np.testing.assert_array_equal(model.imag2, np.full((8, 8), 3.0))
    assert registrar.calls[0]["fixed_real"] is model.real1
    assert registrar.calls[0]["moving_real"] is model.real2
    assert registrar.calls[0]["moving_imag"] is model.imag2
    assert "Motion correction applied" in view.statuses[-1]
    assert view.levels[0] == LogLevel.DEBUG
    assert view.levels[-1] == LogLevel.INFO
    assert view.errors == []


def test_repeated_correction_uses_the_original_images_each_time():
    result = _result()
    controller, model, _, registrar = _controller(result)

    assert controller.apply_motion_correction() is True
    assert controller.apply_motion_correction() is True

    assert len(registrar.calls) == 2
    assert registrar.calls[0]["moving_real"] is model.real2
    assert registrar.calls[1]["moving_real"] is model.real2
    np.testing.assert_array_equal(model.real2, np.full((8, 8), 2.0))
    np.testing.assert_array_equal(model.imag2, np.full((8, 8), 3.0))


def test_apply_motion_correction_reports_warning():
    controller, _, view, _ = _controller(_result(dice=0.8, status="warning"))

    assert controller.apply_motion_correction() is True

    assert any("Warning: Registration quality" in item for item in view.statuses)
    assert view.levels[-1] == LogLevel.WARNING


def test_registration_warning_survives_the_completion_status():
    controller, _, view, _ = _controller(_result(dice=0.8, status="warning"))

    controller.calculate_temperature(37.0, False, False, True)

    assert "Temperature calculation complete" in view.statuses[-1]
    assert "Warning: Registration quality" in view.statuses[-1]
    assert view.levels[-1] == LogLevel.WARNING
    assert view.status_timeouts[-1] == 0


def test_apply_motion_correction_reports_failure():
    failure = RegistrationResult(
        warped_real=None,
        warped_imag=None,
        transform=None,
        config=RegistrationConfig(),
        metric_name="MattesMutualInformation",
        final_metric=float("nan"),
        dice=float("nan"),
        iterations=0,
        stop_condition="",
        elapsed_s=0.0,
        status="failed",
        message="boom",
    )
    controller, model, view, _ = _controller(failure)

    assert controller.apply_motion_correction() is False
    assert model.registration_result is None
    assert any("boom" in item for item in view.errors)


def test_failed_registration_clears_a_stale_correction():
    failure = RegistrationResult(
        warped_real=None,
        warped_imag=None,
        transform=None,
        config=RegistrationConfig(),
        metric_name="MattesMutualInformation",
        final_metric=float("nan"),
        dice=float("nan"),
        iterations=0,
        stop_condition="",
        elapsed_s=0.0,
        status="failed",
        message="boom",
    )
    controller, model, _, _ = _controller(failure)
    model.registration_result = object()

    assert controller.apply_motion_correction() is False
    assert model.registration_result is None


def test_registrar_exception_is_handled():
    class RaisingRegistrar:
        def register_complex(self, **kwargs):
            raise ValueError("bad shapes")

    model = FakeModel()
    view = FakeView()
    controller = ThermometryController.__new__(ThermometryController)
    controller.model = model
    controller.view = view
    controller.registrar = RaisingRegistrar()
    controller.registration_config = RegistrationConfig()

    assert controller.apply_motion_correction() is False
    assert any("bad shapes" in item for item in view.errors)
    assert model.registration_result is None


class _CheckBox:
    def __init__(self, checked):
        self.checked = checked

    def isChecked(self):
        return self.checked


def test_coarse_liver_checkbox_swaps_only_the_mask():
    controller, _, view, registrar = _controller(_result())
    stored = controller.registration_config
    view.coarse_liver_checkbox = _CheckBox(True)

    assert controller.apply_motion_correction() is True

    passed = registrar.calls[0]["config"]
    assert passed is not stored
    assert passed.mask_kind == "coarse_liver"
    assert passed.metric == stored.metric
    assert passed.transform_kind == stored.transform_kind
    assert stored.mask_kind == "none"


def test_unchecked_coarse_liver_keeps_the_stored_config_object():
    controller, _, view, registrar = _controller(_result())
    view.coarse_liver_checkbox = _CheckBox(False)

    assert controller.apply_motion_correction() is True

    assert registrar.calls[0]["config"] is controller.registration_config


def test_calculate_temperature_uses_registration_when_it_succeeds():
    controller, model, view, _ = _controller(_result())

    controller.calculate_temperature(37.0, False, False, True)

    assert model.calc_kwargs["use_registration"] is True
    assert model.calc_kwargs["original_temperature"] == 37.0
    assert view.temperature_updates
    assert view.errors == []


def test_calculate_temperature_falls_back_when_registration_fails():
    failure = RegistrationResult(
        warped_real=None,
        warped_imag=None,
        transform=None,
        config=RegistrationConfig(),
        metric_name="MattesMutualInformation",
        final_metric=float("nan"),
        dice=float("nan"),
        iterations=0,
        stop_condition="",
        elapsed_s=0.0,
        status="failed",
        message="boom",
    )
    controller, model, view, _ = _controller(failure)

    controller.calculate_temperature(37.0, False, False, True)

    assert model.calc_kwargs["use_registration"] is False
    assert any("Proceeding without it" in item for item in view.errors)
    assert view.temperature_updates


def test_calculate_temperature_without_motion_correction_does_not_register():
    controller, model, view, registrar = _controller(_result())

    controller.calculate_temperature(37.0, False, False, False)

    assert registrar.calls == []
    assert model.calc_kwargs["use_registration"] is False
    assert view.statuses[-1] == "Temperature calculation complete"
    assert view.levels[-1] == LogLevel.INFO


class _Combo:
    def __init__(self, text):
        self._text = text

    def currentText(self):
        return self._text


def test_a_saved_map_is_logged_at_info():
    controller, model, view, _ = _controller(_result())
    model.temperature_map = np.zeros((2, 2))
    model.save_temperature_jpg = lambda _path: True

    controller.save_temperature_map("map.jpg")

    assert view.statuses[-1] == "Temperature map saved to map.jpg"
    assert view.levels[-1] == LogLevel.INFO


def test_roi_results_are_logged_at_info(tmp_path):
    controller, model, view, _ = _controller(_result())
    model.save_roi = lambda _name, _points: None
    model.load_roi = lambda _name: True
    model.get_roi_stats = lambda _mask: {
        "average": 37.0,
        "std_dev": 0.2,
        "min": 36.0,
        "max": 38.0,
        "count": 4,
    }

    class _Roi:
        mask = np.ones((2, 2), dtype=bool)
        stats = {
            "average": 37.0,
            "std_dev": 0.2,
            "min": 36.0,
            "max": 38.0,
            "count": 4,
        }

    view.roi_manager = _Roi()
    view.update_roi_stats = lambda _stats: None
    controller.save_roi_mask("liver", [(0, 0), (1, 0), (0, 1)])
    controller.load_roi_mask("liver")
    controller.calculate_roi_stats()
    assert controller.save_roi_stats(str(tmp_path / "roi.txt")) is True
    assert view.levels[-4:] == [LogLevel.INFO] * 4
    assert "saved successfully" in view.statuses[-4]
    assert "loaded successfully" in view.statuses[-3]
    assert view.statuses[-2].startswith("ROI statistics:")
    assert view.statuses[-1].startswith("ROI statistics saved to ")


def test_head_body_part_selects_rigid_preset():
    controller, _, view, registrar = _controller(_result())
    controller.registration_config = RegistrationConfig.liver_respiratory()
    view.coarse_liver_checkbox = _CheckBox(False)
    view.registration_site_combo = _Combo("Head")

    assert controller.apply_motion_correction() is True

    config = registrar.calls[0]["config"]
    assert config.transform_kind == "rigid"
    assert config.mask_kind == "otsu_dilated"
    assert config.bspline_grid_spacing_mm is None


def test_joint_body_part_selects_rigid_preset():
    controller, _, view, registrar = _controller(_result())
    controller.registration_config = RegistrationConfig.liver_respiratory()
    view.coarse_liver_checkbox = _CheckBox(False)
    view.registration_site_combo = _Combo("Joint")

    assert controller.apply_motion_correction() is True

    config = registrar.calls[0]["config"]
    assert config.transform_kind == "rigid"
    assert config.mask_kind == "otsu_dilated"
    assert config.bspline_grid_spacing_mm is None


def test_head_does_not_use_coarse_liver_even_when_checked():
    controller, _, view, registrar = _controller(_result())
    controller.registration_config = RegistrationConfig.liver_respiratory()
    view.coarse_liver_checkbox = _CheckBox(True)
    view.registration_site_combo = _Combo("Head")

    assert controller.apply_motion_correction() is True

    config = registrar.calls[0]["config"]
    assert config.mask_kind != "coarse_liver"
    assert config.transform_kind == "rigid"


def test_joint_does_not_use_coarse_liver_even_when_checked():
    controller, _, view, registrar = _controller(_result())
    controller.registration_config = RegistrationConfig.liver_respiratory()
    view.coarse_liver_checkbox = _CheckBox(True)
    view.registration_site_combo = _Combo("Joint")

    assert controller.apply_motion_correction() is True

    config = registrar.calls[0]["config"]
    assert config.mask_kind != "coarse_liver"
    assert config.transform_kind == "rigid"


def test_head_site_logs_when_it_replaces_a_stored_config(caplog):
    controller, _, view, registrar = _controller(_result())
    controller.registration_config = RegistrationConfig(metric="mind")
    view.coarse_liver_checkbox = _CheckBox(True)
    view.registration_site_combo = _Combo("Head")

    with caplog.at_level(logging.INFO, logger="mvc.models.registration"):
        assert controller.apply_motion_correction() is True

    config = registrar.calls[0]["config"]
    assert config == RegistrationConfig.head()
    assert config.metric != "mind"
    assert config.mask_kind != "coarse_liver"
    assert any(
        "replaces the stored registration config" in record.message
        for record in caplog.records
    )


def test_abdomen_without_combo_keeps_liver_respiratory():
    controller, _, view, registrar = _controller(_result())
    stored = RegistrationConfig.liver_respiratory()
    controller.registration_config = stored
    view.coarse_liver_checkbox = _CheckBox(False)

    assert controller.apply_motion_correction() is True

    assert registrar.calls[0]["config"] is stored
    assert stored.transform_kind == "rigid_bspline"

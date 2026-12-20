"""Pure transitions for the main-window phase.  No Qt."""

import pytest

from mvc.controllers.app_phase import commit, current_state
from mvc.models.app_state import (
    LEGAL_TRANSITIONS,
    Action,
    AppState,
    Event,
    Phase,
    allows,
    block_reason,
    enabled_actions,
    is_sequence_busy,
    transition,
)


def _run(state, event, **kwargs):
    return transition(state, event, **kwargs)


def test_calculate_is_enabled_once_cinema_ends_after_motion_finishes():
    """Motion completes before Cinema ends: no snapshot may disable Calculate."""
    state = AppState()
    state = _run(state, Event.MOTION_STARTED)
    state = _run(state, Event.CINEMA_STARTED)
    assert state.phase is Phase.CINEMA_RUNNING
    assert state.motion_pending is True
    assert Action.CALCULATE not in enabled_actions(state)
    assert is_sequence_busy(state) is True

    state = _run(state, Event.MOTION_SETTLED, produced_temperature=True)
    assert state.phase is Phase.CINEMA_RUNNING
    assert state.motion_pending is False
    assert Action.CALCULATE not in enabled_actions(state)

    state = _run(state, Event.CINEMA_FINISHED)
    assert state.phase is Phase.READY
    assert state.motion_pending is False
    assert is_sequence_busy(state) is False
    assert Action.CALCULATE in enabled_actions(state)
    assert Action.LOAD_SEQUENCE in enabled_actions(state)


def test_calculate_is_enabled_once_cinema_ends_after_motion_is_cancelled():
    state = _run(AppState(), Event.MOTION_STARTED)
    state = _run(state, Event.CINEMA_STARTED)
    state = _run(state, Event.MOTION_SETTLED, produced_temperature=False)
    assert state.phase is Phase.CINEMA_RUNNING
    assert Action.CALCULATE not in enabled_actions(state)

    state = _run(state, Event.CINEMA_FINISHED)
    assert state.phase is Phase.LOADED
    assert state.motion_pending is False
    assert is_sequence_busy(state) is False
    assert Action.CALCULATE in enabled_actions(state)


def test_cinema_end_keeps_calculate_disabled_while_motion_is_still_running():
    state = _run(AppState(), Event.MOTION_STARTED)
    state = _run(state, Event.CINEMA_STARTED)
    state = _run(state, Event.CINEMA_FINISHED)
    assert state.phase is Phase.MOTION_RUNNING
    assert state.motion_pending is True
    assert Action.CALCULATE not in enabled_actions(state)
    assert is_sequence_busy(state) is False

    state = _run(state, Event.MOTION_SETTLED, produced_temperature=True)
    assert state.phase is Phase.READY
    assert Action.CALCULATE in enabled_actions(state)


def test_a_second_motion_settle_during_cinema_does_not_drop_the_map():
    state = _run(AppState(), Event.MOTION_STARTED)
    state = _run(state, Event.CINEMA_STARTED)
    state = _run(state, Event.MOTION_SETTLED, produced_temperature=True)
    again = _run(state, Event.MOTION_SETTLED, produced_temperature=False)
    assert again == state
    done = _run(again, Event.CINEMA_FINISHED)
    assert done.phase is Phase.READY


def test_illegal_events_leave_the_state_unchanged():
    state = AppState(phase=Phase.READY, temperature_ready=True, images_ready=True)
    assert _run(state, Event.CINEMA_FINISHED) is state
    assert _run(state, Event.MOTION_SETTLED) is state
    assert _run(AppState(), Event.CALC_FINISHED) == AppState()


def test_every_phase_has_an_action_set_and_a_reason_when_blocked():
    for phase in Phase:
        state = AppState(phase=phase, motion_pending=phase is Phase.MOTION_RUNNING)
        enabled = enabled_actions(state)
        assert enabled <= frozenset(Action)
        for action in Action:
            reason = block_reason(state, action)
            if action in enabled:
                assert reason is None
            else:
                assert reason
                assert "already running" in reason


def test_legal_table_covers_the_overlap_and_rejects_a_second_cinema():
    assert (Phase.MOTION_RUNNING, Event.CINEMA_STARTED) in LEGAL_TRANSITIONS
    assert (Phase.CINEMA_RUNNING, Event.MOTION_SETTLED) in LEGAL_TRANSITIONS
    assert (Phase.CINEMA_RUNNING, Event.CINEMA_FINISHED) in LEGAL_TRANSITIONS
    assert (Phase.CINEMA_RUNNING, Event.CINEMA_STARTED) not in LEGAL_TRANSITIONS
    assert (Phase.CINEMA_RUNNING, Event.CALC_STARTED) not in LEGAL_TRANSITIONS


def test_sync_calculation_and_reload_move_through_ready_and_loaded():
    state = _run(AppState(), Event.DATA_LOADED)
    assert state.phase is Phase.LOADED
    state = _run(state, Event.CALC_STARTED)
    assert state.phase is Phase.CALCULATING
    assert Action.CALCULATE not in enabled_actions(state)
    state = _run(state, Event.CALC_FINISHED)
    assert state.phase is Phase.READY
    state = _run(state, Event.DATA_INCOMPLETE)
    assert state == AppState()


def test_incomplete_load_during_motion_clears_images_ready():
    """A swallowed DATA_INCOMPLETE used to leave images_ready true."""
    state = _run(AppState(phase=Phase.LOADED, images_ready=True), Event.MOTION_STARTED)
    state = _run(state, Event.DATA_INCOMPLETE)
    assert state.phase is Phase.MOTION_RUNNING
    assert state.motion_pending is True
    assert state.images_ready is False
    assert state.temperature_ready is False
    settled = _run(state, Event.MOTION_SETTLED, produced_temperature=False)
    assert settled.phase is Phase.EMPTY
    assert Action.CALCULATE in enabled_actions(settled)


def test_failed_attempt_keeps_a_previous_temperature_map():
    state = AppState(phase=Phase.READY, temperature_ready=True, images_ready=True)
    state = _run(state, Event.CALC_STARTED)
    failed = _run(state, Event.CALC_FAILED)
    assert failed.phase is Phase.READY
    assert failed.temperature_ready is True
    state = _run(AppState(phase=Phase.READY, temperature_ready=True, images_ready=True), Event.MOTION_STARTED)
    cancelled = _run(state, Event.MOTION_SETTLED, produced_temperature=False)
    assert cancelled.phase is Phase.READY
    assert cancelled.temperature_ready is True


def test_reset_is_idle_only_and_clears_flags():
    ready = AppState(phase=Phase.READY, temperature_ready=True, images_ready=True)
    assert _run(ready, Event.RESET) == AppState()
    cinema = AppState(phase=Phase.CINEMA_RUNNING, images_ready=True, temperature_ready=True)
    assert _run(cinema, Event.RESET) is cinema
    assert Action.RESET not in enabled_actions(cinema)
    assert Action.LOAD_B0 not in enabled_actions(cinema)
    assert Action.THERMOSTAT not in enabled_actions(cinema)
    motion = AppState(phase=Phase.MOTION_RUNNING, motion_pending=True, images_ready=True)
    assert Action.LOAD_SEQUENCE not in enabled_actions(motion)
    assert Action.LOAD_B0 not in enabled_actions(motion)
    assert Action.CINEMA in enabled_actions(motion)
    assert enabled_actions(AppState(phase=Phase.CALCULATING)) == frozenset()


def test_illegal_pairs_are_the_complement_of_the_table():
    for phase in Phase:
        for event in Event:
            state = AppState(
                phase=phase,
                motion_pending=phase in (Phase.MOTION_RUNNING, Phase.CINEMA_RUNNING),
                images_ready=True,
            )
            moved = transition(state, event)
            if allows(state, event):
                assert (phase, event) in LEGAL_TRANSITIONS
            else:
                assert moved is state
                assert (phase, event) not in LEGAL_TRANSITIONS


class _TipButton:
    def __init__(self):
        self.enabled = True
        self.tip = "Calculate two frames"

    def isEnabled(self):
        return self.enabled

    def setEnabled(self, enabled):
        self.enabled = enabled

    def toolTip(self):
        return self.tip

    def setToolTip(self, text):
        self.tip = text


def test_reflect_clears_a_block_tooltip_when_the_action_returns():
    view = type("V", (), {})()
    view.sequence_busy = False
    view.calc_button = _TipButton()
    started = commit(view, Event.CINEMA_STARTED)
    assert started.applied is True
    assert "already running" in view.calc_button.tip
    finished = commit(view, Event.CINEMA_FINISHED)
    assert finished.applied is True
    assert view.calc_button.enabled is True
    assert view.calc_button.tip == "Calculate two frames"

    view.calc_button.tip = "Changed after the first reflect"
    again = commit(view, Event.CINEMA_STARTED)
    assert again.applied is True
    assert "already running" in view.calc_button.tip
    restored = commit(view, Event.CINEMA_FINISHED)
    assert restored.applied is True
    assert view.calc_button.tip == "Changed after the first reflect"


def test_commit_restores_the_phase_when_the_refresh_raises():
    view = type("V", (), {"sequence_busy": False})()
    view.app_state = AppState()

    def _apply(state):
        if state.phase is Phase.CINEMA_RUNNING:
            raise RuntimeError("refresh failed")

    view.apply_app_state = _apply
    try:
        commit(view, Event.CINEMA_STARTED)
    except RuntimeError as exc:
        assert "refresh failed" in str(exc)
    else:
        raise AssertionError("refresh error was swallowed")
    assert view.app_state.phase is Phase.EMPTY


def test_finish_keeps_the_new_phase_when_the_refresh_raises():
    view = type("V", (), {"sequence_busy": False})()
    view.app_state = AppState(phase=Phase.CINEMA_RUNNING, images_ready=True)

    def _apply(state):
        if state.phase is not Phase.CINEMA_RUNNING:
            raise RuntimeError("refresh failed")

    view.apply_app_state = _apply
    result = commit(view, Event.CINEMA_FINISHED)
    assert result.applied is True
    assert view.app_state.phase is Phase.LOADED


def _refresh_fails_on(phase):
    view = type("V", (), {"sequence_busy": False})()

    def _apply(state):
        if state.phase is phase:
            raise RuntimeError("refresh failed")

    view.apply_app_state = _apply
    return view


def _assert_one_traceback(capsys):
    err = capsys.readouterr().err
    assert err.count("Traceback") == 1
    assert "refresh failed" in err


def test_settle_events_keep_the_phase_and_log_a_failed_refresh(capsys):
    motion = _refresh_fails_on(Phase.LOADED)
    motion.app_state = AppState(
        phase=Phase.MOTION_RUNNING, motion_pending=True, images_ready=True
    )
    settled = commit(motion, Event.MOTION_SETTLED, produced_temperature=False)
    assert settled.applied is True
    assert motion.app_state.phase is Phase.LOADED
    _assert_one_traceback(capsys)

    reset = _refresh_fails_on(Phase.EMPTY)
    reset.app_state = AppState(
        phase=Phase.READY, temperature_ready=True, images_ready=True
    )
    cleared = commit(reset, Event.RESET)
    assert cleared.applied is True
    assert reset.app_state.phase is Phase.EMPTY
    _assert_one_traceback(capsys)

    loaded = _refresh_fails_on(Phase.LOADED)
    loaded.app_state = AppState()
    data = commit(loaded, Event.DATA_LOADED)
    assert data.applied is True
    assert loaded.app_state.phase is Phase.LOADED
    _assert_one_traceback(capsys)

    finished = _refresh_fails_on(Phase.READY)
    finished.app_state = AppState(phase=Phase.CALCULATING, images_ready=True)
    done = commit(finished, Event.CALC_FINISHED)
    assert done.applied is True
    assert finished.app_state.phase is Phase.READY
    _assert_one_traceback(capsys)

    failed = _refresh_fails_on(Phase.LOADED)
    failed.app_state = AppState(phase=Phase.CALCULATING, images_ready=True)
    missed = commit(failed, Event.CALC_FAILED)
    assert missed.applied is True
    assert failed.app_state.phase is Phase.LOADED
    _assert_one_traceback(capsys)


def test_a_settle_refresh_that_fails_once_is_retried_quietly(capsys):
    view = type("V", (), {"sequence_busy": False})()
    view.app_state = AppState(phase=Phase.CINEMA_RUNNING, images_ready=True)
    calls = {"n": 0}

    def _apply(state):
        calls["n"] += 1
        if calls["n"] == 1 and state.phase is not Phase.CINEMA_RUNNING:
            raise RuntimeError("refresh failed once")

    view.apply_app_state = _apply
    result = commit(view, Event.CINEMA_FINISHED)
    assert result.applied is True
    assert view.app_state.phase is Phase.LOADED
    assert calls["n"] == 2
    assert capsys.readouterr().err == ""


def test_a_tooltip_edited_while_blocked_is_not_kept():
    """Base is captured only while the tip is not one this helper wrote."""
    view = type("V", (), {"sequence_busy": False})()
    view.calc_button = _TipButton()
    view.calc_button.tip = "original"
    commit(view, Event.CINEMA_STARTED)
    view.calc_button.tip = "edited while blocked"
    commit(view, Event.MOTION_SETTLED)
    assert "already running" in view.calc_button.tip
    commit(view, Event.CINEMA_FINISHED)
    assert view.calc_button.tip == "original"


def test_start_rollback_forces_the_old_phase_when_restore_also_fails():
    view = type("V", (), {"sequence_busy": False})()
    view.app_state = AppState(phase=Phase.LOADED, images_ready=True)
    view.touched = False

    def _apply(state):
        if state.phase is Phase.CINEMA_RUNNING:
            view.touched = True
        raise RuntimeError("refresh failed")

    view.apply_app_state = _apply
    try:
        commit(view, Event.CINEMA_STARTED)
    except RuntimeError as exc:
        assert "refresh failed" in str(exc)
    else:
        raise AssertionError("refresh error was swallowed")
    assert view.app_state.phase is Phase.LOADED
    assert view.touched is True


def test_a_base_tooltip_that_says_already_running_is_restored():
    view = type("V", (), {"sequence_busy": False})()
    view.calc_button = _TipButton()
    view.calc_button.tip = "The lab notes say a job is already running"
    commit(view, Event.CINEMA_STARTED)
    assert view.calc_button.tip != "The lab notes say a job is already running"
    commit(view, Event.CINEMA_FINISHED)
    assert view.calc_button.tip == "The lab notes say a job is already running"


def test_refused_commit_does_not_clobber_a_preset_sequence_busy():
    view = type("V", (), {})()
    view.sequence_busy = True
    refused = commit(view, Event.CALC_STARTED)
    assert refused.applied is False
    assert refused.state.phase is Phase.CINEMA_RUNNING
    assert view.sequence_busy is True
    assert current_state(view).phase is Phase.CINEMA_RUNNING


@pytest.mark.parametrize(
    "phase",
    [Phase.EMPTY, Phase.LOADED, Phase.READY],
)
def test_cinema_can_start_from_an_idle_phase(phase):
    state = AppState(phase=phase, images_ready=phase is not Phase.EMPTY)
    started = _run(state, Event.CINEMA_STARTED)
    assert started.phase is Phase.CINEMA_RUNNING
    assert started.motion_pending is False
    assert enabled_actions(started) == frozenset()
    finished = _run(started, Event.CINEMA_FINISHED)
    assert Action.CALCULATE in enabled_actions(finished)
    assert is_sequence_busy(finished) is False


def test_a_closed_dialog_drops_its_fault_id(capsys):
    from mvc.controllers.app_phase import dismiss_dialog

    class _BlockOnce:
        def blockSignals(self, _blocked):
            raise RuntimeError("block failed")

        def close(self):
            return None

    owner = type("O", (), {})()
    dialog = _BlockOnce()
    owner.progress_dialog = dialog
    assert dismiss_dialog(owner, "progress_dialog") is True
    assert owner.progress_dialog is None
    assert id(dialog) not in owner._dialog_block_logged
    owner.progress_dialog = dialog
    assert dismiss_dialog(owner, "progress_dialog", log=False) is True
    # The same object is a new attempt.  Forgetting the id is what lets
    # this log=False call print instead of treating the address as seen.
    assert capsys.readouterr().err.count("Traceback") == 2


def test_a_dialog_that_later_closes_drops_its_refused_id(capsys):
    from mvc.controllers.app_phase import dismiss_dialog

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

    owner = type("O", (), {})()
    dialog = _ThenCloses()
    owner.progress_dialog = dialog
    assert dismiss_dialog(owner, "progress_dialog") is False
    assert id(dialog) in owner._dialog_refused_logged
    capsys.readouterr()

    assert dismiss_dialog(owner, "progress_dialog") is True
    assert owner.progress_dialog is None
    assert id(dialog) not in owner._dialog_refused_logged

    owner.progress_dialog = dialog
    assert dismiss_dialog(owner, "progress_dialog", log=False) is False
    assert capsys.readouterr().err.count("close() returned False") == 1

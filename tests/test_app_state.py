"""Pure transitions for the main-window phase.  No Qt."""

import pytest

from mvc.models.app_state import (
    LEGAL_TRANSITIONS,
    Action,
    AppState,
    Event,
    Phase,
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

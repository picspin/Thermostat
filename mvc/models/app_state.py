"""Explicit application phase for the main window.

Pure Python: no Qt.  Button availability is a function of the phase, and
the only legal moves are listed in ``LEGAL_TRANSITIONS``.  Callers apply
the returned state to widgets; they do not keep their own enabled-flags.

Cinema and a two-frame motion correction can overlap.  ``motion_pending``
remembers that overlap so Cinema's end does not restore a button snapshot.
When the motion job has already finished or been cancelled, leaving Cinema
enables Calculate.  When the motion job is still running, the phase returns
to ``MOTION_RUNNING`` and Calculate stays disabled.
"""

from dataclasses import dataclass, replace
from enum import Enum


class Phase(Enum):
    EMPTY = "empty"
    LOADED = "loaded"
    CALCULATING = "calculating"
    MOTION_RUNNING = "motion_running"
    CINEMA_RUNNING = "cinema_running"
    READY = "ready"


class Event(Enum):
    DATA_LOADED = "data_loaded"
    DATA_INCOMPLETE = "data_incomplete"
    CALC_STARTED = "calc_started"
    CALC_FINISHED = "calc_finished"
    CALC_FAILED = "calc_failed"
    MOTION_STARTED = "motion_started"
    MOTION_SETTLED = "motion_settled"
    CINEMA_STARTED = "cinema_started"
    CINEMA_FINISHED = "cinema_finished"


class Action(Enum):
    LOAD_BASELINE = "load_baseline"
    LOAD_SEQUENCE = "load_sequence"
    CALCULATE = "calculate"
    CINEMA = "cinema"


@dataclass(frozen=True)
class AppState:
    """Phase plus the facts a single enum cannot hold during an overlap."""

    phase: Phase = Phase.EMPTY
    motion_pending: bool = False
    temperature_ready: bool = False
    images_ready: bool = False


_ALL_ACTIONS = frozenset(Action)
_WHILE_CALCULATING = _ALL_ACTIONS - {Action.CALCULATE}

# Phase is the only input.  Overlap flags affect the next phase, not the
# buttons of the current one: Cinema stays fully gated until it leaves.
_ENABLED = {
    Phase.EMPTY: _ALL_ACTIONS,
    Phase.LOADED: _ALL_ACTIONS,
    Phase.READY: _ALL_ACTIONS,
    Phase.CALCULATING: _WHILE_CALCULATING,
    Phase.MOTION_RUNNING: _WHILE_CALCULATING,
    Phase.CINEMA_RUNNING: frozenset(),
}

# (phase, event) pairs ``transition`` will honor.  Anything else is a no-op
# so a stale callback cannot move the UI.
LEGAL_TRANSITIONS = frozenset({
    (Phase.EMPTY, Event.DATA_LOADED),
    (Phase.EMPTY, Event.DATA_INCOMPLETE),
    (Phase.EMPTY, Event.CALC_STARTED),
    (Phase.EMPTY, Event.MOTION_STARTED),
    (Phase.EMPTY, Event.CINEMA_STARTED),
    (Phase.LOADED, Event.DATA_LOADED),
    (Phase.LOADED, Event.DATA_INCOMPLETE),
    (Phase.LOADED, Event.CALC_STARTED),
    (Phase.LOADED, Event.MOTION_STARTED),
    (Phase.LOADED, Event.CINEMA_STARTED),
    (Phase.READY, Event.DATA_LOADED),
    (Phase.READY, Event.DATA_INCOMPLETE),
    (Phase.READY, Event.CALC_STARTED),
    (Phase.READY, Event.MOTION_STARTED),
    (Phase.READY, Event.CINEMA_STARTED),
    (Phase.CALCULATING, Event.CALC_FINISHED),
    (Phase.CALCULATING, Event.CALC_FAILED),
    (Phase.MOTION_RUNNING, Event.MOTION_SETTLED),
    (Phase.MOTION_RUNNING, Event.CINEMA_STARTED),
    (Phase.CINEMA_RUNNING, Event.MOTION_SETTLED),
    (Phase.CINEMA_RUNNING, Event.CINEMA_FINISHED),
})


def enabled_actions(state):
    """Actions the user may trigger in ``state``.

    ``EMPTY`` still allows Calculate: a click with nothing loaded reports
    the missing DICOM data, which is not a phase block.
    """
    return _ENABLED[state.phase]


def block_reason(state, action):
    """Why ``action`` cannot be clicked, or ``None`` when it can.

    The text matches the refusals the controllers already show, so a
    disabled control explains itself instead of waiting for the click.
    """
    if action in enabled_actions(state):
        return None
    if state.phase is Phase.CINEMA_RUNNING:
        if action is Action.CALCULATE:
            return (
                "A temperature sequence is already running. "
                "Wait for it to finish or cancel it before calculating a temperature."
            )
        if action is Action.CINEMA:
            return "A temperature sequence is already running"
        return (
            "A temperature sequence is already running. "
            "Wait for it to finish or cancel it before loading another sequence."
        )
    if state.phase is Phase.MOTION_RUNNING:
        return "Motion correction is already running"
    if state.phase is Phase.CALCULATING:
        return "A temperature calculation is already running."
    return "This action is not available right now."


def is_sequence_busy(state):
    """Cinema is on the worker.  This replaces a flag stored on the view."""
    return state.phase is Phase.CINEMA_RUNNING


def transition(state, event, *, produced_temperature=False):
    """Next state after ``event``.

    Illegal pairs return ``state`` unchanged.  ``produced_temperature`` is
    only read for ``MOTION_SETTLED``: the worker calculated a map.
    """
    if (state.phase, event) not in LEGAL_TRANSITIONS:
        return state
    phase = state.phase
    if event is Event.DATA_LOADED:
        return replace(
            state,
            phase=Phase.LOADED,
            motion_pending=False,
            temperature_ready=False,
            images_ready=True,
        )
    if event is Event.DATA_INCOMPLETE:
        return AppState()
    if event is Event.CALC_STARTED:
        return replace(
            state,
            phase=Phase.CALCULATING,
            motion_pending=False,
            images_ready=True,
        )
    if event is Event.CALC_FINISHED:
        return replace(
            state,
            phase=Phase.READY,
            motion_pending=False,
            temperature_ready=True,
            images_ready=True,
        )
    if event is Event.CALC_FAILED:
        images = state.images_ready
        return replace(
            state,
            phase=Phase.LOADED if images else Phase.EMPTY,
            motion_pending=False,
            temperature_ready=False,
            images_ready=images,
        )
    if event is Event.MOTION_STARTED:
        return replace(
            state,
            phase=Phase.MOTION_RUNNING,
            motion_pending=True,
            images_ready=True,
        )
    if event is Event.CINEMA_STARTED:
        pending = state.motion_pending or phase is Phase.MOTION_RUNNING
        return replace(state, phase=Phase.CINEMA_RUNNING, motion_pending=pending)
    if event is Event.MOTION_SETTLED:
        # A second settle (cancel after the worker already landed) must not
        # clear a temperature the first settle recorded.
        if phase is Phase.CINEMA_RUNNING and not state.motion_pending:
            return state
        if phase is Phase.CINEMA_RUNNING:
            return replace(
                state,
                motion_pending=False,
                temperature_ready=state.temperature_ready or bool(produced_temperature),
            )
        if produced_temperature:
            return replace(
                state,
                phase=Phase.READY,
                motion_pending=False,
                temperature_ready=True,
                images_ready=True,
            )
        images = state.images_ready
        return replace(
            state,
            phase=Phase.LOADED if images else Phase.EMPTY,
            motion_pending=False,
            temperature_ready=False,
            images_ready=images,
        )
    # CINEMA_FINISHED.  Do not copy the buttons from when Cinema started.
    if state.motion_pending:
        return replace(state, phase=Phase.MOTION_RUNNING, motion_pending=True)
    if state.temperature_ready:
        return replace(state, phase=Phase.READY, motion_pending=False)
    if state.images_ready:
        return replace(
            state,
            phase=Phase.LOADED,
            motion_pending=False,
            temperature_ready=False,
        )
    return AppState()


_BUTTON_ATTRS = (
    ("load_baseline_button", Action.LOAD_BASELINE),
    ("load_sequence_button", Action.LOAD_SEQUENCE),
    ("calc_button", Action.CALCULATE),
    ("cinema_button", Action.CINEMA),
)


def view_sequence_busy(view):
    """Read the derived flag.  A view that has never stored a phase is idle.

    Test doubles may still carry a plain ``sequence_busy`` attribute until
    the first commit.  A real ``ThermometryView`` exposes the same name as
    a property of ``app_state`` and does not keep an instance attribute.
    """
    state = getattr(view, "app_state", None)
    if isinstance(state, AppState):
        return is_sequence_busy(state)
    return bool(getattr(view, "sequence_busy", False))


def reflect(view, state):
    """Store ``state`` and push it to widgets.  The view method wins when present."""
    view.app_state = state
    apply = getattr(view, "apply_app_state", None)
    if callable(apply):
        apply(state)
    else:
        enabled = enabled_actions(state)
        for name, action in _BUTTON_ATTRS:
            button = getattr(view, name, None)
            if button is None or not hasattr(button, "setEnabled"):
                continue
            button.setEnabled(action in enabled)
            reason = block_reason(state, action)
            if reason and hasattr(button, "setToolTip"):
                button.setToolTip(reason)
    sequence_busy = getattr(type(view), "sequence_busy", None)
    if not isinstance(sequence_busy, property):
        try:
            view.sequence_busy = is_sequence_busy(state)
        except Exception:
            pass
    return state


def commit(view, event, **kwargs):
    """Apply one event and write the widgets.  Returns the state now shown."""
    state = getattr(view, "app_state", None)
    if not isinstance(state, AppState):
        state = AppState()
    return reflect(view, transition(state, event, **kwargs))

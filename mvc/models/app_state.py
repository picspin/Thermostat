"""Explicit application phase for the main window.

Pure Python: no Qt.  Button availability is a function of the phase, and
the only legal moves are listed in ``LEGAL_TRANSITIONS``.  Widget updates
live in ``mvc.controllers.app_phase``; this module only decides the next
phase.

Cinema and a two-frame motion correction can overlap.  ``motion_pending``
remembers that overlap so Cinema's end does not restore a button snapshot.
When the motion job has already finished or been cancelled, leaving Cinema
enables Calculate.  When the motion job is still running, the phase returns
to ``MOTION_RUNNING`` and Calculate stays disabled.

``temperature_ready`` means a successful calculation's map is still the one
on the model.  A later attempt that produces no new map (cancel, failure,
discarded registration) does not clear it.  Replacing the images does.

An illegal ``(phase, event)`` pair returns the same state object.  Callers
that are about to do work must check ``allows`` (or ``commit(...).applied``)
and skip the side effect.  A silent no-op is not permission to continue.

The phase gates the GUI slots: Generate Cinema, the Calculate button
(``begin_calculate_temperature``), Load Baseline / Sequence / B0, Reset,
and Thermostat.  Direct methods such as ``calculate_temperature``,
``apply_motion_correction``, and ``load_real1`` do not consult it; tests
and other callers use those on purpose.  Save Temperature Map / Data and
Save ROI are reads of whatever the model currently holds, so they are not
gated either.  ``RESET`` clears the two-frame images only.  The loaded
sequence paths stay, and Cinema can still play them.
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
    RESET = "reset"


class Action(Enum):
    LOAD_BASELINE = "load_baseline"
    LOAD_SEQUENCE = "load_sequence"
    LOAD_B0 = "load_b0"
    CALCULATE = "calculate"
    CINEMA = "cinema"
    RESET = "reset"
    THERMOSTAT = "thermostat"


@dataclass(frozen=True)
class AppState:
    """Phase plus the facts a single enum cannot hold during an overlap."""

    phase: Phase = Phase.EMPTY
    motion_pending: bool = False
    temperature_ready: bool = False
    images_ready: bool = False


# Idle phases can load, calculate, play Cinema, reset, or open Thermostat.
# EMPTY still allows Calculate: a click with nothing loaded reports the
# missing DICOM data, which is not a phase block.
_IDLE_ACTIONS = frozenset(Action)

# Synchronous calculation holds the UI thread.  No other model-touching
# action is legal at the same time; a programmatic re-entry must be refused
# by ``allows``, not merely left unreachable.
_WHILE_CALCULATING = frozenset()

# Motion correction is the long job.  Cinema may start on top of it (that
# overlap is why this phase exists).  Thermostat reads a sequence that has
# already finished, not the worker.  Loads, B0, Calculate, and Reset would
# change the images or the flags under the job, so they stay off.
_WHILE_MOTION = frozenset({Action.CINEMA, Action.THERMOSTAT})

# Cinema shares the thermometry model and reads the B0 map frame by frame.
# Load, B0, Calculate, Reset, a second Cinema, and Thermostat stay off until
# the worker finishes.  Reset during Cinema would clear the model while the
# worker still runs; a mid-run B0 load would change the map for later frames.
_WHILE_CINEMA = frozenset()

_ENABLED = {
    Phase.EMPTY: _IDLE_ACTIONS,
    Phase.LOADED: _IDLE_ACTIONS,
    Phase.READY: _IDLE_ACTIONS,
    Phase.CALCULATING: _WHILE_CALCULATING,
    Phase.MOTION_RUNNING: _WHILE_MOTION,
    Phase.CINEMA_RUNNING: _WHILE_CINEMA,
}

_IDLE_PHASES = (Phase.EMPTY, Phase.LOADED, Phase.READY)
_IDLE_EVENTS = (
    Event.DATA_LOADED,
    Event.DATA_INCOMPLETE,
    Event.CALC_STARTED,
    Event.MOTION_STARTED,
    Event.CINEMA_STARTED,
    Event.RESET,
)

# Anything absent from this set is refused.  ``transition`` returns the same
# object; ``commit`` reports ``applied=False`` and the caller must not proceed.
LEGAL_TRANSITIONS = frozenset(
    [(phase, event) for phase in _IDLE_PHASES for event in _IDLE_EVENTS]
    + [
        (Phase.CALCULATING, Event.CALC_FINISHED),
        (Phase.CALCULATING, Event.CALC_FAILED),
        (Phase.MOTION_RUNNING, Event.MOTION_SETTLED),
        (Phase.MOTION_RUNNING, Event.CINEMA_STARTED),
        # A load that did replace images during motion must update the flags
        # without leaving the phase.  The buttons are disabled; this is the
        # honest result if a caller commits the event anyway.
        (Phase.MOTION_RUNNING, Event.DATA_LOADED),
        (Phase.MOTION_RUNNING, Event.DATA_INCOMPLETE),
        (Phase.CINEMA_RUNNING, Event.MOTION_SETTLED),
        (Phase.CINEMA_RUNNING, Event.CINEMA_FINISHED),
    ]
)


def enabled_actions(state):
    """Actions the user may trigger in ``state``."""
    return _ENABLED[state.phase]


def allows(state, event):
    """True when ``event`` is a legal move from ``state.phase``."""
    return (state.phase, event) in LEGAL_TRANSITIONS


def block_reason(state, action):
    """Why ``action`` cannot be clicked, or ``None`` when it can.

    The text matches the refusals the controllers show, so a disabled
    control explains itself instead of waiting for the click.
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
        if action is Action.LOAD_B0:
            return (
                "A temperature sequence is already running. "
                "Wait for it to finish or cancel it before loading a B0 map."
            )
        if action is Action.RESET:
            return (
                "A temperature sequence is already running. "
                "Wait for it to finish or cancel it before resetting."
            )
        if action is Action.THERMOSTAT:
            return (
                "A temperature sequence is already running. "
                "Wait for it to finish or cancel it before generating a thermostat curve."
            )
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


def _after_attempt(state, produced):
    """Phase after a calculation that did not enter Cinema.

    A new map sets ``temperature_ready``.  An attempt that produces nothing
    leaves a previous map in place, so the flag stays set.
    """
    ready = bool(produced) or state.temperature_ready
    if ready:
        return replace(
            state,
            phase=Phase.READY,
            motion_pending=False,
            temperature_ready=True,
            images_ready=True if produced else state.images_ready,
        )
    if state.images_ready:
        return replace(
            state,
            phase=Phase.LOADED,
            motion_pending=False,
            temperature_ready=False,
        )
    return AppState()


def transition(state, event, *, produced_temperature=False):
    """Next state after ``event``.

    Illegal pairs return ``state`` itself (``result is state``).  That is a
    refusal, not a successful no-op the caller may build on.
    ``produced_temperature`` is only read for ``MOTION_SETTLED``.
    """
    if not allows(state, event):
        return state
    phase = state.phase
    if event is Event.RESET:
        return AppState()
    if event is Event.DATA_LOADED:
        if phase is Phase.MOTION_RUNNING:
            return replace(state, images_ready=True, temperature_ready=False)
        return replace(
            state,
            phase=Phase.LOADED,
            motion_pending=False,
            temperature_ready=False,
            images_ready=True,
        )
    if event is Event.DATA_INCOMPLETE:
        if phase is Phase.MOTION_RUNNING:
            return replace(state, images_ready=False, temperature_ready=False)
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
        return _after_attempt(state, False)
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
                temperature_ready=(
                    state.temperature_ready or bool(produced_temperature)
                ),
            )
        return _after_attempt(state, bool(produced_temperature))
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

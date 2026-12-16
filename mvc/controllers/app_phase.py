"""Bind an ``AppState`` to a view.  The model module stays free of widgets.

``commit`` is the only write.  When the event is not legal it returns
``applied=False`` and does not touch the view.  Callers must stop before
the side effect in that case; ignoring ``applied`` re-opens the hole where
the phase and the work disagree.
"""

from dataclasses import dataclass

from mvc.models.app_state import (
    Action,
    AppState,
    Phase,
    allows,
    block_reason,
    enabled_actions,
    is_sequence_busy,
    transition,
)


@dataclass(frozen=True)
class CommitResult:
    state: AppState
    applied: bool


_BUTTON_ATTRS = (
    ("load_baseline_button", Action.LOAD_BASELINE),
    ("load_sequence_button", Action.LOAD_SEQUENCE),
    ("load_b0_button", Action.LOAD_B0),
    ("calc_button", Action.CALCULATE),
    ("cinema_button", Action.CINEMA),
    ("thermostat_button", Action.THERMOSTAT),
)


def current_state(view):
    """Phase stored on ``view``.

    A double that preset ``sequence_busy`` and has no phase is already in
    Cinema.  Do not invent ``EMPTY`` and then overwrite that flag.
    """
    state = getattr(view, "app_state", None)
    if isinstance(state, AppState):
        return state
    if bool(getattr(view, "sequence_busy", False)):
        return AppState(phase=Phase.CINEMA_RUNNING)
    return AppState()


def view_sequence_busy(view):
    """Read the derived flag.  A view that has never stored a phase is idle."""
    return is_sequence_busy(current_state(view))


def _phase_block_tip(text):
    """True for a tooltip this module wrote while an action was blocked."""
    if not text:
        return False
    return "already running" in text or text == "This action is not available right now."


def _apply_button_tooltip(button, reason):
    """Show ``reason`` while blocked, and restore whatever the caller set last.

    The saved base is refreshed whenever the visible tip is not one of ours,
    so a tooltip changed after the first reflect is not stuck.
    """
    current = button.toolTip() if hasattr(button, "toolTip") else ""
    if reason:
        if not _phase_block_tip(current):
            button._phase_base_tooltip = current
        elif not hasattr(button, "_phase_base_tooltip"):
            button._phase_base_tooltip = ""
        button.setToolTip(reason)
        return
    if _phase_block_tip(current):
        button.setToolTip(getattr(button, "_phase_base_tooltip", ""))
        return
    button._phase_base_tooltip = current
    button.setToolTip(current)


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
            if hasattr(button, "setToolTip"):
                _apply_button_tooltip(button, block_reason(state, action))
    sequence_busy = getattr(type(view), "sequence_busy", None)
    if not isinstance(sequence_busy, property):
        view.sequence_busy = is_sequence_busy(state)
    return state


def commit(view, event, **kwargs):
    """Apply one legal event and write the widgets.

    Returns ``applied=False`` without writing when the move is not in the
    table.  The caller must not perform the corresponding side effect.

    If the widget refresh raises after the new phase was stored, the
    previous phase is written back and the exception propagates.  A
    half-applied Cinema start must not leave the phase running with no
    worker.
    """
    state = current_state(view)
    if not allows(state, event):
        return CommitResult(state, False)
    new_state = transition(state, event, **kwargs)
    try:
        reflect(view, new_state)
    except Exception:
        try:
            reflect(view, state)
        except Exception:
            view.app_state = state
        raise
    return CommitResult(new_state, True)


def refuse(view, action):
    """Show why ``action`` is blocked.  True means the caller must stop."""
    state = current_state(view)
    if action in enabled_actions(state):
        return False
    reason = block_reason(state, action)
    show = getattr(view, "show_error", None)
    if reason and callable(show):
        show(reason)
    return True

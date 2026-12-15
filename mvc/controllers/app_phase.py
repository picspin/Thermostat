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
                reason = block_reason(state, action)
                base = getattr(button, "_phase_base_tooltip", None)
                if base is None:
                    base = button.toolTip() if hasattr(button, "toolTip") else ""
                    button._phase_base_tooltip = base
                button.setToolTip(reason if reason else base)
    sequence_busy = getattr(type(view), "sequence_busy", None)
    if not isinstance(sequence_busy, property):
        view.sequence_busy = is_sequence_busy(state)
    return state


def commit(view, event, **kwargs):
    """Apply one legal event and write the widgets.

    Returns ``applied=False`` without writing when the move is not in the
    table.  The caller must not perform the corresponding side effect.
    """
    state = current_state(view)
    if not allows(state, event):
        return CommitResult(state, False)
    new_state = transition(state, event, **kwargs)
    reflect(view, new_state)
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

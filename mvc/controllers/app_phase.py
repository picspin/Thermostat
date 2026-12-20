"""Bind an ``AppState`` to a view.  The model module stays free of widgets.

``commit`` is the only write.  When the event is not legal it returns
``applied=False`` and does not touch the view.  Callers must stop before
the side effect in that case; ignoring ``applied`` re-opens the hole where
the phase and the work disagree.
"""

import sys
import traceback
from dataclasses import dataclass

from mvc.models.app_state import (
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


def apply_button_tooltip(button, reason):
    """Show ``reason`` while blocked, and restore the last caller-owned tip.

    A flag marks tips this helper wrote, so a base tooltip that happens to
    say "already running" is still saved and restored.  The real window and
    the test-double path both use this.

    The caller-owned base is captured only while the visible tip is not one
    this helper wrote.  A ``setToolTip`` during a block is overwritten on
    the next refresh and is not stored; the text from before the block is
    what comes back.  Construction-time tips are the only ones the window
    sets today.
    """
    current = button.toolTip() if hasattr(button, "toolTip") else ""
    if reason:
        if not getattr(button, "_phase_tip_is_ours", False):
            button._phase_base_tooltip = current
        button._phase_tip_is_ours = True
        button.setToolTip(reason)
        return
    if getattr(button, "_phase_tip_is_ours", False):
        button.setToolTip(getattr(button, "_phase_base_tooltip", ""))
    else:
        button._phase_base_tooltip = current
        button.setToolTip(current)
    button._phase_tip_is_ours = False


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
                apply_button_tooltip(button, block_reason(state, action))
    sequence_busy = getattr(type(view), "sequence_busy", None)
    if not isinstance(sequence_busy, property):
        view.sequence_busy = is_sequence_busy(state)
    return state


def commit(view, event, **kwargs):
    """Apply one legal event and write the widgets.

    Returns ``applied=False`` without writing when the move is not in the
    table.  The caller must not perform the corresponding side effect.

    A start (``CINEMA_STARTED``, ``MOTION_STARTED``, ``CALC_STARTED``) whose
    widget refresh raises is rolled back: no worker is running, so the phase
    must not stay busy.  The rollback is best-effort.  If restoring the old
    widgets also raises, ``app_state`` is forced back and widgets already
    touched by the failed refresh can disagree with it until the next
    successful reflect.

    A settle or finish (``MOTION_SETTLED``, ``CINEMA_FINISHED``,
    ``CALC_FINISHED``, ``CALC_FAILED``, ``RESET``, and the data events)
    keeps the new phase.  The job is already over; rolling back would
    leave Calculate disabled and skip the caller's dialog close.  A
    refresh failure on those events is printed and not propagated.  If
    both attempts fail, widgets can stay on the previous gate (disabled
    buttons, block tooltips) until the next reflect that succeeds.
    """
    state = current_state(view)
    if not allows(state, event):
        return CommitResult(state, False)
    new_state = transition(state, event, **kwargs)
    try:
        reflect(view, new_state)
    except Exception:
        if event in _ROLL_BACK_WHEN_REFRESH_FAILS:
            try:
                reflect(view, state)
            except Exception:
                view.app_state = state
            raise
        try:
            reflect(view, new_state)
        except Exception:
            # One traceback, without the failed first attempt chained on.
            # Printing both dumped the same failure three times.
            traceback.print_exc(chain=False)
            view.app_state = new_state
    return CommitResult(new_state, True)


# Starting these leaves a job that has not begun.  A failed refresh must
# not report that job as running.  Every other event is a settle, a
# finish, or a data change: keep the new phase.
_ROLL_BACK_WHEN_REFRESH_FAILS = frozenset({
    Event.CINEMA_STARTED,
    Event.MOTION_STARTED,
    Event.CALC_STARTED,
})


class DialogStillOpen(RuntimeError):
    """A close was already logged and the dialog is still open.

    The handler retries with ``log=False``.  That retry does not print the
    close failure again.  A ``blockSignals`` failure that did not happen on
    the logged attempt is still printed.
    """


def dismiss_dialog(owner, attr, log=True):
    """Close the dialog stored at ``owner.attr``.

    True means the reference was cleared.  False means it is still open:
    ``close()`` raised, or it returned False because the close was ignored.
    A retry does not print that close failure again.  A ``blockSignals``
    failure is printed the first time it happens for this dialog.  When
    the dialog does close, its id is dropped, so a later dialog that
    reuses the address is not treated as already logged.
    """
    dialog = getattr(owner, attr, None)
    if dialog is None:
        return True
    try:
        dialog.blockSignals(True)
    except Exception:
        _log_dialog_fault(owner, dialog, "_dialog_block_logged", log)
    try:
        closed = dialog.close()
    except Exception:
        if log:
            traceback.print_exc(chain=False)
        return False
    if closed is False:
        _log_dialog_fault(
            owner,
            dialog,
            "_dialog_refused_logged",
            log,
            message=f"{attr} close() returned False",
        )
        return False
    setattr(owner, attr, None)
    _forget_dialog(owner, dialog)
    return True


def _log_dialog_fault(owner, dialog, seen_attr, log, message=None):
    """Print a fault once per dialog when ``log`` is false on a retry."""
    seen = getattr(owner, seen_attr, None)
    if seen is None:
        seen = set()
        setattr(owner, seen_attr, seen)
    key = id(dialog)
    if not log and key in seen:
        return
    if message is None:
        traceback.print_exc(chain=False)
    else:
        print(message, file=sys.stderr)
    seen.add(key)


def _forget_dialog(owner, dialog):
    """Drop a closed dialog so a reused id is not treated as already logged."""
    key = id(dialog)
    for attr in ("_dialog_block_logged", "_dialog_refused_logged"):
        seen = getattr(owner, attr, None)
        if seen is not None:
            seen.discard(key)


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

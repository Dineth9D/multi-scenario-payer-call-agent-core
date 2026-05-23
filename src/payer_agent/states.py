"""Explicit state machine for the call.

Modeled as an enum so transitions are easy to log, test, and reason about.
The agent never leaves a state by silent fall-through - every transition
goes through `CallStateMachine.transition` and ends up in the transcript.
"""

from __future__ import annotations

from enum import StrEnum


class CallState(StrEnum):
    INIT = "init"
    DIALING = "dialing"
    IVR_NAV = "ivr_nav"
    ON_HOLD = "on_hold"
    INTERVIEW = "interview"
    RECONCILE = "reconcile"
    EXTRACT = "extract"
    DONE = "done"
    BLOCKED = "blocked"


LEGAL_TRANSITIONS: dict[CallState, frozenset[CallState]] = {
    CallState.INIT: frozenset({CallState.DIALING, CallState.BLOCKED}),
    CallState.DIALING: frozenset({CallState.IVR_NAV, CallState.BLOCKED}),
    CallState.IVR_NAV: frozenset({CallState.ON_HOLD, CallState.BLOCKED}),
    CallState.ON_HOLD: frozenset({CallState.INTERVIEW, CallState.BLOCKED}),
    CallState.INTERVIEW: frozenset(
        {CallState.RECONCILE, CallState.ON_HOLD, CallState.BLOCKED}
    ),
    CallState.RECONCILE: frozenset({CallState.EXTRACT, CallState.BLOCKED}),
    CallState.EXTRACT: frozenset({CallState.DONE, CallState.BLOCKED}),
    CallState.DONE: frozenset(),
    CallState.BLOCKED: frozenset(),
}


class IllegalTransition(RuntimeError):
    def __init__(self, src: CallState, dst: CallState) -> None:
        super().__init__(f"illegal transition: {src} -> {dst}")


class CallStateMachine:
    """Tracks the current state and enforces legal transitions."""

    def __init__(self) -> None:
        self._state = CallState.INIT
        self._history: list[CallState] = [CallState.INIT]

    @property
    def state(self) -> CallState:
        return self._state

    @property
    def history(self) -> list[CallState]:
        return list(self._history)

    def transition(self, dst: CallState) -> None:
        if dst not in LEGAL_TRANSITIONS[self._state]:
            raise IllegalTransition(self._state, dst)
        self._state = dst
        self._history.append(dst)

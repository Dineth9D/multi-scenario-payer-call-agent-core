"""Typed domain errors for the agent core.

These are raised internally and translated into BLOCKED results at the
state-machine boundary. They are never surfaced to the caller as exceptions.
"""

from __future__ import annotations


class AgentError(Exception):
    """Base for all agent domain errors."""


class PayerUnreachable(AgentError):
    """The MockPayer reported `unreachable` at dial time."""


class CallDropped(AgentError):
    """The MockPayer reported `dropped` mid-conversation."""

    def __init__(self, after_intent: str | None = None) -> None:
        super().__init__(f"call dropped after intent={after_intent!r}")
        self.after_intent = after_intent


class TransferLoop(AgentError):
    """The rep transferred us more times than the configured limit."""

    def __init__(self, count: int) -> None:
        super().__init__(f"transfer loop exceeded: {count}")
        self.count = count


class ContradictionError(AgentError):
    """Two parsed values disagree for the same intent."""

    def __init__(self, intent: str, values: list[object]) -> None:
        super().__init__(f"contradictory answers for intent={intent!r}: {values!r}")
        self.intent = intent
        self.values = values


class LowConfidenceError(AgentError):
    """LLM fallback returned a value below the confidence threshold."""

    def __init__(self, intent: str, confidence: float) -> None:
        super().__init__(f"low confidence for intent={intent!r}: {confidence:.2f}")
        self.intent = intent
        self.confidence = confidence


class MissingRequiredField(AgentError):
    """A required intent ended the interview with no parseable value."""

    def __init__(self, intent: str) -> None:
        super().__init__(f"required intent never resolved: {intent!r}")
        self.intent = intent

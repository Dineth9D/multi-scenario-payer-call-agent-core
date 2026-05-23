"""Transcript and Turn types. Captures everything needed to replay any decision."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


def _now() -> str:
    return datetime.now(UTC).isoformat()


class IVRStep(BaseModel):
    model_config = ConfigDict(frozen=True)
    prompt: str
    digit_sent: str
    at: str = Field(default_factory=_now)


class LLMCallRecord(BaseModel):
    """Observability for every LLM invocation. Lands in the transcript."""

    model_config = ConfigDict(frozen=True)
    model: str
    prompt_version: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int
    classification: str
    confidence: float
    at: str = Field(default_factory=_now)


class Turn(BaseModel):
    model_config = ConfigDict(frozen=True)
    intent: str
    question_sent: str  # redacted form actually crossed to MockPayer.ask
    rep_text: str
    parser: str
    parser_value: Any
    parser_confidence: float
    parseable: bool
    multiple_values: bool = False
    used_llm: bool = False
    llm_call: LLMCallRecord | None = None
    transfer_detected: bool = False
    at: str = Field(default_factory=_now)


class TranscriptEvent(BaseModel):
    """Free-form transcript event: state transitions, errors, retries."""

    model_config = ConfigDict(frozen=True)
    kind: Literal[
        "state_change", "retry", "error", "transfer", "hold", "info"
    ]
    detail: str
    at: str = Field(default_factory=_now)


class Transcript(BaseModel):
    """The full replayable record of one call."""

    scenario: str
    fixture: str | None = None
    started_at: str = Field(default_factory=_now)
    state_history: list[str] = Field(default_factory=list)
    events: list[TranscriptEvent] = Field(default_factory=list)
    ivr_steps: list[IVRStep] = Field(default_factory=list)
    turns: list[Turn] = Field(default_factory=list)
    transfer_count: int = 0

    def add_event(self, kind: str, detail: str) -> None:
        self.events.append(TranscriptEvent(kind=kind, detail=detail))  # type: ignore[arg-type]

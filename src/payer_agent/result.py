"""Tagged-union CallResult. The agent returns one of these and nothing else.

`OK` is only returned when every required intent has a parseable value at or
above the confidence threshold, no contradictions, and the call ended cleanly.
Anything else is `BLOCKED(reason, ...)` - never a guessed answer.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .transcript import Transcript

BlockedReason = Literal[
    "payer_unreachable",
    "call_dropped_mid_interview",
    "contradictory_answers",
    "low_confidence_off_script",
    "transfer_loop",
    "missing_required_field",
]


class OK(BaseModel):
    model_config = ConfigDict(frozen=True)
    status: Literal["OK"] = "OK"
    scenario: str
    fields: dict[str, Any]
    confidence: float = Field(ge=0.0, le=1.0)
    transcript: Transcript


class BLOCKED(BaseModel):
    model_config = ConfigDict(frozen=True)
    status: Literal["BLOCKED"] = "BLOCKED"
    scenario: str
    reason: BlockedReason
    detail: str
    partial_fields: dict[str, Any]
    transcript: Transcript


CallResult = OK | BLOCKED

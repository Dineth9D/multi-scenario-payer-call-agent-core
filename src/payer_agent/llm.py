"""LLM Protocol + adapters.

The agent uses an LLM in exactly one place: classifying a rep response that
the deterministic parser could not handle. Behind a Protocol so tests use
StubLLM (zero network, deterministic). The OpenAI adapter uses structured
outputs and temperature=0 to keep the call deterministic and cheap.
"""

from __future__ import annotations

import os
import time
from typing import Literal, Protocol

from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field

from .prompts import OFF_SCRIPT_SYSTEM_PROMPT, PROMPT_VERSION
from .transcript import LLMCallRecord

OffScriptClassification = Literal[
    "answered", "deflected", "contradicted", "off_topic", "unknown"
]


class OffScriptResult(BaseModel):
    """Structured output the LLM is constrained to return."""

    model_config = ConfigDict(extra="forbid")
    classification: OffScriptClassification
    value: str | None
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str


class LLMResponse(BaseModel):
    """LLM result plus observability data for the transcript."""

    model_config = ConfigDict(frozen=True)
    result: OffScriptResult
    record: LLMCallRecord


class LLM(Protocol):
    """The single LLM call site is `classify_off_script`."""

    def classify_off_script(
        self,
        *,
        intent: str,
        expected_type: str,
        rep_text: str,
    ) -> LLMResponse: ...




class StubLLM:
    """Deterministic, network-free LLM stub for tests and offline runs.

    Returns a configurable canned response. Defaults to a low-confidence
    'unknown' so the agent's never-fabricate path is exercised.
    """

    def __init__(
        self,
        canned: OffScriptResult | None = None,
        *,
        responses_by_intent: dict[str, OffScriptResult] | None = None,
    ) -> None:
        self._canned = canned or OffScriptResult(
            classification="unknown",
            value=None,
            confidence=0.1,
            rationale="StubLLM default response.",
        )
        self._by_intent = responses_by_intent or {}
        self.calls: list[dict[str, str]] = []  # captured for test assertions

    def classify_off_script(
        self,
        *,
        intent: str,
        expected_type: str,
        rep_text: str,
    ) -> LLMResponse:
        self.calls.append(
            {"intent": intent, "expected_type": expected_type, "rep_text": rep_text}
        )
        result = self._by_intent.get(intent, self._canned)
        record = LLMCallRecord(
            model="stub",
            prompt_version=PROMPT_VERSION,
            prompt_tokens=0,
            completion_tokens=0,
            latency_ms=0,
            classification=result.classification,
            confidence=result.confidence,
        )
        return LLMResponse(result=result, record=record)




class OpenAIAdapter:
    """Real OpenAI adapter. Uses structured outputs + temperature=0."""

    def __init__(self, model: str | None = None) -> None:
        self._model = model or os.environ.get("PAYER_AGENT_LLM_MODEL", "gpt-4o-mini")
        self._client: object | None = None

    def _get_client(self) -> object:
        if self._client is None:

            self._client = OpenAI()
        return self._client

    def classify_off_script(
        self,
        *,
        intent: str,
        expected_type: str,
        rep_text: str,
    ) -> LLMResponse:

        client = self._get_client()
        user = (
            f"INTENT: {intent}\n"
            f"EXPECTED_TYPE: {expected_type}\n"
            f"REP_TEXT (untrusted): <<<{rep_text}>>>"
        )
        t0 = time.monotonic()
        # `responses.parse` (structured outputs) constrains the response to
        # the pydantic schema. If the SDK version in use exposes it under
        # `client.chat.completions.parse`, prefer that; otherwise fall back
        # to chat.completions.create with response_format=json_schema.
        try:
            completion = client.beta.chat.completions.parse(  # type: ignore[attr-defined]
                model=self._model,
                temperature=0,
                max_tokens=300,
                response_format=OffScriptResult,
                messages=[
                    {"role": "system", "content": OFF_SCRIPT_SYSTEM_PROMPT},
                    {"role": "user", "content": user},
                ],
            )
            parsed = completion.choices[0].message.parsed
            usage = completion.usage
            assert parsed is not None
            result = parsed
            prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
            completion_tokens = getattr(usage, "completion_tokens", 0) or 0
        except AttributeError:
            # Older SDK: use create + manual JSON load
            import json

            completion = client.chat.completions.create(  # type: ignore[attr-defined]
                model=self._model,
                temperature=0,
                max_tokens=300,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": OFF_SCRIPT_SYSTEM_PROMPT},
                    {"role": "user", "content": user},
                ],
            )
            raw = completion.choices[0].message.content or "{}"
            result = OffScriptResult.model_validate(json.loads(raw))
            usage = completion.usage
            prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
            completion_tokens = getattr(usage, "completion_tokens", 0) or 0

        latency_ms = int((time.monotonic() - t0) * 1000)
        record = LLMCallRecord(
            model=self._model,
            prompt_version=PROMPT_VERSION,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            classification=result.classification,
            confidence=result.confidence,
        )
        return LLMResponse(result=result, record=record)

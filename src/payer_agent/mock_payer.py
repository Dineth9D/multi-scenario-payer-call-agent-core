"""MockPayer Protocol + a fixture-driven implementation.

The Protocol matches the brief's interface exactly:
    ivr_prompt() -> str
    send_dtmf(digit: str) -> None
    ask(question: str) -> str
    call_state() -> Literal['connected', 'on_hold', 'dropped', 'unreachable']

The implementation reads its behavior from a YAML fixture, including
injection knobs to produce realistic failure paths.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Protocol

import yaml
from pydantic import BaseModel, ConfigDict, Field

CallStateValue = Literal["connected", "on_hold", "dropped", "unreachable"]


class MockPayer(Protocol):
    def ivr_prompt(self) -> str: ...
    def send_dtmf(self, digit: str) -> None: ...
    def ask(self, question: str) -> str: ...
    def call_state(self) -> CallStateValue: ...




class ContradictInject(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    intent: str
    second_answer: str


class InjectSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    drop_after_question: int | None = None  # 1-indexed
    contradict: ContradictInject | None = None
    transfer_on: str | None = None  # intent name; one-shot
    off_script_on: str | None = None  # intent name; returns messy text
    unreachable: bool = False


class Fixture(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    name: str
    scenario_hint: str
    ivr: dict[str, str] = Field(default_factory=dict)
    rep_answers: dict[str, str]
    off_script_answers: dict[str, str] = Field(default_factory=dict)
    inject: InjectSpec = Field(default_factory=InjectSpec)


def load_fixture(path: str | Path) -> Fixture:
    text = Path(path).read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    return Fixture.model_validate(data)


def find_fixture(name: str, fixtures_dir: str | Path = "fixtures") -> Fixture:
    candidate = Path(fixtures_dir) / f"{name}.yaml"
    if not candidate.exists():
        raise FileNotFoundError(f"fixture not found: {candidate}")
    return load_fixture(candidate)




class FixturePayer:
    """A MockPayer implementation driven entirely by a Fixture.

    Tracks IVR position, transfer state, drop position, and intent-resolution
    via simple keyword matching against the scenario's question text.
    """

    def __init__(self, fixture: Fixture, intent_keywords: dict[str, list[str]]) -> None:
        """`intent_keywords` lets the fixture map asked questions back to intents
        without depending on the scenario module - scenarios pass in their own
        per-intent keyword hints when constructing the payer.
        """
        self._fixture = fixture
        self._intent_keywords = intent_keywords
        self._ivr_pos = "root"
        self._questions_asked = 0
        self._dropped = False
        self._transferred_for: set[str] = set()
        self._answered_for: set[str] = set()
        # If `unreachable` is set, every call_state() returns 'unreachable'.
        self._unreachable = fixture.inject.unreachable
        # Record of arguments .ask() was called with - used by redaction tests.
        self.ask_log: list[str] = []


    def ivr_prompt(self) -> str:
        if self._unreachable:
            return ""
        return self._fixture.ivr.get(self._ivr_pos, "")

    def send_dtmf(self, digit: str) -> None:
        if self._unreachable:
            return
        # Walk: any digit advances pointer to that digit key if it exists.
        if digit in self._fixture.ivr:
            self._ivr_pos = digit

    def ask(self, question: str) -> str:
        self.ask_log.append(question)
        if self._unreachable:
            return ""
        if self._dropped:
            return ""
        self._questions_asked += 1
        intent = self._resolve_intent(question)
        inj = self._fixture.inject

        # Drop AFTER returning the Nth answer? We drop *before* answering the
        # (N+1)th call instead, so the agent sees the rep go silent / dropped
        # state mid-interview.
        if inj.drop_after_question is not None and self._questions_asked > inj.drop_after_question:
            self._dropped = True
            return ""

        # Transfer: one-shot. First ask of the configured intent returns a
        # transfer message; subsequent asks for the same intent return the
        # real answer.
        if (
            intent is not None
            and inj.transfer_on == intent
            and intent not in self._transferred_for
        ):
            self._transferred_for.add(intent)
            return "Let me transfer you to the right department. Please hold."

        if intent is None:
            return "I'm not sure what you mean - could you rephrase?"

        # Off-script: return the messy variant if configured.
        if inj.off_script_on == intent and intent not in self._answered_for:
            self._answered_for.add(intent)
            return self._fixture.off_script_answers.get(
                intent, self._fixture.rep_answers.get(intent, "")
            )

        # Contradiction: return both values combined into one response.
        if inj.contradict and inj.contradict.intent == intent and intent not in self._answered_for:
            self._answered_for.add(intent)
            primary = self._fixture.rep_answers.get(intent, "")
            return f"{primary} {inj.contradict.second_answer}"

        self._answered_for.add(intent)
        return self._fixture.rep_answers.get(intent, "")

    def call_state(self) -> CallStateValue:
        if self._unreachable:
            return "unreachable"
        if self._dropped:
            return "dropped"
        return "connected"


    def _resolve_intent(self, question: str) -> str | None:
        """Longest-keyword-wins: avoids false positives when intents share a word."""
        q = question.lower()
        best_len = -1
        best_intent: str | None = None
        for intent, keywords in self._intent_keywords.items():
            for kw in keywords:
                k = kw.lower()
                if k in q and len(k) > best_len:
                    best_len = len(k)
                    best_intent = intent
        return best_intent

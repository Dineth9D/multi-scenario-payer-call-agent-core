"""Declarative scenario contract. A scenario is data, not code.

A fourth scenario is added by dropping one YAML file in `scenarios/` - no
changes anywhere in `src/`. Tests enforce this invariant.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

ParserName = Literal[
    "yes_no",
    "dollar_amount",
    "integer_or_none",
    "reason_code",
    "free_text",
]


class QuestionSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    intent: str
    question: str
    parser: ParserName
    required: bool = True
    output_field: str  # name in the final OK.fields dict
    match_keywords: list[str] = Field(default_factory=list)
    # Keywords the FixturePayer uses to map an asked question back to this intent.
    # Kept inside the scenario so the YAML remains the single source of truth.


class Scenario(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    name: str
    description: str
    ivr_path: list[str] = Field(default_factory=list)
    required_intents: list[QuestionSpec]
    max_transfers: int = 1
    confidence_threshold: float = Field(default=0.6, ge=0.0, le=1.0)


def load_scenario(path: str | Path) -> Scenario:
    text = Path(path).read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    return Scenario.model_validate(data)


def find_scenario(name: str, scenarios_dir: str | Path = "scenarios") -> Scenario:
    """Look up a scenario by name in the scenarios directory."""
    candidate = Path(scenarios_dir) / f"{name}.yaml"
    if not candidate.exists():
        raise FileNotFoundError(f"scenario not found: {candidate}")
    return load_scenario(candidate)


def intent_keywords(scenario: Scenario) -> dict[str, list[str]]:
    """Build the keyword map the FixturePayer uses to resolve a question to an intent."""
    return {q.intent: list(q.match_keywords) for q in scenario.required_intents}

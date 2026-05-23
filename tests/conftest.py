"""Shared test wiring: build a CallAgent from on-disk scenario + fixture YAMLs."""

from __future__ import annotations

from pathlib import Path

import pytest

from payer_agent.core import CallAgent
from payer_agent.llm import LLM, OffScriptResult, StubLLM
from payer_agent.mock_payer import FixturePayer, find_fixture
from payer_agent.redaction import PatientContext
from payer_agent.scenario import Scenario, find_scenario, intent_keywords

REPO_ROOT = Path(__file__).resolve().parents[1]
SCENARIOS_DIR = REPO_ROOT / "scenarios"
FIXTURES_DIR = REPO_ROOT / "fixtures"


@pytest.fixture
def patient() -> PatientContext:
    return PatientContext(
        member_id="A1B2C3D4E5",
        first_name="Pat",
        last_name="Tester",
        dob="1980-01-01",
    )


def load_scenario_by_name(name: str) -> Scenario:
    return find_scenario(name, scenarios_dir=SCENARIOS_DIR)


def load_fixture_by_name(name: str) -> object:
    return find_fixture(name, fixtures_dir=FIXTURES_DIR)


def build_payer(scenario: Scenario, fixture_name: str) -> FixturePayer:
    fixture = find_fixture(fixture_name, fixtures_dir=FIXTURES_DIR)
    return FixturePayer(fixture=fixture, intent_keywords=intent_keywords(scenario))


def build_agent(
    *,
    scenario_name: str,
    fixture_name: str,
    patient: PatientContext,
    llm: LLM | None = None,
) -> CallAgent:
    scenario = load_scenario_by_name(scenario_name)
    payer = build_payer(scenario, fixture_name)
    return CallAgent(
        scenario=scenario,
        payer=payer,
        llm=llm or StubLLM(),
        patient=patient,
        fixture_name=fixture_name,
    )


@pytest.fixture
def stub_llm_unknown() -> StubLLM:
    """Default StubLLM: low-confidence 'unknown' - exercises never-fabricate path."""
    return StubLLM()


@pytest.fixture
def stub_llm_answered_copay_20() -> StubLLM:
    """StubLLM that confidently extracts $20 for the `copay` intent."""
    return StubLLM(
        responses_by_intent={
            "copay": OffScriptResult(
                classification="answered",
                value="20.00",
                confidence=0.85,
                rationale="Rep ultimately stated twenty dollars.",
            ),
        }
    )

"""Happy paths for each of the three primary scenarios.

These also double as golden-transcript anchors - the parsed fields are
compared against tests/golden/*.expected.json.
"""

from __future__ import annotations

import json
from pathlib import Path

from payer_agent.result import OK

from .conftest import build_agent

GOLDEN_DIR = Path(__file__).parent / "golden"


def _assert_matches_golden(name: str, ok: OK) -> None:
    expected = json.loads((GOLDEN_DIR / f"{name}.expected.json").read_text())
    assert ok.status == "OK"
    assert ok.scenario == expected["scenario"]
    assert ok.fields == expected["fields"]
    assert ok.confidence >= expected["min_confidence"]


def test_benefits_clean(patient):  # type: ignore[no-untyped-def]
    agent = build_agent(
        scenario_name="benefits_verification",
        fixture_name="benefits_clean",
        patient=patient,
    )
    result = agent.run()
    assert isinstance(result, OK)
    _assert_matches_golden("benefits_clean", result)


def test_denial_clean(patient):  # type: ignore[no-untyped-def]
    """Use the denial_dropped fixture's rep_answers without the drop injection
    by pointing at a clean fixture variant. We synthesize cleanliness by
    constructing one in-place."""
    from payer_agent.core import CallAgent
    from payer_agent.llm import StubLLM
    from payer_agent.mock_payer import FixturePayer, Fixture, InjectSpec
    from payer_agent.scenario import intent_keywords

    scenario = __import__(
        "payer_agent.scenario", fromlist=["find_scenario"]
    ).find_scenario("denial_followup", scenarios_dir="scenarios")
    fixture = Fixture(
        name="denial_clean_inline",
        scenario_hint="denial_followup",
        ivr={"root": "Press 1 ...", "2": "Hold for claims..."},
        rep_answers={
            "denial_reason_code": "The denial code is CO-45.",
            "claim_appealable": "Yes, you can appeal.",
            "missing_documents": "We need the operative report.",
        },
        inject=InjectSpec(),
    )
    payer = FixturePayer(fixture=fixture, intent_keywords=intent_keywords(scenario))
    agent = CallAgent(
        scenario=scenario,
        payer=payer,
        llm=StubLLM(),
        patient=patient,
        fixture_name="denial_clean_inline",
    )
    result = agent.run()
    assert isinstance(result, OK)
    assert result.fields["denial_reason_code"] == "CO-45"
    assert result.fields["appealable"] is True
    assert result.fields["missing_documents"] == "We need the operative report."


def test_prior_auth_clean(patient):  # type: ignore[no-untyped-def]
    """Same approach for prior_auth: build a clean in-memory fixture."""
    from payer_agent.core import CallAgent
    from payer_agent.llm import StubLLM
    from payer_agent.mock_payer import FixturePayer, Fixture, InjectSpec
    from payer_agent.scenario import find_scenario, intent_keywords

    scenario = find_scenario("prior_auth_followup", scenarios_dir="scenarios")
    fixture = Fixture(
        name="prior_auth_clean_inline",
        scenario_hint="prior_auth_followup",
        ivr={"root": "Press 1 ...", "3": "Hold for auth..."},
        rep_answers={
            "auth_status": "Status is pending review.",
            "auth_approved": "Not yet, it's still pending.",
            "missing_items": "We're waiting on the clinical notes.",
        },
        inject=InjectSpec(),
    )
    payer = FixturePayer(fixture=fixture, intent_keywords=intent_keywords(scenario))
    agent = CallAgent(
        scenario=scenario,
        payer=payer,
        llm=StubLLM(),
        patient=patient,
        fixture_name="prior_auth_clean_inline",
    )
    result = agent.run()
    assert isinstance(result, OK)
    assert result.fields["auth_status"] == "Status is pending review."
    assert result.fields["approved"] is False
    assert result.fields["missing_items"] == "We're waiting on the clinical notes."

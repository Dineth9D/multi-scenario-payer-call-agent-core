"""A one-shot transfer is recovered. A transfer loop yields BLOCKED."""

from __future__ import annotations

from payer_agent.result import BLOCKED, OK

from .conftest import build_agent


def test_one_shot_transfer_recovers(patient):  # type: ignore[no-untyped-def]
    agent = build_agent(
        scenario_name="prior_auth_followup",
        fixture_name="auth_transfer",
        patient=patient,
    )
    result = agent.run()
    assert isinstance(result, OK)
    assert result.transcript.transfer_count == 1
    assert result.fields["auth_status"] == "Status is pending review."


def test_transfer_loop_blocks(patient):  # type: ignore[no-untyped-def]
    """If max_transfers=0, even a single transfer must produce BLOCKED."""
    from payer_agent.core import CallAgent
    from payer_agent.llm import StubLLM
    from payer_agent.mock_payer import FixturePayer, find_fixture
    from payer_agent.scenario import find_scenario, intent_keywords

    scenario = find_scenario("prior_auth_followup", scenarios_dir="scenarios")
    fixture = find_fixture("auth_transfer", fixtures_dir="fixtures")
    payer = FixturePayer(fixture=fixture, intent_keywords=intent_keywords(scenario))
    agent = CallAgent(
        scenario=scenario,
        payer=payer,
        llm=StubLLM(),
        patient=patient,
        fixture_name="auth_transfer",
        max_transfers=0,
    )
    result = agent.run()
    assert isinstance(result, BLOCKED)
    assert result.reason == "transfer_loop"

"""An unreachable payer yields BLOCKED(payer_unreachable) before any IVR work."""

from __future__ import annotations

from payer_agent.result import BLOCKED

from .conftest import build_agent


def test_unreachable(patient):  # type: ignore[no-untyped-def]
    agent = build_agent(
        scenario_name="benefits_verification",
        fixture_name="unreachable",
        patient=patient,
    )
    result = agent.run()
    assert isinstance(result, BLOCKED)
    assert result.reason == "payer_unreachable"
    # No turns should have been recorded - we never reached the interview.
    assert result.transcript.turns == []

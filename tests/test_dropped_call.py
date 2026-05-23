"""A mid-call drop yields BLOCKED(call_dropped_mid_interview)."""

from __future__ import annotations

from payer_agent.result import BLOCKED

from .conftest import build_agent


def test_dropped_mid_interview(patient):  # type: ignore[no-untyped-def]
    agent = build_agent(
        scenario_name="denial_followup",
        fixture_name="denial_dropped",
        patient=patient,
    )
    result = agent.run()
    assert isinstance(result, BLOCKED)
    assert result.reason == "call_dropped_mid_interview"
    # First intent did succeed before the drop - that partial value should be
    # captured for the human follow-up.
    assert result.partial_fields.get("denial_reason_code") == "CO-45"
    # Transcript records the dropped state.
    assert "blocked" in result.transcript.state_history

"""A self-contradictory rep answer yields BLOCKED(contradictory_answers)."""

from __future__ import annotations

from payer_agent.result import BLOCKED

from .conftest import build_agent


def test_intra_turn_contradiction(patient):  # type: ignore[no-untyped-def]
    agent = build_agent(
        scenario_name="benefits_verification",
        fixture_name="benefits_contradict",
        patient=patient,
    )
    result = agent.run()
    assert isinstance(result, BLOCKED)
    assert result.reason == "contradictory_answers"
    # The conflicting values must appear in the detail message for the human follow-up.
    assert "copay" in result.detail

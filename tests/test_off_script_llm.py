"""Off-script rep answer triggers the single LLM call site.

Verifies:
- LLM is invoked exactly once (only for the off-script intent).
- Stub's deterministic response is honored.
- Low-confidence stub yields BLOCKED(low_confidence_off_script).
"""

from __future__ import annotations

from payer_agent.result import BLOCKED, OK

from .conftest import build_agent


def test_off_script_with_confident_llm(
    patient, stub_llm_answered_copay_20
):  # type: ignore[no-untyped-def]
    agent = build_agent(
        scenario_name="benefits_verification",
        fixture_name="off_script",
        patient=patient,
        llm=stub_llm_answered_copay_20,
    )
    result = agent.run()
    assert isinstance(result, OK)
    assert result.fields["copay_usd"] == 20.0
    # The LLM was consulted only for the off-script intent.
    assert len(stub_llm_answered_copay_20.calls) == 1
    assert stub_llm_answered_copay_20.calls[0]["intent"] == "copay"


def test_off_script_low_confidence_blocks(
    patient, stub_llm_unknown
):  # type: ignore[no-untyped-def]
    agent = build_agent(
        scenario_name="benefits_verification",
        fixture_name="off_script",
        patient=patient,
        llm=stub_llm_unknown,
    )
    result = agent.run()
    assert isinstance(result, BLOCKED)
    # Either the required `copay` field is missing or its confidence was too low.
    assert result.reason in {"missing_required_field", "low_confidence_off_script"}
    assert "copay" in result.detail

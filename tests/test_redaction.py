"""Sensitive-data boundary: raw member_id must never cross MockPayer.ask or the LLM."""

from __future__ import annotations

import json

from payer_agent.redaction import PatientContext, render

from .conftest import build_agent


def test_render_substitutes_token():
    ctx = PatientContext(member_id="A1B2C3D4E5", first_name="P", last_name="T", dob="1980-01-01")
    out = render("Member {member_token} please", ctx)
    assert ctx.member_id not in out
    assert ctx.member_token in out


def test_render_rejects_raw_member_id_placeholder():
    ctx = PatientContext(member_id="A1B2C3D4E5", first_name="P", last_name="T", dob="1980-01-01")
    import pytest

    with pytest.raises(ValueError):
        render("Member {member_id}", ctx)


def test_raw_member_id_never_crosses_payer(patient):  # type: ignore[no-untyped-def]
    agent = build_agent(
        scenario_name="benefits_verification",
        fixture_name="benefits_clean",
        patient=patient,
    )
    agent.run()
    payer = agent._payer  # type: ignore[attr-defined]  # access for the test only
    assert payer.ask_log, "expected the payer to have been asked questions"
    for asked in payer.ask_log:
        assert patient.member_id not in asked, "raw member_id leaked into MockPayer.ask"


def test_raw_member_id_never_lands_in_transcript_json(patient):  # type: ignore[no-untyped-def]
    agent = build_agent(
        scenario_name="benefits_verification",
        fixture_name="benefits_clean",
        patient=patient,
    )
    result = agent.run()
    blob = json.dumps(result.transcript.model_dump(mode="json"))
    assert patient.member_id not in blob

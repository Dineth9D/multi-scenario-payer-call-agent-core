"""Adding a fourth scenario must be a one-file change.

This test asserts the invariant by running the COB scenario end-to-end purely
from its YAML config + fixture - with zero scenario-specific code anywhere in
src/. If you find yourself editing src/ to make a new scenario work, the
contract in scenario.py needs a new declarative field instead.
"""

from __future__ import annotations

from payer_agent.result import OK

from .conftest import build_agent


def test_fourth_scenario_works_from_yaml_only(patient):  # type: ignore[no-untyped-def]
    agent = build_agent(
        scenario_name="cob_check",
        fixture_name="cob_clean",
        patient=patient,
    )
    result = agent.run()
    assert isinstance(result, OK)
    assert result.scenario == "cob_check"
    assert result.fields["is_primary"] is True
    assert "no other carrier" in result.fields["other_carrier"].lower()

"""CLI entrypoint: `payer-agent run --scenario X --fixture Y`."""

from __future__ import annotations

import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import typer

from .core import CallAgent
from .llm import LLM, OpenAIAdapter, StubLLM
from .mock_payer import FixturePayer, find_fixture
from .redaction import PatientContext
from .result import OK
from .scenario import find_scenario, intent_keywords

app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.callback()
def _main() -> None:
    """Multi-Scenario Payer Call Agent Core."""


@app.command()
def run(
    scenario: str = typer.Option(..., help="Scenario name (matches scenarios/<name>.yaml)"),
    fixture: str = typer.Option(..., help="Fixture name (matches fixtures/<name>.yaml)"),
    scenarios_dir: Path = typer.Option(Path("scenarios"), help="Directory of scenario YAMLs"),
    fixtures_dir: Path = typer.Option(Path("fixtures"), help="Directory of fixture YAMLs"),
    use_real_llm: bool = typer.Option(
        False, help="Use OpenAI for off-script classification (requires OPENAI_API_KEY)."
    ),
    save_transcript: bool = typer.Option(
        True, help="Write a transcript JSON to runs/<timestamp>.json"
    ),
    member_id: str = typer.Option("A1B2C3D4E5", help="Synthetic patient member ID"),
) -> None:
    """Run one call end-to-end and print the structured CallResult."""
    sc = find_scenario(scenario, scenarios_dir=scenarios_dir)
    fx = find_fixture(fixture, fixtures_dir=fixtures_dir)
    payer = FixturePayer(fixture=fx, intent_keywords=intent_keywords(sc))

    llm: LLM
    if use_real_llm:
        if not os.environ.get("OPENAI_API_KEY"):
            typer.echo("ERROR: --use-real-llm requires OPENAI_API_KEY in env.", err=True)
            raise typer.Exit(2)
        llm = OpenAIAdapter()
    else:
        llm = StubLLM()

    patient = PatientContext(
        member_id=member_id, first_name="Pat", last_name="Tester", dob="1980-01-01"
    )
    agent = CallAgent(
        scenario=sc, payer=payer, llm=llm, patient=patient, fixture_name=fixture
    )
    result = agent.run()

    payload = result.model_dump(mode="json")
    typer.echo(json.dumps(payload, indent=2))

    if save_transcript:
        runs_dir = Path("runs")
        runs_dir.mkdir(exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        path = runs_dir / f"{scenario}__{fixture}__{stamp}.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        typer.echo(f"\nTranscript saved to {path}", err=True)

    sys.exit(0 if isinstance(result, OK) else 1)


if __name__ == "__main__":
    app()

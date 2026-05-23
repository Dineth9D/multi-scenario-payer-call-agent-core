from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .core import CallAgent
from .llm import LLM, OpenAIAdapter, StubLLM
from .mock_payer import FixturePayer, find_fixture
from .redaction import PatientContext
from .scenario import find_scenario, intent_keywords

app = FastAPI(title="Multi-Scenario Payer Call Agent Core")


class RunCallRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scenario: str
    fixture: str
    use_real_llm: bool = False
    member_id: str = Field(default="test_id")
    scenarios_dir: str = "scenarios"
    fixtures_dir: str = "fixtures"


@app.post("/run-call")
def run_call(req: RunCallRequest) -> dict[str, Any]:
    try:
        sc = find_scenario(req.scenario, scenarios_dir=Path(req.scenarios_dir))
        fx = find_fixture(req.fixture, fixtures_dir=Path(req.fixtures_dir))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    payer = FixturePayer(fixture=fx, intent_keywords=intent_keywords(sc)) # mock payer
    llm: LLM
    if req.use_real_llm:
        if not os.environ.get("OPENAI_API_KEY"):
            raise HTTPException(
                status_code=400, detail="OPENAI API KEY required"
            )
        llm = OpenAIAdapter()
    else:
        llm = StubLLM() # mock llm

    patient = PatientContext(
        member_id=req.member_id, first_name="Pat", last_name="Tester", dob="1980-01-01"
    )
    agent = CallAgent(
        scenario=sc, payer=payer, llm=llm, patient=patient, fixture_name=req.fixture
    )
    result = agent.run()
    return result.model_dump(mode="json")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}

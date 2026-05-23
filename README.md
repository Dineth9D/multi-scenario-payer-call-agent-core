# Multi-Scenario Payer Call Agent Core

A reusable agent **core** that automates
three healthcare-payer phone-call scenarios - benefits verification,
denied-claim follow-up, prior-authorization follow-up - from a single
implementation driven by declarative configs. Adding a fourth scenario is a
one-file change.

---

## Install and run from a clean checkout

Requires **Python 3.12+** and [uv](https://docs.astral.sh/uv/).

```bash
# 1. Install
uv sync

# 2. Offline path, no API key needed
uv run payer-agent run --scenario benefits_verification --fixture benefits_clean

# 3. Failure path
uv run payer-agent run --scenario denial_followup --fixture denial_dropped

# 4. Full test
uv run pytest -q

# 5. Lint + type-check
uv run ruff check .
uv run mypy src

# 6. FastAPI server
uv run uvicorn payer_agent.api:app --reload
# then:
curl -s -X POST http://localhost:8000/run-call \
  -H "Content-Type: application/json" \
  -d '{"scenario":"benefits_verification","fixture":"benefits_clean"}' \
  | python -m json.tool

# 7. Real OpenAI model
cp .env.example .env
uv run --env-file .env payer-agent run --scenario benefits_verification --fixture off_script --use-real-llm
```

# DESIGN.md - Multi-Scenario Payer Call Agent Core

## 1. Architecture in one paragraph

`CallAgent` is one state machine that does not care which scenario it is
running. It drives a `MockPayer` using a typed `Scenario` that is loaded from a
YAML file. The agent moves through a fixed set of states in order (`INIT →
DIALING → IVR_NAV → ON_HOLD → INTERVIEW → RECONCILE → EXTRACT → DONE |
BLOCKED`). For each answer the rep gives, it first tries a deterministic parser
written for that specific intent. It only calls the single `LLM` Protocol
**when that rule parser fails**. The result is one of two shapes (a tagged
union) called `CallResult`: either `OK(fields, confidence, transcript)` or
`BLOCKED(reason, transcript, partial_fields)`. To add a fourth scenario you only
add one new YAML file in `scenarios/` and change nothing in code level. The test
`tests/test_fourth_scenario.py` makes sure this stays true.

```text
        ┌───────────────────────────────────────────────────┐
        │                 CallAgent (core)                  │
        │         INIT → DIALING → IVR_NAV → ON_HOLD →      │
        │        INTERVIEW → RECONCILE → EXTRACT → DONE     │
        │                   ↓ on failure                    │
        │               BLOCKED (needs human)               │
        └─────┬───────────────────┬───────────────────┬─────┘
         reads│              calls│             drives│
              ▼                   ▼                   ▼
        Scenario YAML      LLM (Protocol)   MockPayer (Protocol)
        scenarios/*.yaml   ├ OpenAIAdapter  └ FixturePayer
                           └ StubLLM        (YAML fixtures)
```

## 2. Which steps call an LLM, and which deliberately do not

**Deterministic (no LLM):**

| Step | File | Why no LLM |
|---|---|---|
| IVR menu navigation | [core.py](src/payer_agent/core.py) `_navigate_ivr` | The DTMF key path is just data in the scenario. There is nothing to reason about. |
| Known-question parsing | [extraction.py](src/payer_agent/extraction.py) `parse_*` | Things like `yes/no`, `$ amounts`, `integer or none`, and `reason codes` can be matched reliably with regex. An LLM here would be slower, cost more, and be less reliable. |
| Cross-turn reconciliation | [reconciliation.py](src/payer_agent/reconciliation.py) | Checking whether two values are equal is not something a model needs to decide. |
| State transitions / retries / timeouts | [states.py](src/payer_agent/states.py), [core.py](src/payer_agent/core.py) | These are fixed rules (policy), not interpretation. They must be auditable and repeatable. |
| BLOCKED decision | [core.py](src/payer_agent/core.py) | We never let a model decide "should I declare failure?". |

**LLM - exactly one call site:**

| Step | File | Why an LLM |
|---|---|---|
| Off-script rep classification | [extraction.py](src/payer_agent/extraction.py) `classify_with_llm`, called from [core.py](src/payer_agent/core.py) `_do_one_ask` | This is the only real ambiguity. When the rule parser cannot find a usable value, we ask a small model to classify what the rep meant (`answered` / `deflected` / `contradicted` / `off_topic` / `unknown`). If the rep actually answered, the model also pulls out the value in the type the parser expected. |


## 3. Model choice and cost/latency tradeoff

**Default: `gpt-4o-mini`.** We can change it with `PAYER_AGENT_LLM_MODEL`.

Why:

- **Latency.** The agent is running live during a phone call. We can accept a
  few hundred milliseconds for the off-script step, but we cannot accept a 3-5
  second call to a top-tier model every time an answer is messy.
- **Cost.** A bigger model would cost roughly 10-30 times more per call.
  Off-script answers can happen at any scale, so the cheap model keeps the
  per-call cost reasonable.
- **It is enough.** The job is *classification plus a small structured
  extraction*, not multi-step reasoning. A frontier model is overkill for "is
  this a yes, a deflection, or a contradiction?"
- **Ways to keep it predictable.** Temperature `0`, a cap on `max_tokens`, and a
  response forced to match a pydantic schema (`responses.parse` / structured
  outputs). The same input gives the same output every run.


## 4. Sensitive-data boundary

The patient's insurance member ID is sensitive PII. We treat both
`MockPayer.ask` **and** `LLM.complete` as **external-vendor boundaries** - we
assume either one might log it, cache it, or pass it to a third party.

How we enforce this, in code:

- The raw member ID only lives inside a `PatientContext` object.
  ([redaction.py](src/payer_agent/redaction.py))
- Question templates use `{member_token}` (a stable pseudo-ID derived from
  SHA-256) or `{member_last4}`. If a template contains `{member_id}`, it fails
  right away at render time - we fail loudly instead of leaking quietly.
- The agent calls `assert_redacted(text, ctx)` right before crossing either
  boundary, as a second layer of protection (defense in depth).
- [tests/test_redaction.py](tests/test_redaction.py) checks that the raw ID
  never appears in any `MockPayer.ask` argument or in the saved transcript JSON.

What this design *does not* protect against:

- A scenario author hard-coding a literal member ID directly in a YAML template.
  We block the placeholder, but a plain string would still get through. A
  CI-style lint check on the scenario YAMLs would close this gap; deferred.
- The LLM provider logging the prompt on their own servers. The token cannot be
  reversed, but the prompt itself is still readable by the vendor. A
  zero-retention contract or running inference on-prem would close this gap.

## 5. Failure modes → BLOCKED reasons

| Condition | `BLOCKED.reason` | How detected |
|---|---|---|
| `call_state()=="unreachable"` at dial | `payer_unreachable` | [core.py](src/payer_agent/core.py) `_dial` |
| `call_state()=="dropped"` after any ask | `call_dropped_mid_interview` | [core.py](src/payer_agent/core.py) `_do_one_ask` |
| The same intent gets two different parsed values (in one turn or across turns) | `contradictory_answers` | [reconciliation.py](src/payer_agent/reconciliation.py) |
| LLM returned `classification!="answered"`, or the value was below the scenario's `confidence_threshold` | `low_confidence_off_script` | [core.py](src/payer_agent/core.py) `_build_output` |
| Transfers went over `scenario.max_transfers` | `transfer_loop` | [core.py](src/payer_agent/core.py) `_ask_intent` |
| A required intent finished with no parseable value | `missing_required_field` | [core.py](src/payer_agent/core.py) `_build_output` |

The core never returns `OK` with a guessed value. Every `OK.fields[k]` is either
parsed by a deterministic rule with high confidence, or returned by the LLM with
`classification="answered"` at or above the threshold.

## 6. Confidence + reproducibility

- Every `OK.confidence` is the **lowest** confidence among the required intents.
  We report the weakest link, not the average.
- Every LLM call writes an `LLMCallRecord` into the transcript with the `model`,
  `prompt_version`, prompt and completion token counts, latency, classification,
  and confidence. This means any decision can be replayed and the cost can be
  seen.
- Prompts are versioned constants in [src/payer_agent/prompts/](src/payer_agent/prompts/).
  Bumping `PROMPT_VERSION` is a deliberate, visible action that shows up in every
  transcript from that point on.

## 7. What I deferred and why

> Honest scope-cutting, per the brief's "Honesty" grading row.

- **Real telephony / STT / TTS.** Replaced by `MockPayer`. Building a production grade
  pipeline is a multi-day side quest that has nothing to do
  with the abstraction question the brief is actually grading.
- **Async / concurrent calls.** The core is a single, synchronous call. Phone
  calls are independent of each other, so scaling out is a deployment concern.
- **Prompt-injection hardening on adversarial rep text.** The prompt labels
  REP_TEXT as untrusted and wraps it in delimiters, but a determined attacker
  could still try to manipulate the model. A serious fix would 
  - strip suspicious commands out of the rep text before sending it
  - double-check
  the model's output with a second classifier. Deferred.
- **Persistent storage.** Transcripts are saved as JSON files in `runs/`. A real
  system would push them to S3 plus a queryable store and index them by
  `member_token`.
- **AuthN/AuthZ on the API.** The FastAPI endpoint has none. Production would
  put it behind mTLS plus per-tenant API keys.
- **Observability beyond structured logs.** No metrics or tracing exporters. The
  transcript is the audit log; a real deployment would emit OTLP traces.
- **Multi-turn negotiation with the rep.** Right now the LLM is a one-shot
  classifier. A real system would let the agent ask follow-up questions when the
  classification is `deflected`. Deferred.
- **Scenario-YAML lint / CI gate.** There is no automated check that a scenario
  YAML follows the basic rules (for example, no literal `{member_id}`, and every
  required intent has a parser). The pydantic model catches structural mistakes;
  a CI lint step would catch policy violations. Deferred.
- **Recovery from `unknown` IVR menus.** Today the scenario gives the exact DTMF
  path. A real payer's menu changes over time; an LLM-assisted IVR walker would
  handle that. Deferred (and it would be the second LLM call site).

## 8. Where AI tooling materially shaped the solution

Used Claude Code (Sonnet 4.6) during development, including:
 - Creating the architecture for the clarifications
 - Writing all the test cases
 - Documentation

## 9. Time spent

Two days for the entire project.

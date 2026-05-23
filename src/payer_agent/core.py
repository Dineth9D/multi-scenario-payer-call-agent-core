"""CallAgent: the single core. Scenario-agnostic."""

from __future__ import annotations

from typing import Any

from . import errors
from .extraction import ParseResult, classify_with_llm, parse
from .llm import LLM
from .mock_payer import MockPayer
from .reconciliation import Reconciled, reconcile
from .redaction import PatientContext, assert_redacted, render
from .result import BLOCKED, OK, BlockedReason, CallResult
from .scenario import QuestionSpec, Scenario
from .states import CallState, CallStateMachine
from .transcript import IVRStep, Transcript, Turn


class CallAgent:
    """One core, three scenarios."""

    def __init__(
        self,
        *,
        scenario: Scenario,
        payer: MockPayer,
        llm: LLM,
        patient: PatientContext,
        fixture_name: str | None = None,
        max_transfers: int | None = None,
    ) -> None:
        self._scenario = scenario
        self._payer = payer
        self._llm = llm
        self._patient = patient
        self._max_transfers = (
            max_transfers if max_transfers is not None else scenario.max_transfers
        )
        self._sm = CallStateMachine()
        self._transcript = Transcript(scenario=scenario.name, fixture=fixture_name)
        # list of ParseResults from each ask (handles re-asks / transfers).
        self._parses: dict[str, list[ParseResult]] = {
            spec.intent: [] for spec in scenario.required_intents
        }


    
    def run(self) -> CallResult: 
        try:
            self._dial()
            self._navigate_ivr()
            self._wait_for_rep()
            self._conduct_interview()
            return self._finalize()
        except errors.PayerUnreachable as exc:
            return self._blocked("payer_unreachable", str(exc))
        except errors.CallDropped as exc:
            return self._blocked("call_dropped_mid_interview", str(exc))
        except errors.TransferLoop as exc:
            return self._blocked("transfer_loop", str(exc))
        except errors.ContradictionError as exc:
            return self._blocked("contradictory_answers", str(exc))
        except errors.LowConfidenceError as exc:
            return self._blocked("low_confidence_off_script", str(exc))
        except errors.MissingRequiredField as exc:
            return self._blocked("missing_required_field", str(exc))



    def _dial(self) -> None:
        self._sm.transition(CallState.DIALING) # transfter state machine to dialing
        self._record_state()
        if self._payer.call_state() == "unreachable":
            raise errors.PayerUnreachable("payer did not pick up")

    def _navigate_ivr(self) -> None:
        self._sm.transition(CallState.IVR_NAV)
        self._record_state()
        for digit in self._scenario.ivr_path:
            prompt = self._payer.ivr_prompt()
            self._payer.send_dtmf(digit)
            self._transcript.ivr_steps.append(IVRStep(prompt=prompt, digit_sent=digit))

    def _wait_for_rep(self) -> None:
        self._sm.transition(CallState.ON_HOLD)
        self._record_state()
        # here, there is no real hold

    def _conduct_interview(self) -> None:
        self._sm.transition(CallState.INTERVIEW)
        self._record_state()
        for spec in self._scenario.required_intents:
            self._ask_intent(spec)

    def _ask_intent(self, spec: QuestionSpec) -> None:
        transfers_for_this_intent = 0
        while True:
            turn = self._do_one_ask(spec)
            if not turn.transfer_detected:
                self._parses[spec.intent].append(self._parse_result_from_turn(turn))
                return
            transfers_for_this_intent += 1
            self._transcript.transfer_count += 1
            if (
                transfers_for_this_intent > self._max_transfers
                or self._transcript.transfer_count > self._max_transfers
            ):
                raise errors.TransferLoop(self._transcript.transfer_count)
            # Brief detour into ON_HOLD to model the transfer, then resume INTERVIEW.
            self._sm.transition(CallState.ON_HOLD)
            self._record_state()
            self._transcript.add_event("transfer", f"transferred while asking {spec.intent}")
            self._sm.transition(CallState.INTERVIEW)
            self._record_state()

    def _do_one_ask(self, spec: QuestionSpec) -> Turn:
        question = render(spec.question, self._patient)
        assert_redacted(question, self._patient)  # defense in depth
        rep_text = self._payer.ask(question)

        # Did the call drop while we were asking?
        if self._payer.call_state() == "dropped":
            self._transcript.add_event(
                "error", f"call dropped after asking intent={spec.intent!r}"
            )
            raise errors.CallDropped(after_intent=spec.intent)

        transfer_detected = _is_transfer(rep_text)

        # Run the deterministic parser.
        result = parse(spec.intent, spec.parser, rep_text)
        used_llm = False
        llm_record = None
        if not result.parseable and not transfer_detected and not result.multiple_values:
            # Single LLM call site. Rep text is untrusted - the prompt frames it as such.
            # Multi-value (contradiction) cases skip the LLM and go straight to BLOCKED -
            # the LLM cannot disambiguate; we have the data, it's just conflicting.
            assert_redacted(rep_text, self._patient)
            result, response = classify_with_llm(
                self._llm, intent=spec.intent, parser=spec.parser, rep_text=rep_text
            )
            used_llm = True
            llm_record = response.record

        turn = Turn(
            intent=spec.intent,
            question_sent=question,
            rep_text=rep_text,
            parser=spec.parser,
            parser_value=result.value,
            parser_confidence=result.confidence,
            parseable=result.parseable,
            multiple_values=result.multiple_values,
            used_llm=used_llm,
            llm_call=llm_record,
            transfer_detected=transfer_detected,
        )
        self._transcript.turns.append(turn)
        return turn

    @staticmethod
    def _parse_result_from_turn(turn: Turn) -> ParseResult:
        return ParseResult(
            intent=turn.intent,
            parser=turn.parser,  # type: ignore[arg-type]
            raw_text=turn.rep_text,
            value=turn.parser_value,
            confidence=turn.parser_confidence,
            parseable=turn.parseable,
            multiple_values=turn.multiple_values,
        )


    def _finalize(self) -> CallResult:
        self._sm.transition(CallState.RECONCILE)
        self._record_state()
        reconciled = reconcile(self._parses)

        if reconciled.contradictions:
            intent, values = next(iter(reconciled.contradictions.items()))
            raise errors.ContradictionError(intent, values)

        self._sm.transition(CallState.EXTRACT)
        self._record_state()
        fields, overall_conf = self._build_output(reconciled)
        self._sm.transition(CallState.DONE)
        self._record_state()
        return OK(
            scenario=self._scenario.name,
            fields=fields,
            confidence=overall_conf,
            transcript=self._transcript,
        )

    def _build_output(self, reconciled: Reconciled) -> tuple[dict[str, Any], float]:
        fields: dict[str, Any] = {}
        required_confs: list[float] = []
        for spec in self._scenario.required_intents:
            if spec.intent in reconciled.fields:
                value = reconciled.fields[spec.intent]
                conf = reconciled.confidences[spec.intent]
                if spec.required and conf < self._scenario.confidence_threshold:
                    raise errors.LowConfidenceError(spec.intent, conf)
                fields[spec.output_field] = value
                if spec.required:
                    required_confs.append(conf)
            else:
                if spec.required:
                    raise errors.MissingRequiredField(spec.intent)
                fields[spec.output_field] = None
        overall = min(required_confs) if required_confs else 1.0
        return fields, overall



    def _record_state(self) -> None:
        self._transcript.state_history.append(self._sm.state.value)

    def _blocked(self, reason: BlockedReason, detail: str) -> BLOCKED:
        # Force a transition into BLOCKED for the transcript.
        try:
            self._sm.transition(CallState.BLOCKED)
            self._record_state()
        except Exception:
            # Already in a terminal state - that's fine, the transcript already shows it.
            pass
        partial = self._partial_fields()
        return BLOCKED(
            scenario=self._scenario.name,
            reason=reason,
            detail=detail,
            partial_fields=partial,
            transcript=self._transcript,
        )

    def _partial_fields(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for spec in self._scenario.required_intents:
            successful = [p for p in self._parses[spec.intent] if p.parseable]
            if len(successful) == 1:
                out[spec.output_field] = successful[0].value
        return out


_TRANSFER_PHRASES = (
    "let me transfer you",
    "transferring you",
    "i'll get you over to",
    "i'll transfer you",
)


def _is_transfer(text: str) -> bool:
    t = text.lower()
    return any(phrase in t for phrase in _TRANSFER_PHRASES)

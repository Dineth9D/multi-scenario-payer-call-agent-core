"""Inspects all answers to ensure they don't contradict each other."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .extraction import ParseResult


@dataclass(frozen=True, slots=True)
class Reconciled:
    fields: dict[str, Any]                  # final value
    confidences: dict[str, float]           # confidence
    contradictions: dict[str, list[Any]]    # conflicting values


def reconcile(parses_by_intent: dict[str, list[ParseResult]]) -> Reconciled:
    fields: dict[str, Any] = {}
    confidences: dict[str, float] = {}
    contradictions: dict[str, list[Any]] = {}

    for intent, parses in parses_by_intent.items():
        # Cross-turn contradiction: if multiple parseable turns produced
        # different values, that is a contradiction we cannot resolve.
        successful = [p for p in parses if p.parseable]
        if successful:
            distinct = []
            for p in successful:
                if p.value not in distinct:
                    distinct.append(p.value)
            if len(distinct) > 1:
                contradictions[intent] = distinct
                continue
            best = max(successful, key=lambda p: p.confidence)
            fields[intent] = best.value
            confidences[intent] = best.confidence
            continue

        # No successful turn. If a parser reported multi-value within a single
        # turn (e.g. "$20... actually $40"), that is also a contradiction.
        intra_turn = next((p for p in parses if p.multiple_values), None)
        if intra_turn is not None:
            contradictions[intent] = list(intra_turn.value or [])
            continue

        # Otherwise: unresolved. The caller decides if this is BLOCKED based
        # on whether the intent is required.

    return Reconciled(fields=fields, confidences=confidences, contradictions=contradictions)

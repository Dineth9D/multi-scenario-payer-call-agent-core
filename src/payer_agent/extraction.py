"""Rule-driven parsers + LLM fallback.

The single LLM call site in this codebase is at the bottom of this module:
`classify_with_llm`. Every other parser here is pure-Python regex/keyword
matching - no model in the loop.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .llm import LLM, LLMResponse, OffScriptResult
from .scenario import ParserName


@dataclass(frozen=True, slots=True)
class ParseResult:
    intent: str
    parser: ParserName
    raw_text: str
    value: Any
    confidence: float  # 0..1
    parseable: bool
    multiple_values: bool = False  # True when the parser found >1 distinct value



_WORD_NUMBERS: dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90, "hundred": 100,
}


def _word_to_number(text: str) -> int | None:
    """Parse small English number phrases like 'twenty', 'twenty five', 'thirty-five'."""
    t = text.lower().replace("-", " ").strip()
    parts = [p for p in t.split() if p in _WORD_NUMBERS]
    if not parts:
        return None
    total = 0
    for p in parts:
        total += _WORD_NUMBERS[p]
    return total




_POS_TOKENS = (
    "yes", "yeah", "yep", "yup", "confirmed", "active", "correct",
    "does need", "is required", "required", "approved",
)
_NEG_TOKENS = (
    "no", "nope", "not active", "isn't active", "doesn't", "does not",
    "not required", "no prior auth", "no limit",
    "not yet", "still pending", "pending", "not approved", "denied",
)


def parse_yes_no(intent: str, text: str) -> ParseResult:
    t = text.lower()
    pos = any(tok in t for tok in _POS_TOKENS)
    neg = any(tok in t for tok in _NEG_TOKENS)
    if pos and not neg:
        return ParseResult(intent, "yes_no", text, True, 0.95, True)
    if neg and not pos:
        return ParseResult(intent, "yes_no", text, False, 0.95, True)
    if pos and neg:
        return ParseResult(
            intent, "yes_no", text, None, 0.0, parseable=False, multiple_values=True
        )
    return ParseResult(intent, "yes_no", text, None, 0.0, parseable=False)


_DOLLAR_DIGIT_RE = re.compile(r"\$\s*(\d+(?:\.\d{1,2})?)")
_DOLLAR_TRAILING_RE = re.compile(r"(\d+(?:\.\d{1,2})?)\s*(?:dollars?|bucks?|usd)")


def parse_dollar_amount(intent: str, text: str) -> ParseResult:
    found: list[float] = []
    for m in _DOLLAR_DIGIT_RE.finditer(text):
        found.append(float(m.group(1)))
    for m in _DOLLAR_TRAILING_RE.finditer(text):
        found.append(float(m.group(1)))
    # word-number followed by "dollars"
    word_match = re.search(
        r"((?:[a-zA-Z]+[\s-])+?)\s*dollars?", text, flags=re.IGNORECASE
    )
    if word_match:
        n = _word_to_number(word_match.group(1))
        if n is not None:
            found.append(float(n))

    distinct = sorted(set(found))
    if len(distinct) == 1:
        return ParseResult(intent, "dollar_amount", text, distinct[0], 0.95, True)
    if len(distinct) > 1:
        return ParseResult(
            intent, "dollar_amount", text, distinct, 0.0,
            parseable=False, multiple_values=True,
        )
    return ParseResult(intent, "dollar_amount", text, None, 0.0, parseable=False)


_NO_LIMIT_TOKENS = (
    "no limit", "no visit limit", "unlimited", "none",
)
# Catches "I'm not seeing a (visit) limit", "don't see a limit", etc.
_NO_LIMIT_RE = re.compile(
    r"\b(?:no|not\s+seeing|don'?t\s+see|isn'?t\s+a|there\s+is\s+no)\b.{0,30}\blimit\b",
    flags=re.IGNORECASE,
)


def parse_integer_or_none(intent: str, text: str) -> ParseResult:
    t = text.lower()
    if any(tok in t for tok in _NO_LIMIT_TOKENS) or _NO_LIMIT_RE.search(text):
        return ParseResult(intent, "integer_or_none", text, None, 0.9, True)
    digits = re.findall(r"\b(\d+)\b", text)
    if len(digits) == 1:
        return ParseResult(intent, "integer_or_none", text, int(digits[0]), 0.95, True)
    if len(digits) > 1:
        distinct = sorted({int(d) for d in digits})
        if len(distinct) == 1:
            return ParseResult(intent, "integer_or_none", text, distinct[0], 0.9, True)
        return ParseResult(
            intent, "integer_or_none", text, distinct, 0.0,
            parseable=False, multiple_values=True,
        )
    return ParseResult(intent, "integer_or_none", text, None, 0.0, parseable=False)


_REASON_CODE_RE = re.compile(r"\b([A-Z]{1,3}-?\d{1,4})\b")


def parse_reason_code(intent: str, text: str) -> ParseResult:
    matches = _REASON_CODE_RE.findall(text)
    if len(set(matches)) == 1:
        return ParseResult(intent, "reason_code", text, matches[0], 0.9, True)
    if len(set(matches)) > 1:
        return ParseResult(
            intent, "reason_code", text, sorted(set(matches)), 0.0,
            parseable=False, multiple_values=True,
        )
    return ParseResult(intent, "reason_code", text, None, 0.0, parseable=False)


def parse_free_text(intent: str, text: str) -> ParseResult:
    clean = text.strip()
    if clean:
        return ParseResult(intent, "free_text", text, clean, 0.7, True)
    return ParseResult(intent, "free_text", text, None, 0.0, parseable=False)


_PARSERS = {
    "yes_no": parse_yes_no,
    "dollar_amount": parse_dollar_amount,
    "integer_or_none": parse_integer_or_none,
    "reason_code": parse_reason_code,
    "free_text": parse_free_text,
}


def parse(intent: str, parser: ParserName, text: str) -> ParseResult:
    return _PARSERS[parser](intent, text)




def _coerce_llm_value(parser: ParserName, raw: str | None) -> tuple[Any, bool]:
    """Coerce the LLM's string value into the parser's typed value.

    Returns (value, parseable).
    """
    if raw is None:
        return None, False
    if parser == "yes_no":
        v = raw.strip().lower()
        if v in {"true", "yes"}:
            return True, True
        if v in {"false", "no"}:
            return False, True
        return None, False
    if parser == "dollar_amount":
        try:
            return float(raw), True
        except ValueError:
            return None, False
    if parser == "integer_or_none":
        if raw.strip().lower() in {"no_limit", "none", "null"}:
            return None, True
        try:
            return int(raw), True
        except ValueError:
            return None, False
    if parser == "reason_code":
        return raw.strip(), True
    return raw, True


def classify_with_llm(
    llm: LLM,
    *,
    intent: str,
    parser: ParserName,
    rep_text: str,
) -> tuple[ParseResult, LLMResponse]:
    """The single LLM call site in this codebase.

    Called only when the rule-driven parser returned parseable=False.
    """
    response = llm.classify_off_script(
        intent=intent, expected_type=parser, rep_text=rep_text
    )
    result: OffScriptResult = response.result

    if result.classification != "answered":
        return (
            ParseResult(
                intent=intent,
                parser=parser,
                raw_text=rep_text,
                value=None,
                confidence=result.confidence,
                parseable=False,
                multiple_values=result.classification == "contradicted",
            ),
            response,
        )

    value, parseable = _coerce_llm_value(parser, result.value)
    return (
        ParseResult(
            intent=intent,
            parser=parser,
            raw_text=rep_text,
            value=value,
            confidence=result.confidence if parseable else 0.0,
            parseable=parseable,
        ),
        response,
    )

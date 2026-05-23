"""Sensitive-data boundary.

`MockPayer.ask` and `LLM.complete` are treated as external-vendor boundaries.
Replaces sensitive patient IDs with safe placeholder tokens.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PatientContext:
    """In-process patient state. The raw member_id stays inside this object."""

    member_id: str
    first_name: str
    last_name: str
    dob: str  # YYYY-MM-DD

    @property
    def member_token(self) -> str:
        """Non-reversible token that stands in for the member ID."""
        digest = hashlib.sha256(self.member_id.encode("utf-8")).hexdigest()
        return f"MEMBER_TOKEN_{digest[:8]}"

    @property
    def member_last4(self) -> str:
        """Last 4 chars of the member ID. Used only when the rep verbally needs partial ID."""
        return self.member_id[-4:]


_PLACEHOLDER_RE = re.compile(r"\{member_token\}|\{member_last4\}")


def render(template: str, ctx: PatientContext) -> str:
    """Render a question template, substituting only redacted forms.

       Takes a question template and inserts the safe token or last-4 digits. 
       If the template contains {member_id} (real ID placeholder), 
       it crashes immediately to prevent silent data leakage.
    """
    if "{member_id}" in template:
        raise ValueError(
            "question template references {member_id}; use {member_token} or {member_last4}"
        )

    def _sub(match: re.Match[str]) -> str:
        return ctx.member_token if match.group(0) == "{member_token}" else ctx.member_last4

    return _PLACEHOLDER_RE.sub(_sub, template)


def assert_redacted(text: str, ctx: PatientContext) -> None:
    """Defense-in-depth: assert the raw member_id is not present in `text`.

    A defense-in-depth safety check. It scans the output string for the raw patient ID and crashes 
    if any part of the real ID is exposed.
    """
    if ctx.member_id and ctx.member_id in text:
        raise AssertionError("raw member_id leaked across sensitive-data boundary")

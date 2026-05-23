"""Versioned LLM prompts. Bumping PROMPT_VERSION lands in every transcript."""

from .off_script import OFF_SCRIPT_SYSTEM_PROMPT, PROMPT_VERSION

__all__ = ["OFF_SCRIPT_SYSTEM_PROMPT", "PROMPT_VERSION"]

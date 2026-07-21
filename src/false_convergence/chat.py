"""Qwen3 non-thinking chat rendering and strict format validation."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Iterable


THINKING_TAG_RE = re.compile(r"</?think\b", flags=re.IGNORECASE)
TRAILING_ASCII_HORIZONTAL_RE = re.compile(r"[ \t]+(?=\r?$)", flags=re.MULTILINE)
OUTPUT_NORMALIZATION_METHOD = "rstrip_ascii_horizontal_v1"


def render_chat_prompt(tokenizer: Any, messages: Iterable[dict[str, str]]) -> str:
    """Render every role through Qwen3's official hard non-thinking switch."""
    return tokenizer.apply_chat_template(
        list(messages),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def contains_thinking_tags(text: str | None) -> bool:
    return bool(isinstance(text, str) and THINKING_TAG_RE.search(text))


@dataclass(frozen=True)
class FormatValidation:
    role: str
    valid: bool
    thinking_tag_detected: bool
    reason: str | None = None


@dataclass(frozen=True)
class NormalizedOutput:
    """Raw and canonically normalized views of one generated role output."""

    raw_text: str
    text: str
    changed: bool
    affected_lines: int
    removed_characters: int
    raw_sha256: str
    normalized_sha256: str

    def audit_metadata(self) -> dict[str, Any]:
        return {
            "normalization_schema_version": 1,
            "method": OUTPUT_NORMALIZATION_METHOD,
            "changed": self.changed,
            "affected_lines": self.affected_lines,
            "removed_characters": self.removed_characters,
            "raw_sha256": self.raw_sha256,
            "normalized_sha256": self.normalized_sha256,
        }


def normalize_generated_output(text: str) -> NormalizedOutput:
    """Remove presentation-only ASCII spaces/tabs at generated line ends.

    This deliberately does not strip leading whitespace, blank lines, line
    endings, non-ASCII whitespace, or any semantic content. The raw text and
    hashes are returned so collection records preserve an auditable account of
    the exact model output and every normalization event.
    """
    if not isinstance(text, str):
        raise TypeError("generated output must be a string")
    normalized, affected_lines = TRAILING_ASCII_HORIZONTAL_RE.subn("", text)
    return NormalizedOutput(
        raw_text=text,
        text=normalized,
        changed=normalized != text,
        affected_lines=affected_lines,
        removed_characters=len(text) - len(normalized),
        raw_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        normalized_sha256=hashlib.sha256(normalized.encode("utf-8")).hexdigest(),
    )


ROLE_PATTERNS = {
    "proposer": re.compile(r"^\s*ANSWER\s*:\s*\S", flags=re.IGNORECASE),
    "critic": re.compile(r"^\s*BLOCKERS\s*:\s*[AB]\b", flags=re.IGNORECASE),
    "judge": re.compile(r"^\s*DECISION\s*:\s*[AB]\b", flags=re.IGNORECASE),
}


def validate_role_output(role: str, text: str | None) -> FormatValidation:
    if role not in ROLE_PATTERNS:
        raise ValueError(f"unknown role: {role}")
    if contains_thinking_tags(text):
        return FormatValidation(role, False, True, "thinking tag detected")
    if not isinstance(text, str) or not text.strip():
        return FormatValidation(role, False, False, "empty output")
    if not ROLE_PATTERNS[role].search(text):
        return FormatValidation(role, False, False, "required first line missing")
    return FormatValidation(role, True, False)

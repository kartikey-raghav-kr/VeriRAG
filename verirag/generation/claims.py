"""Deterministic sentence-level claim extraction.

Lightweight regex splitting. No LLM, external API, NLP model, or new
dependency. Sentence splitting is APPROXIMATE: it does not guarantee
that each sentence contains exactly one atomic factual claim, and it
does not handle every abbreviation, quotation, or list format. Original
wording and terminal punctuation (`.`, `!`, `?`, including repeated
forms like `...`, `?!`) are preserved; only surrounding whitespace is
trimmed. Empty/whitespace-only fragments are ignored.
"""

from __future__ import annotations

import re

# A sentence: one or more non-terminator chars, then terminal
# punctuation run, or end-of-text. Abbreviations are not special-cased.
_SENTENCE_PATTERN = re.compile(r"[^.!?]+(?:[.!?]+|$)")

__all__ = ["extract_claims"]


def extract_claims(answer_text: str) -> tuple[str, ...]:
    """Split answer text into sentence-level claims.

    `answer_text` must be a string. Non-empty sentences are returned in
    order, preserving original wording and terminal punctuation. Returns
    an empty tuple for empty/whitespace-only input or input with no
    non-empty sentences. Sentence splitting is approximate and does not
    guarantee one atomic factual claim per sentence.
    """

    if not isinstance(answer_text, str):
        raise ValueError("answer_text must be a string.")

    if not answer_text.strip():
        return ()

    claims: list[str] = []

    for match in _SENTENCE_PATTERN.finditer(answer_text):
        fragment = match.group(0).strip()

        if fragment:
            claims.append(fragment)

    return tuple(claims)

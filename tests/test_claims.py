"""Focused tests for deterministic claim extraction."""

import pytest

from verirag.generation.claims import extract_claims


def test_empty_string_returns_empty_tuple():
    assert extract_claims("") == ()


def test_whitespace_only_returns_empty_tuple():
    assert extract_claims("   \n\t  ") == ()


def test_multiple_sentences_split_in_order():
    text = "First claim. Second claim? Third claim!"
    assert extract_claims(text) == (
        "First claim.",
        "Second claim?",
        "Third claim!",
    )


def test_terminal_punctuation_preserved():
    assert extract_claims("Is it safe? Yes! Wait... Maybe.") == (
        "Is it safe?",
        "Yes!",
        "Wait...",
        "Maybe.",
    )
    assert extract_claims("Really?! Indeed.") == (
        "Really?!",
        "Indeed.",
    )


def test_original_wording_preserved():
    text = "  The patient   recovered quickly.   No further issues.  "
    claims = extract_claims(text)
    assert claims[0] == "The patient   recovered quickly."
    assert claims[1] == "No further issues."


def test_sentence_without_terminal_punctuation_included():
    assert extract_claims("One. Two without period") == (
        "One.",
        "Two without period",
    )


def test_empty_fragments_ignored():
    text = "First.   \n\n  Second."
    assert extract_claims(text) == ("First.", "Second.")


def test_newlines_between_sentences():
    assert extract_claims("A.\nB.\nC.") == ("A.", "B.", "C.")


@pytest.mark.parametrize(
    "bad_input",
    [None, 123, 1.5, b"bytes", ["list"], {"set"}, object()],
)
def test_invalid_input_rejected(bad_input):
    with pytest.raises(ValueError, match="answer_text must be a string"):
        extract_claims(bad_input)

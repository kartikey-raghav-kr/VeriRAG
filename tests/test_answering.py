from dataclasses import FrozenInstanceError

import pytest

from verirag.generation import (
    Answer,
    AnswerCandidate,
    AssembledContext,
    INSUFFICIENT_EVIDENCE_MESSAGE,
    assemble_context,
    generate_answer,
)
from verirag.retrieval.schemas import RetrievalResult
from verirag.schemas import ChunkRecord


def make_chunk(chunk_id="c1", text="chunk text", page_number=1):
    return ChunkRecord(
        document_id="doc1",
        filename="paper.pdf",
        page_number=page_number,
        chunk_id=chunk_id,
        text=text,
    )


def make_context(count=1):
    results = [
        RetrievalResult(
            chunk=make_chunk(
                chunk_id=f"c{index}",
                text=f"chunk {index}",
                page_number=index,
            ),
            score=1.0,
        )
        for index in range(1, count + 1)
    ]
    return assemble_context(results)


class FakeGenerator:
    def __init__(self, candidate):
        self.candidate = candidate
        self.calls = []

    def generate(self, question, context):
        self.calls.append((question, context))
        return self.candidate


def test_answered_path():
    context = make_context()
    candidate = AnswerCandidate(
        answer="Supported answer.",
        citation_ids=("S1",),
    )
    generator = FakeGenerator(candidate)

    answer = generate_answer(
        "What is supported?",
        context,
        generator,
    )

    assert isinstance(answer, Answer)
    assert answer.status == "answered"
    assert answer.answer == "Supported answer."
    assert len(answer.citations) == 1
    assert answer.citations[0].source_id == "S1"
    assert len(generator.calls) == 1
    assert generator.calls[0][0] == "What is supported?"
    assert generator.calls[0][1] is context


def test_question_is_validated_and_trimmed():
    context = make_context()
    generator = FakeGenerator(
        AnswerCandidate(answer="x", citation_ids=("S1",)),
    )

    generate_answer("  question  ", context, generator)

    assert generator.calls[0][0] == "question"


@pytest.mark.parametrize("question", ["", "   ", None, 123])
def test_empty_or_invalid_question_rejected(question):
    context = make_context()
    generator = FakeGenerator(
        AnswerCandidate(answer="x", citation_ids=("S1",)),
    )

    with pytest.raises(ValueError, match="question"):
        generate_answer(question, context, generator)

    assert generator.calls == []


def test_valid_citation_resolution():
    context = make_context(count=2)
    generator = FakeGenerator(
        AnswerCandidate(
            answer="x",
            citation_ids=("S2", "S1"),
        ),
    )

    answer = generate_answer("q", context, generator)

    assert [c.source_id for c in answer.citations] == ["S2", "S1"]
    assert answer.citations[0] is context.passages[1].citation
    assert answer.citations[1] is context.passages[0].citation
    assert answer.citations[0].chunk_id == "c2"
    assert answer.citations[0].document_id == "doc1"
    assert answer.citations[0].filename == "paper.pdf"
    assert answer.citations[0].page_number == 2


def test_empty_citation_ids_rejected_when_evidence_exists():
    context = make_context()
    generator = FakeGenerator(
        AnswerCandidate(answer="x", citation_ids=()),
    )

    with pytest.raises(ValueError, match="citation_ids.*not be empty"):
        generate_answer("q", context, generator)


def test_unknown_source_id_rejected():
    context = make_context()
    generator = FakeGenerator(
        AnswerCandidate(answer="x", citation_ids=("S99",)),
    )

    with pytest.raises(ValueError, match="Unknown source ID"):
        generate_answer("q", context, generator)


def test_duplicate_citation_ids_rejected():
    context = make_context(count=2)
    generator = FakeGenerator(
        AnswerCandidate(answer="x", citation_ids=("S1", "S1")),
    )

    with pytest.raises(ValueError, match="Duplicate citation ID"):
        generate_answer("q", context, generator)


def test_citation_order_preserved_and_no_duplicates():
    context = make_context(count=3)
    generator = FakeGenerator(
        AnswerCandidate(
            answer="x",
            citation_ids=("S3", "S1", "S2"),
        ),
    )

    answer = generate_answer("q", context, generator)

    assert [c.source_id for c in answer.citations] == [
        "S3",
        "S1",
        "S2",
    ]


def test_deterministic_abstention_on_empty_context_without_calling_generator():
    context = assemble_context([])
    generator = FakeGenerator(
        AnswerCandidate(answer="x", citation_ids=("S1",)),
    )

    answer = generate_answer("q", context, generator)

    assert answer.status == "insufficient_evidence"
    assert answer.answer == INSUFFICIENT_EVIDENCE_MESSAGE
    assert answer.citations == ()
    assert generator.calls == []


def test_abstention_when_has_evidence_flag_is_false():
    context = AssembledContext(
        passages=(),
        rendered_text="",
        has_evidence=False,
        truncated=False,
    )
    generator = FakeGenerator(
        AnswerCandidate(answer="x", citation_ids=("S1",)),
    )

    answer = generate_answer("q", context, generator)

    assert answer.status == "insufficient_evidence"
    assert answer.citations == ()
    assert generator.calls == []


def test_abstention_when_passages_empty_even_if_flag_true():
    context = AssembledContext(
        passages=(),
        rendered_text="x",
        has_evidence=True,
        truncated=False,
    )
    generator = FakeGenerator(
        AnswerCandidate(answer="x", citation_ids=("S1",)),
    )

    answer = generate_answer("q", context, generator)

    assert answer.status == "insufficient_evidence"
    assert generator.calls == []


def test_invalid_context_rejected():
    generator = FakeGenerator(
        AnswerCandidate(answer="x", citation_ids=("S1",)),
    )

    with pytest.raises(ValueError, match="context"):
        generate_answer("q", "not context", generator)

    assert generator.calls == []


def test_malformed_generator_output_rejected():
    context = make_context()
    malformed = [
        None,
        "not a candidate",
        object(),
        AnswerCandidate(answer="", citation_ids=("S1",)),
        AnswerCandidate(answer="   ", citation_ids=("S1",)),
        AnswerCandidate(answer="x", citation_ids="S1"),
        AnswerCandidate(answer="x", citation_ids=["S1"]),
        AnswerCandidate(answer="x", citation_ids=None),
        AnswerCandidate(answer="x", citation_ids=("S1", 1)),
        AnswerCandidate(answer="x", citation_ids=("S1", "")),
        AnswerCandidate(answer="x", citation_ids=("S1", "S1")),
        AnswerCandidate(answer="x", citation_ids=("S1", "unknown")),
    ]

    for candidate in malformed:
        generator = FakeGenerator(candidate)
        with pytest.raises(ValueError):
            generate_answer("q", context, generator)


def test_generator_must_not_be_none_when_evidence_exists():
    context = make_context()

    with pytest.raises(ValueError, match="generator"):
        generate_answer("q", context, None)


def test_answer_is_immutable():
    context = make_context()
    generator = FakeGenerator(
        AnswerCandidate(answer="x", citation_ids=("S1",)),
    )
    answer = generate_answer("q", context, generator)

    with pytest.raises(FrozenInstanceError):
        answer.status = "insufficient_evidence"

    with pytest.raises(FrozenInstanceError):
        answer.citations[0].filename = "changed.pdf"

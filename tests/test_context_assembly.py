from dataclasses import FrozenInstanceError

import pytest

from verirag.generation import (
    AssembledContext,
    ContextPassage,
    SourceCitation,
    assemble_context,
)
from verirag.retrieval.schemas import RetrievalResult
from verirag.schemas import ChunkRecord


def make_chunk(
    chunk_id="c1",
    text="chunk text",
    document_id="doc1",
    filename="paper.pdf",
    page_number=2,
):
    return ChunkRecord(
        document_id=document_id,
        filename=filename,
        page_number=page_number,
        chunk_id=chunk_id,
        text=text,
    )


def make_result(
    chunk_id="c1",
    text="chunk text",
    score=0.9,
    document_id="doc1",
    filename="paper.pdf",
    page_number=2,
):
    return RetrievalResult(
        chunk=make_chunk(
            chunk_id=chunk_id,
            text=text,
            document_id=document_id,
            filename=filename,
            page_number=page_number,
        ),
        score=score,
    )


def test_empty_results_return_empty_context():
    context = assemble_context([])

    assert isinstance(context, AssembledContext)
    assert context.passages == ()
    assert context.rendered_text == ""
    assert context.has_evidence is False
    assert context.truncated is False


def test_single_passage():
    result = make_result(text="hello world")

    context = assemble_context([result])

    assert len(context.passages) == 1
    assert context.has_evidence is True
    assert context.truncated is False
    assert context.passages[0].source_id == "S1"
    assert context.passages[0].chunk is result.chunk


def test_multiple_passages_order_and_source_ids():
    results = [
        make_result(chunk_id="a", score=0.9),
        make_result(chunk_id="b", score=0.8),
        make_result(chunk_id="c", score=0.7),
    ]

    context = assemble_context(results)

    assert [p.source_id for p in context.passages] == ["S1", "S2", "S3"]
    assert [p.chunk_id for p in context.passages] == ["a", "b", "c"]
    assert [p.rank for p in context.passages] == [1, 2, 3]
    assert [p.score for p in context.passages] == [0.9, 0.8, 0.7]
    assert context.rendered_text.index("[S1]") < context.rendered_text.index("[S2]") < context.rendered_text.index("[S3]")


def test_duplicate_chunk_ids_keep_first_occurrence():
    first = make_result(chunk_id="dup", text="first", score=0.9)
    second = make_result(chunk_id="dup", text="second", score=0.1)
    other = make_result(chunk_id="other", score=0.5)

    context = assemble_context([first, second, other])

    assert [p.chunk_id for p in context.passages] == ["dup", "other"]
    assert context.passages[0].text == "first"
    assert context.passages[0].score == 0.9
    assert context.passages[0].rank == 1
    assert context.passages[1].rank == 3
    assert len(context.passages) == 2


def test_metadata_and_complete_text_preserved():
    chunk = make_chunk(
        chunk_id="c9",
        text="full text\nwith newline and punctuation!",
        document_id="doc_x",
        filename="source.pdf",
        page_number=12,
    )
    result = RetrievalResult(chunk=chunk, score=0.42)

    context = assemble_context([result])
    passage = context.passages[0]

    assert isinstance(passage, ContextPassage)
    assert passage.chunk is chunk
    assert passage.chunk_id == "c9"
    assert passage.document_id == "doc_x"
    assert passage.filename == "source.pdf"
    assert passage.page_number == 12
    assert passage.text == "full text\nwith newline and punctuation!"
    assert passage.chunk.text == passage.text
    assert passage.score == 0.42

    citation = passage.citation
    assert isinstance(citation, SourceCitation)
    assert citation.source_id == "S1"
    assert citation.chunk_id == "c9"
    assert citation.document_id == "doc_x"
    assert citation.filename == "source.pdf"
    assert citation.page_number == 12


def test_rendered_context_uses_source_id_without_exposing_document_id():
    result = make_result(
        chunk_id="c1",
        text="COMPLETE CHUNK TEXT",
        document_id="doc1",
        filename="paper.pdf",
        page_number=7,
    )

    rendered = assemble_context([result]).rendered_text

    assert "[S1]" in rendered
    assert "filename: paper.pdf" in rendered
    assert "document_id" not in rendered
    assert "doc1" not in rendered
    assert "page: 7" in rendered
    assert "chunk_id: c1" in rendered
    assert "COMPLETE CHUNK TEXT" in rendered


def test_max_passages():
    results = [
        make_result(chunk_id="a"),
        make_result(chunk_id="b"),
        make_result(chunk_id="c"),
    ]

    context = assemble_context(results, max_passages=2)

    assert len(context.passages) == 2
    assert [p.chunk_id for p in context.passages] == ["a", "b"]
    assert context.truncated is True


def test_max_passages_not_truncated_when_enough():
    results = [make_result(chunk_id="a"), make_result(chunk_id="b")]

    context = assemble_context(results, max_passages=5)

    assert len(context.passages) == 2
    assert context.truncated is False


def test_max_context_chars_stops_before_complete_passage():
    first = make_result(chunk_id="a", text="x" * 100)
    second = make_result(chunk_id="b", text="y" * 100)

    single = assemble_context([first])
    first_len = len(single.rendered_text)

    context = assemble_context(
        [first, second],
        max_context_chars=first_len,
    )

    assert len(context.passages) == 1
    assert context.passages[0].text == "x" * 100
    assert context.rendered_text == single.rendered_text
    assert context.truncated is True


def test_max_context_chars_never_truncates_individual_chunk():
    result = make_result(text="x" * 1000)

    context = assemble_context([result], max_context_chars=10)

    # Cannot fit complete passage; no truncated chunk text is returned.
    assert context.passages == ()
    assert context.rendered_text == ""
    assert context.has_evidence is False
    assert context.truncated is True


def test_max_context_chars_complete_passage_fits():
    result = make_result(text="short")
    single = assemble_context([result])

    context = assemble_context(
        [result],
        max_context_chars=len(single.rendered_text),
    )

    assert len(context.passages) == 1
    assert context.rendered_text == single.rendered_text
    assert context.truncated is False


@pytest.mark.parametrize("limit", [0, -1, 1.5, True, "1", None])
def test_invalid_max_passages_rejected(limit):
    if limit is None:
        assert assemble_context([], max_passages=None).has_evidence is False
        return

    with pytest.raises(ValueError, match="max_passages"):
        assemble_context([], max_passages=limit)


@pytest.mark.parametrize("limit", [0, -1, 1.5, True, "1", None])
def test_invalid_max_context_chars_rejected(limit):
    if limit is None:
        assert assemble_context([], max_context_chars=None).has_evidence is False
        return

    with pytest.raises(ValueError, match="max_context_chars"):
        assemble_context([], max_context_chars=limit)


def test_malformed_results_rejected():
    with pytest.raises(ValueError, match="results"):
        assemble_context(None)

    with pytest.raises(ValueError, match="results"):
        assemble_context("not results")

    with pytest.raises(ValueError, match="RetrievalResult"):
        assemble_context([object()])

    with pytest.raises(ValueError, match="RetrievalResult"):
        assemble_context([None])


def test_malformed_score_rejected():
    result = make_result(score=float("nan"))
    with pytest.raises(ValueError, match="score"):
        assemble_context([result])

    result = make_result(score=float("inf"))
    with pytest.raises(ValueError, match="score"):
        assemble_context([result])

    result = RetrievalResult(chunk=make_chunk(), score="not a number")
    with pytest.raises(ValueError, match="score"):
        assemble_context([result])


def test_compatible_with_existing_retrieval_result_and_chunk_record():
    chunk = make_chunk(text="real chunk", page_number=3)
    result = RetrievalResult(chunk=chunk, score=0.123)

    context = assemble_context([result])

    assert isinstance(context.passages[0].chunk, ChunkRecord)
    assert isinstance(context, AssembledContext)
    assert context.passages[0].text == "real chunk"
    assert context.passages[0].page_number == 3


def test_schemas_are_immutable():
    result = make_result()
    context = assemble_context([result])

    with pytest.raises(FrozenInstanceError):
        context.passages[0].source_id = "S99"

    with pytest.raises(FrozenInstanceError):
        context.has_evidence = False

    with pytest.raises(FrozenInstanceError):
        context.passages[0].citation.filename = "changed.pdf"

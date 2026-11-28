import math

import pytest

from verirag.retrieval.bm25 import BM25Retriever, tokenize
from verirag.retrieval.schemas import RetrievalResult
from verirag.schemas import ChunkRecord


def make_chunk(
    chunk_id,
    text,
    document_id="doc",
    filename="test.pdf",
    page_number=1,
):
    return ChunkRecord(
        document_id=document_id,
        filename=filename,
        page_number=page_number,
        chunk_id=chunk_id,
        text=text,
    )


def test_tokenize_is_deterministic_and_case_insensitive():
    assert tokenize("Machine Learning, machine!") == [
        "machine",
        "learning",
        "machine",
    ]
    assert tokenize("") == []


def test_relevant_keyword_matches_rank_above_irrelevant():
    chunks = [
        make_chunk("irrelevant", "bananas and smoothies"),
        make_chunk("relevant", "machine learning models"),
    ]

    results = BM25Retriever(chunks).search(
        "machine learning",
        top_k=2,
    )

    assert results[0].chunk.chunk_id == "relevant"
    assert all(
        isinstance(result, RetrievalResult)
        for result in results
    )


def test_case_insensitive_matching():
    chunks = [make_chunk("c1", "Machine Learning")]

    assert BM25Retriever(chunks).search(
        "MACHINE learning"
    )


def test_no_match_returns_empty():
    chunks = [make_chunk("c1", "machine learning")]

    assert BM25Retriever(chunks).search("zzzzzz") == []


def test_no_arbitrary_zero_score_results():
    chunks = [
        make_chunk("match", "machine learning"),
        make_chunk("nomatch", "unrelated text"),
        make_chunk("nomatch2", "also unrelated"),
    ]

    results = BM25Retriever(chunks).search("machine")

    assert [r.chunk.chunk_id for r in results] == ["match"]
    assert all("machine" in r.chunk.text for r in results)


def test_empty_query_is_safe():
    chunks = [make_chunk("c1", "machine learning")]
    retriever = BM25Retriever(chunks)

    assert retriever.search("") == []
    assert retriever.search("   ") == []
    assert retriever.search("...") == []


def test_top_k_behavior():
    chunks = [
        make_chunk("c1", "machine learning alpha"),
        make_chunk("c2", "machine learning beta"),
        make_chunk("c3", "machine learning gamma"),
    ]

    retriever = BM25Retriever(chunks)

    assert len(retriever.search("machine", top_k=2)) == 2
    assert len(retriever.search("machine", top_k=100)) == 3
    assert retriever.search("machine", top_k=2)[0].score >= (
        retriever.search("machine", top_k=2)[1].score
    )


def test_results_are_descending():
    chunks = [
        make_chunk("a", "machine machine machine learning"),
        make_chunk("b", "machine"),
        make_chunk("c", "learning"),
    ]

    scores = [
        r.score
        for r in BM25Retriever(chunks).search(
            "machine",
            top_k=10,
        )
    ]

    assert scores == sorted(scores, reverse=True)


def test_deterministic_tie_handling():
    chunks = [
        make_chunk("first", "machine learning"),
        make_chunk("second", "machine learning"),
    ]

    results = BM25Retriever(chunks).search(
        "machine learning",
        top_k=2,
    )

    assert [r.chunk.chunk_id for r in results] == [
        "first",
        "second",
    ]


def test_original_chunk_metadata_is_preserved():
    chunk = make_chunk(
        "c1",
        "machine learning text",
        document_id="doc_x",
        filename="source.pdf",
        page_number=7,
    )

    result = BM25Retriever([chunk]).search("machine")[0]

    assert result.chunk is chunk
    assert result.chunk.document_id == "doc_x"
    assert result.chunk.filename == "source.pdf"
    assert result.chunk.page_number == 7
    assert result.chunk.chunk_id == "c1"
    assert result.chunk.text == "machine learning text"


def test_shared_retrieval_result_class():
    chunk = make_chunk("c1", "machine learning")

    result = BM25Retriever([chunk]).search("machine")[0]

    assert type(result) is RetrievalResult


def test_invalid_top_k_rejected():
    retriever = BM25Retriever(
        [make_chunk("c1", "machine learning")]
    )

    for invalid in (0, -1, 1.5, True, "5", None):
        with pytest.raises(ValueError, match="top_k"):
            retriever.search("machine", top_k=invalid)


def test_query_must_be_string():
    retriever = BM25Retriever(
        [make_chunk("c1", "machine learning")]
    )

    with pytest.raises(ValueError, match="query"):
        retriever.search(123)


def test_invalid_k1_and_b_rejected():
    chunks = [make_chunk("c1", "machine learning")]

    for invalid_k1 in (-1, math.nan, math.inf, True, "x"):
        with pytest.raises(ValueError, match="k1"):
            BM25Retriever(chunks, k1=invalid_k1)

    for invalid_b in (-0.1, 1.1, math.nan, math.inf, True, "x"):
        with pytest.raises(ValueError, match="b"):
            BM25Retriever(chunks, b=invalid_b)


def test_valid_k1_and_b_accepted():
    chunks = [make_chunk("c1", "machine learning")]

    retriever = BM25Retriever(chunks, k1=0, b=0)
    assert retriever.k1 == 0.0
    assert retriever.b == 0.0

    retriever = BM25Retriever(chunks, k1=2.0, b=1.0)
    assert retriever.k1 == 2.0
    assert retriever.b == 1.0


def test_empty_chunks_rejected():
    with pytest.raises(ValueError, match="at least one chunk"):
        BM25Retriever([])


def test_duplicate_chunk_id_rejected():
    chunks = [
        make_chunk("dup", "machine learning"),
        make_chunk("dup", "different text"),
    ]

    with pytest.raises(ValueError, match="Duplicate chunk ID"):
        BM25Retriever(chunks)


def test_non_chunk_record_rejected():
    with pytest.raises(ValueError, match="ChunkRecord"):
        BM25Retriever(["not a chunk"])


def test_no_token_corpus_is_safe():
    chunks = [make_chunk("c1", "...")]

    retriever = BM25Retriever(chunks)

    assert retriever.search("...") == []
